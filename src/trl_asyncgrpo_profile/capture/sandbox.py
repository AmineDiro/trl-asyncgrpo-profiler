"""
The sandbox layer: what a rollout's sandbox does, seen from the host. Standard library only.

It runs in TRL's rollout child (the `sandbox` automatic-capture layer) and in an OpenEnv server started under
`agprof exec --out OUT` (the injected sitecustomize calls `install(out=OUT)`). It does nothing until Harbor, OpenEnv
or `harbor_env` is imported: a post-import hook patches each of these when its module loads, after probing the names
in `compat.SANDBOX_MODULES` (a missing name turns that one component off, with a status line):

- `EnvironmentFactory.create_environment_from_config`: every environment a trial builds gets a sandbox number `sb`
  (per process, in order of creation; the builder renumbers across files) and its `start`, `stop`, `exec`,
  `upload_*`, `download_*` wrapped as instance attributes. Each call is one `tool` record with
  `a = {src: "sandbox", phase, sb, rc, in_ms}`; the sandbox's life is `sbx0` (created) and `sbx` (stopped).
- `Trial.run`: one `trial` record (hashed names, and the hashes of the agent's env and kwarg strings, which carry the
  capture session id), the rollout context set to the trial when no TRL rollout is running (the OpenEnv server), and a
  hook on every `TrialEvent` that writes a `tev` record and moves the sandbox to its next phase.
- `huggingface_hub` `Sandbox.run`: the server-side `duration_ms` that Harbor drops, as `in_ms` on the exec.
- `huggingface_hub` `Sandbox.create`, `SandboxPool.create`, `Sandbox._kill`, the `SandboxFiles`
  calls, and `run` on such a sandbox: a harness that drives HF Sandboxes itself, without Harbor (section "HF
  Sandboxes driven directly" below).
- Model calls, through public interfaces only: the capture proxy is an ASGI app, so `Starlette.__call__` notes the
  hash of the bearer token of an incoming model call (OpenEnv makes the capture session id the agent's API key), and
  `httpx`/`httpx2` `AsyncClient.send` writes one `preq` per POST that task sends to the engine (one per attempt); the
  same patch and `Client.send` write one per model call of a rollout that drives HF Sandboxes itself.
- `harbor_env.harness.HarborSession.wait_for_completion` (rollout child): one `ext` record joining the TRL rollout to
  the trial (`trial` is null and `err` is "transport" when the server call failed) and one `session` phase record.
- OpenEnv `ResourceSession` subclasses' own `wait_for_completion` and `verify` (rollout child): for a rollout that
  drives HF Sandboxes itself, `tev` records `agent-end`, `verification-start` and `verification-end`.
- OpenEnv `ResourceSessionFactory` subclasses' own `create`: with no TRL rollout context (a session worker process,
  capture/workers.py), the rollout is `ep:<episode_id>`.

Privacy (bundles get published): trial, task and image names and session ids are 8-hex hashes; programs are the
base name of a command's first word; no command text, arguments, output, environment or provider id is recorded.

Every wrapper runs the wrapped call exactly once with its own arguments, return value and exceptions; the
bookkeeping sits in try/except and only bumps a counter.

The in-box kit (`sandbox_kit/`, read by `sandbox_parse`): `kit_install` runs one exec right after a successful `start`
that writes the kit and starts its poller, then a puller task; `kit_env` adds `BASH_ENV` (and `PYTHONPATH` for a
Python agent) to the agent-run exec only; `kit_pull` reads the new bytes every 30 s and once before the original
`stop`, and parses them and writes their records in the profiler's own threads, off the event loop. The kit's own
execs go through the environment class's public `exec` and are not `tool` records.

The OpenEnv server itself (under `agprof exec --out`): its event loop's lag (`lag` records) and the CPU time of the loop's
thread (`lcpu`, one a second), and py-spy on its own process once (`srvstk`, `ext/flame_envsrv-<host>-<pid>.txt`): over the
trainer's py-spy window when the capture has a trainer that samples (`pyspy_go` to `pyspy_stop` in OUT), else for
`AGPROF_ENVSRV_PYSPY=S:D` (default 30:60) D seconds from S seconds after its first trial; `0` turns it off.
"""

import asyncio
import atexit
import contextlib
import contextvars
import functools
import hashlib
import importlib.util
import inspect
import itertools
import json
import os
import re
import shlex
import signal
import socket
import subprocess
import sys
import threading
import time

from . import auto, sandbox_parse, sandbox_stacks, subagents
from . import teams
from . import tools as T
from .compat import MODEL_ROUTES, SANDBOX_ENV_METHODS, SANDBOX_MODULES, SANDBOX_READS, resolves


# the phase a trial's calls get after each of its events (start and stop are always "start" and "teardown")
EVENT_PHASE = {"environment-start": "setup", "agent-start": "agent", "agent-end": "download", "verification-start": "grade",
               "end": "teardown"}  # fmt: skip
PY_AGENTS = ("mini-swe-agent",)  # agents verified to be Python and to start their tools with subprocess
COUNT_PERIOD_S = 2.0
SRV_PYSPY_RATE = 100  # Hz, as the vLLM processes are sampled
SRV_PYSPY_MAX_S = 600  # the longest trainer window, as the sidecar's
SRV_WINDOW = (30.0, 60.0)  # default fixed window: from 30 s after the first trial, for 60 s

# True during a trial's agent phase (set by the AGENT_START hook in the trial's own task): kit_env reads it
agent_phase: contextvars.ContextVar = contextvars.ContextVar("agprof_sbx_agent_phase", default=False)
_hub_ms: contextvars.ContextVar = contextvars.ContextVar("agprof_sbx_hub_ms", default=None)  # [duration_ms] of an exec
# hash of the capture session (the bearer token) of the model call the capture proxy is serving in this task
_cap: contextvars.ContextVar = contextvars.ContextVar("agprof_sbx_cap", default=None)

_STATE = None
_SB = itertools.count()
_TASKS = set()  # the kit pullers still running: `restore` cancels them


def h8(v):
    """8-hex hash of a name or id; None for none."""
    if v is None or v == "":
        return None
    return hashlib.sha256(str(v).encode()).hexdigest()[:8]


class _State:
    def __init__(self, out):
        self.out = out  # OpenEnv server: the capture directory its log goes into (OUT/ext/envsrv-<host>-<pid>.jsonl)
        self.status = {}
        self.counts = {"sandboxes": 0, "calls": 0, "trials": 0, "events": 0, "preq": 0, "sessions": 0, "hook_errors": 0}
        self.undo = []  # (class, attribute, original, ours)
        self.boxes = {}  # trial hash -> its sandboxes
        self.trials = {}  # trial hash -> {"agent": name, "installed": bool} (WP2b decides on env injection with it)
        self.loops = set()  # event loops with a lag heartbeat (OpenEnv server)
        self.t_trial0 = None  # when the first trial began (OpenEnv server): the fixed py-spy window counts from it
        self.loop_thread = None  # the name of the thread whose event loop runs the sandbox calls (OpenEnv server)
        self.direct = {}  # TRL rollout id -> the trial of the HF Sandboxes it drives itself
        self.finder = None
        self.lock = threading.Lock()


def _active():
    return _STATE is not None and T._LOG is not None


def _err():
    try:
        _STATE.counts["hook_errors"] += 1
        T._LOG.errors += 1
    except Exception:
        pass


def _rec(kind, **fields):
    log = T._LOG
    if log is not None:
        log.rec(kind, **fields)


# ------------------------------------------------------------------------------------------------- names
_SEP = re.compile(r"^[;&|()\n]+$")
_REDIRECT = re.compile(r"^\d*[<>]+&?$|^&>+$")
_ASSIGN = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*=")
_KEYWORDS = {"if", "then", "else", "elif", "fi", "for", "while", "until", "do", "done", "case", "esac", "!", "{", "}", "time"}
# Commands that set up for the one that matters. The first command that is none of these names the exec; else the
# first small utility; else the first shell builtin.
_UTILS = {"[", "[[", "test", "echo", "printf", "mkdir", "chmod", "chown", "sleep", "command", "env", "exec", "timeout", "nohup"}
_BUILTINS = {"set", "cd", "export", "source", ".", "true", "false", ":", "eval", "unset", "ulimit", "umask", "trap", "local",
             "exit", "return", "shopt", "alias", "type", "hash"}  # fmt: skip
_PROGRAM = re.compile(r"[A-Za-z0-9._+-]{1,32}")


def program(command):
    """The program a command string runs, as a base name: the first word of the first simple command that is not
    setup (`set -o pipefail`, `cd`, `export`, an `if [ ... ]` test, an assignment), else the first word at all.
    Never the arguments. A name that is not a plain file name (a variable, a quoted string) is '?'."""
    # the first 512 characters: the program is near the start, and shlex runs on the event loop (1 ms for a 3 KB heredoc)
    command = str(command)[:512]
    try:
        lex = shlex.shlex(command, posix=True, punctuation_chars=";&|()<>\n")
        lex.whitespace, lex.whitespace_split = " \t\r", True  # a newline separates commands, as `;` does
        toks = list(lex)
    except ValueError:  # unbalanced quotes
        toks = command.split()
    found, at_start, skip_next = {}, True, False
    for tok in toks:
        if skip_next:
            skip_next = False
            continue
        if _SEP.match(tok):
            at_start = True
            continue
        if _REDIRECT.match(tok):
            skip_next = True
            continue
        if not at_start or tok in _KEYWORDS or _ASSIGN.match(tok) or tok.startswith("-"):
            continue
        word = os.path.basename(tok.rstrip("/")) or tok
        at_start = False
        tier = 1 if word in _UTILS else 2 if word in _BUILTINS else 0
        if tier == 0:
            return word if _PROGRAM.fullmatch(word) else "?"
        found.setdefault(tier, word)
    word = found.get(1) or found.get(2)
    return "sh" if word is None else word if _PROGRAM.fullmatch(word) else "?"


def _label(v, limit=80):
    """A code name (agent, backend) kept as text when it looks like one."""
    s = str(getattr(v, "value", v) or "")[:limit]
    return s if re.fullmatch(r"[A-Za-z0-9._:+/-]{1,80}", s) else None


# --------------------------------------------------------------------------------------- post-import hooks
class _Loader:
    """The module's own loader; calls `fn(module)` once the module has executed."""

    def __init__(self, loader, fn):
        self._loader, self._fn = loader, fn

    def create_module(self, spec):
        return self._loader.create_module(spec)

    def exec_module(self, module):
        self._loader.exec_module(module)
        try:
            self._fn(module)
        except Exception as e:  # noqa: BLE001
            sys.stderr.write(f"agprof: the hooks on {module.__name__} are off ({e!r})\n")

    def __getattr__(self, attr):  # get_source, get_resource_reader, is_package, ...
        return getattr(self._loader, attr)


class _Finder:
    def __init__(self, names, fn):
        self.names, self.fn, self.busy = names, fn, set()

    def find_spec(self, name, path=None, target=None):
        if name not in self.names or name in self.busy:
            return None
        self.busy.add(name)
        try:
            spec = importlib.util.find_spec(name)
        except Exception:
            spec = None
        finally:
            self.busy.discard(name)
        if spec is None or spec.loader is None or not hasattr(spec.loader, "exec_module"):
            return None
        spec.loader = _Loader(spec.loader, lambda module: self.fn(name, module))
        return spec


def on_import(names, fn):
    """Call `fn(name, module)` right after each module of `names` is imported. Returns the finder, to take it out."""
    finder = _Finder(names, fn)
    sys.meta_path.insert(0, finder)
    return finder


def _on_import(name, module):
    st = _STATE
    if st is None:
        return
    for comp, paths in SANDBOX_MODULES[name].items():
        try:
            missing = [p for p in paths if not resolves(module, p)]
            if missing:
                st.status[comp] = "off: missing " + ", ".join(missing)
                continue
            _PATCH[comp](module)
            st.status[comp] = "ok"
        except Exception as e:  # noqa: BLE001
            st.status[comp] = f"off: {e!r}"
    # Harbor itself runs only in an OpenEnv server; a trainer under `agprof exec --out` imports `harbor_env` (the client)
    if st.out is not None and name.startswith("harbor."):
        try:
            _open_server_log(st)
        except Exception as e:  # noqa: BLE001
            st.status["server_log"] = f"off: {e!r}"


def _replace(cls, attr, new):
    old = vars(cls)[attr]
    setattr(cls, attr, new)
    _STATE.undo.append((cls, attr, old, new))
    return old


def install(out=None):
    """Arm the post-import hooks (and patch what is already imported). `out`: the OpenEnv server's capture directory;
    its log `OUT/ext/envsrv-<host>-<pid>.jsonl` is opened when Harbor or OpenEnv is first imported, so a Python process of
    the wrapped command that never imports them writes nothing."""
    global _STATE
    if _STATE is not None:
        return _STATE
    _STATE = st = _State(out)
    st.finder = on_import(SANDBOX_MODULES, _on_import)
    for name in SANDBOX_MODULES:
        mod = sys.modules.get(name)
        if mod is not None:
            _on_import(name, mod)
    return st


def restore():
    """Take the hooks out and put back every class attribute that is still ours. Wrapped environment objects keep
    their wrappers, which pass straight through from now on."""
    global _STATE
    st = _STATE
    if st is None:
        return None
    _STATE = None
    try:
        sys.meta_path.remove(st.finder)
    except ValueError:
        pass
    for cls, attr, old, new in reversed(st.undo):
        try:
            if vars(cls).get(attr) is new:
                setattr(cls, attr, old)
        except Exception:
            pass
    for task in list(_TASKS):
        try:
            task.get_loop().call_soon_threadsafe(task.cancel)
        except RuntimeError:  # its loop is closed
            pass
    sandbox_stacks.stop_all()
    return st


def summary():
    st = _STATE
    if st is None:
        return None
    return {"status": dict(st.status), "counts": dict(st.counts)}


# ---------------------------------------------------------------------------------------------- OpenEnv server
def _open_server_log(st):
    if T._LOG is not None:
        return
    from .spanlog import SpanLog

    # the host too: servers on several hosts share one OUT, and two of them can have the same pid
    log = SpanLog(os.path.join(st.out, "ext"), f"envsrv-{socket.gethostname()}-{os.getpid()}")
    T._activate(log)
    auto.install(("threads", "waits", "sandbox"))  # no `lag`: its trials start the server loop's heartbeat (`_heartbeat`)
    caps = {}
    for var in ("MAX_CONCURRENT_ENVS", "OPENENV_HARBOR_MAX_SANDBOX_STARTS"):
        v = os.environ.get(var, "")
        if v.isdigit():
            caps[var] = int(v)
    log.rec("sbsrv", t=time.time(), caps=caps, stacks_every=sandbox_stacks.every())

    def counts():
        while T._LOG is log and not log._closed:
            time.sleep(COUNT_PERIOD_S)
            summ = auto.summary()
            if summ is not None:
                log.rec("auto", **summ)

    spy_stop = threading.Event()
    spy = threading.Thread(target=_server_stacks, args=(st, log, spy_stop), daemon=True, name="agprof-envsrv-spy")

    def close():
        spy_stop.set()  # py-spy writes what it has, and its record goes in before the log closes
        spy.join(15)
        summ = auto.summary()
        if summ is not None:
            log.rec("auto", **summ)
        log.close()

    threading.Thread(target=counts, daemon=True, name="agprof-sbx-counts").start()
    spy.start()
    atexit.register(close)


def server_window():
    """(S, D) from `AGPROF_ENVSRV_PYSPY=S:D`: the OpenEnv server samples itself D seconds from S seconds after its first
    trial when no trainer window comes; None for `0`. Default `SRV_WINDOW`."""
    v = os.environ.get("AGPROF_ENVSRV_PYSPY", "").strip()
    if v == "0":
        return None
    a, _, b = v.partition(":")
    try:
        return max(0.0, float(a)), min(float(SRV_PYSPY_MAX_S), max(1.0, float(b)))
    except ValueError:
        return SRV_WINDOW


def _trainer_samples(out):
    """True when the capture's trainer runs py-spy (profile(pyspy=...)): its window will come as OUT/pyspy_go."""
    try:
        with open(os.path.join(out, "capture.json")) as f:
            return bool((json.load(f).get("collectors") or {}).get("pyspy"))
    except (OSError, ValueError, AttributeError):
        return False


def _server_stacks(st, log, stop):
    """py-spy on this process, once, in its own thread: `--idle --threads` at SRV_PYSPY_RATE Hz into
    `ext/flame_<lane>.txt`, over the trainer's py-spy window (OUT/pyspy_go until OUT/pyspy_stop or OUT/stop) when the
    capture has a trainer that samples, else the fixed window of `server_window()`. One `srvstk` record when it starts
    (or why it does not) and one when it ends, with the window and the file."""
    try:
        out, t_open, fixed = st.out, time.time(), server_window()
        binary = sandbox_stacks.pyspy_binary()
        if fixed is None or binary is None:
            log.rec("srvstk", t=time.time(), on=False, why="off (AGPROF_ENVSRV_PYSPY=0)" if fixed is None else "no py-spy binary (set AGPROF_PYSPY)")
            return

        def new(name):  # a marker the trainer wrote while this server ran (not one left from an earlier run)
            try:
                return os.path.getmtime(os.path.join(out, name)) >= t_open - 1
            except OSError:
                return False

        how = None
        while how is None and not stop.wait(1.0):
            if new("pyspy_go"):
                how = "trainer"
            elif st.t_trial0 is not None and time.time() >= st.t_trial0 + fixed[0] and not _trainer_samples(out):
                how = "fixed"
        if how is None:
            why = ("the trainer's py-spy window did not come while this server ran" if _trainer_samples(out) else
                   "the server stopped before its fixed py-spy window")  # fmt: skip
            log.rec("srvstk", t=time.time(), on=False, why=why)
            return
        name = f"flame_{log.lane}.txt"
        path = os.path.join(out, "ext", name)
        dur = fixed[1] if how == "fixed" else SRV_PYSPY_MAX_S
        cmd = [binary, "record", "--pid", str(os.getpid()), "--rate", str(SRV_PYSPY_RATE), "--duration", str(int(round(dur))),
               "--format", "raw", "--idle", "--threads", "--nonblocking", "-o", path]  # fmt: skip
        t0 = time.time()
        with open(path + ".log", "wb") as err:  # a file, not a pipe: py-spy never blocks on a full pipe
            p = subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=err, start_new_session=True)
        log.rec("srvstk", t=t0, on=True, how=how, rate=SRV_PYSPY_RATE, thread=st.loop_thread)
        end = t0 + dur + 5
        while p.poll() is None:
            if stop.wait(0.5) or (how == "trainer" and (new("pyspy_stop") or new("stop"))) or time.time() > end:
                p.send_signal(signal.SIGINT)  # py-spy writes its output on Ctrl-C
                try:
                    p.wait(10)
                except subprocess.TimeoutExpired:
                    p.kill()
                    p.wait()
        t1 = time.time()
        why = None
        if not os.path.exists(path) or not os.path.getsize(path):
            tail = []
            if os.path.exists(path + ".log"):
                with open(path + ".log", errors="replace") as f:
                    tail = f.read().strip().splitlines()[-1:]
            why = ("py-spy: " + tail[0][:160]) if tail else f"py-spy wrote nothing (rc={p.returncode})"
        log.rec("srvstk", t=t1, how=how, t0=t0, t1=t1, rate=SRV_PYSPY_RATE, rc=p.returncode, file=None if why else name, why=why, thread=st.loop_thread)
    except Exception as e:  # noqa: BLE001
        log.rec("srvstk", t=time.time(), on=False, why=f"failed: {type(e).__name__}")


def _heartbeat(st):
    """The OpenEnv server's event-loop lag (the rollout child's loops start theirs with the `lag` layer)."""
    if st.out is None:
        return
    loop = asyncio.get_running_loop()
    with st.lock:
        if loop in st.loops:
            return
        st.loops.add(loop)
        if st.loop_thread is None:  # its flame is this thread's (the server can run other loops, a capture proxy's)
            st.loop_thread = threading.current_thread().name
    # in an empty context: it belongs to no trial. With the loop thread's CPU time once a second (`lcpu` records)
    contextvars.Context().run(asyncio.ensure_future, auto.heartbeat(cpu_every=1.0))


# ------------------------------------------------------------------------------------------------ sandboxes
class Box:
    """One sandbox (one environment object)."""

    __slots__ = ("sb", "trial", "role", "phase", "t_ask", "t_up", "t_ready", "t_down0", "n_exec", "in_state", "in_bytes",
                 "closed", "kit", "sub")  # fmt: skip

    def __init__(self, sb, trial, role, sub=None):
        self.sb, self.trial, self.role, self.sub = sb, trial, role, sub  # sub: its agent's index in the rollout
        self.phase = "grade" if role.startswith("verifier") else "setup" if trial else "exec"
        self.t_ask = self.t_up = self.t_ready = self.t_down0 = None
        self.n_exec = self.in_bytes = 0
        self.in_state = "not-installed:no kit"
        self.closed = False
        self.kit = None  # the in-box kit: install facts, parser state, pull lock and counters, puller task


KIT_INSTALL_S = 5.0  # bound on the install exec (it returns in well under a second)
KIT_PULL_S = 10.0  # bound on a periodic pull exec
KIT_FINAL_S = 3.0  # bound on the final pull, which holds up `stop` (it waits up to 1.5 s for the poller's last tick)
KIT_FAILS = 3  # the puller gives up after this many failed pulls in a row (the box is gone)


def _box_exec(env, command, timeout, **kw):
    """The environment class's own public `exec`, not the instance wrapper: the kit's execs are not the trial's."""
    return asyncio.wait_for(type(env).exec(env, command, timeout_sec=int(timeout), **kw), timeout)


async def kit_install(env, box):
    """One install exec as root right after `start` returned: writes the in-box kit and starts its poller, then the
    puller task (a pull every `AGPROF_SANDBOX_PULL_S` seconds, default 30). Sets `box.in_state`: `full` (with the
    sandbox's own cgroup counters), `no-cgroup`, or `not-installed:<why>`; writes one `sbkit` record."""
    if box.role != "env" or box.trial is None:  # a separate verifier environment: nothing of the agent's runs there
        return
    t0, info, why = time.time(), None, None
    try:
        out = await _box_exec(env, sandbox_parse.install_command(tag=h8(f"{os.getpid()}-{box.sb}-{t0}")), KIT_INSTALL_S, user="root")
        info = sandbox_parse.parse_install(out.stdout or "")
        if info is None:
            why = "no writable dir" if "agprof no-dir" in (out.stdout or "") else f"install exec rc={out.return_code}"
    except asyncio.TimeoutError:
        why = "install timed out"
    except Exception as e:  # noqa: BLE001
        why = f"install failed: {type(e).__name__}"
    box.in_state = ("full" if info["cg_own"] else "no-cgroup") if info else f"not-installed:{why}"
    facts = {k: info[k] for k in ("pidns", "in_pid1", "btime", "cg_own", "in_clk", "in_res", "rec")} if info else {}
    _rec("sbkit", sb=box.sb, trial=box.trial, t0=t0, t1=time.time(), ok=info is not None, in_state=box.in_state, **facts)
    if info is None:
        return
    box.kit = {"info": info, "state": sandbox_parse.new_state(info, args=os.environ.get("AGPROF_SANDBOX_ARGS") == "1"),
               "lock": asyncio.Lock(), "pulls": 0, "fails": 0, "done": False, "task": None}  # fmt: skip
    box.kit["task"] = task = contextvars.Context().run(asyncio.ensure_future, _puller(env, box))  # belongs to no trial
    _TASKS.add(task)
    task.add_done_callback(_TASKS.discard)


async def _puller(env, box):
    period = float(os.environ.get("AGPROF_SANDBOX_PULL_S") or 30)
    while not box.kit["done"] and box.kit["fails"] < KIT_FAILS:
        await asyncio.sleep(period)
        if not _active():  # the profile ended
            return
        try:
            await kit_pull(env, box, False)
        except Exception:
            _err()


def kit_env(box):
    """Extra environment variables for an exec (`BASH_ENV`, and `PYTHONPATH` for a Python agent), or None. Only
    while `agent_phase` is set and the trial's agent runs inside the sandbox (an installed agent, or the oracle, which
    runs the task's solution there); never on setup or verifier execs."""
    kit = box.kit
    if kit is None or box.role != "env" or not agent_phase.get():
        return None
    tr = _STATE.trials.get(box.trial) or {}
    if not (tr.get("installed") or tr.get("agent") == "oracle"):
        return None
    return sandbox_parse.agent_env(kit["info"], python=tr.get("agent") in PY_AGENTS, args=kit["state"]["args"])


def _with_kit_env(base, extra):
    """The exec's env with the kit's on top. The caller's own `PYTHONPATH` stays after the kit's directory (the
    hook puts it back at once); a caller that sets its own `BASH_ENV` keeps it, and the bash hook is off (status
    `kit_bash_env`)."""
    base = dict(base or {})
    out = {**base, **extra}
    if "PYTHONPATH" in extra and base.get("PYTHONPATH"):
        out["PYTHONPATH"] = extra["PYTHONPATH"].split(os.pathsep, 1)[0] + os.pathsep + base["PYTHONPATH"]
    if base.get("BASH_ENV"):
        out["BASH_ENV"] = base["BASH_ENV"]
        _STATE.status["kit_bash_env"] = "off: the agent's exec sets BASH_ENV, the bash hook is off for it"
    return out


async def kit_pull(env, box, final):
    """One pull exec of the kit's new bytes: `icmd`, `iproc`, `ires` records at once and one `sbpull`. `final` (before
    the original `stop`) also reads the processes still running and stops the poller; it waits at most `KIT_FINAL_S`.
    A failed pull leaves the records already written and moves `in_state` to `partial:<why>` or `lost:<why>`."""
    kit = box.kit
    if kit is None:
        return
    if final and kit["task"] is not None:
        kit["task"].cancel()
    async with kit["lock"]:
        if kit["done"]:
            return
        state, t0, text, rc, why = kit["state"], time.time(), None, None, None
        try:
            out = await _box_exec(env, sandbox_parse.pull_command(state, final), KIT_FINAL_S if final else KIT_PULL_S)
            text, rc = out.stdout or "", out.return_code
        except asyncio.TimeoutError:
            why = "pull timed out"
        except Exception as e:  # noqa: BLE001
            why = f"pull failed: {type(e).__name__}"
        t1 = time.time()
        pull, n = await sandbox_stacks.off_loop(_pull_records, box, state, text, final)
        if why is None and not pull["ok"]:
            why = f"pull cut (rc={rc})"
        box.in_bytes += pull.get("bytes", 0)
        _rec("sbpull", sb=box.sb, t0=t0, t1=t1, in_clk=pull.get("in_clk"), in_res=pull.get("in_res"), bytes=pull.get("bytes", 0), ok=why is None,
             final=final, rec=pull.get("rec"), bad=pull.get("bad"), n=n, err=why)  # fmt: skip
        if why is None:
            kit["pulls"] += 1
            kit["fails"] = 0
            if final and pull.get("rec") is False:
                box.in_state = "partial:poller died"
            elif final and box.in_state.startswith("partial:pull"):
                box.in_state = "full" if kit["info"]["cg_own"] else "no-cgroup"  # every byte read in the end
        else:
            kit["fails"] += 1
            if final:
                box.in_state = f"partial:final {why}" if kit["pulls"] else f"lost:{why}"
            elif not box.in_state.startswith(("partial:", "lost:")):
                box.in_state = f"partial:{why}"
        if final:
            kit["done"] = True


def _pull_records(box, state, text, final):
    """Parse one pull's output (`text` None: the pull exec failed) and write its records, in the profiler's thread.
    Returns (the pull's facts, records written)."""
    recs, pull = ([], {"ok": False}) if text is None else sandbox_parse.parse_pull(state, text, final)
    if final and not pull["ok"]:  # the box is gone: what was seen starting comes out open, up to its last sighting
        recs += sandbox_parse.parse_pull(state, b"", True)[0]
    for r in recs:
        _rec(r.pop("kind"), sb=box.sb, **r)
    return pull, len(recs)


def adopt(env):
    """Number an environment and wrap its methods. Its `session_id` is `<trial name>__env` (or
    `<trial name>__verifier__<step>` for a separate verifier), which ties the sandbox to its trial."""
    st = _STATE
    if st is None or vars(env).get("_agprof_box") is not None:
        return None
    sid = str(getattr(env, "session_id", "") or "")
    # Task names may themselves contain "__" (e.g. "580__d1-87f80ba2__env"): split from the right so the unique
    # trial suffix stays intact and separate rollouts of the same task never collide onto one trial hash.
    if "__verifier__" in sid:
        trial_name, sep, rest = sid.rpartition("__verifier__")
        role = f"verifier__{rest}" if rest else "verifier"
    else:
        trial_name, sep, role = sid.rpartition("__")
    box = Box(next(_SB), h8(trial_name) if sep else None, role or "env")
    env.__dict__["_agprof_box"] = box
    for meth in SANDBOX_ENV_METHODS:
        orig = getattr(env, meth, None)
        if callable(orig):
            setattr(env, meth, _WRAP.get(meth, _wrap_call)(env, box, meth, orig))
    if box.trial is not None:
        with st.lock:
            st.boxes.setdefault(box.trial, []).append(box)
    st.counts["sandboxes"] += 1
    missing = [p for p in SANDBOX_READS["environment"] if not resolves(env, p)]
    st.status["environment_reads"] = "missing: " + ", ".join(missing) if missing else "ok"
    try:
        backend = _label(env.type())
    except Exception:
        backend = None
    image = getattr(getattr(env, "task_env_config", None), "docker_image", None)
    _rec("sbx0", sb=box.sb, trial=box.trial, role=_label(box.role, 40), backend=backend, image=h8(image), t=time.time())
    return box


def _write(name, tq, t0, t1, ok, attrs, box):
    ctx = auto._ctx()
    ro = ctx[0] if ctx[0] is not None else box.trial
    sub = box.sub if box.sub is not None else ctx[3]  # a sandbox of one agent: its calls are that agent's, from any task
    _rec("tool", name=name, tq=tq, t0=t0, t1=t1, ok=bool(ok), ro=ro, g=ctx[1], turn=ctx[2], sub=sub, a=attrs)


def _call_attrs(box, phase, rc, ms, err):
    """A host call's attributes, as it ends; the first call that answered after the start makes the sandbox ready."""
    attrs = {"src": "sandbox", "phase": phase, "sb": box.sb}
    for k, v in (("rc", rc), ("in_ms", ms), ("error", err)):
        if v is not None:
            attrs[k] = v
    if phase not in ("start", "teardown") and box.t_up is not None and box.t_ready is None and err is None:
        box.t_ready = time.time()
    _STATE.counts["calls"] += 1
    return attrs


def _sbx_done(box, ok, err):
    """The sandbox's `sbx` record, once."""
    if not box.closed:
        box.closed = True
        _rec("sbx", sb=box.sb, trial=box.trial, t_ask=box.t_ask, t_up=box.t_up, t_ready=box.t_ready, t_down0=box.t_down0,
             t_down1=time.time(), ok=ok, err=err, n_exec=box.n_exec, in_state=box.in_state, in_bytes=box.in_bytes)  # fmt: skip


async def _timed(box, name, phase, orig, a, kw, tq=None):
    """Run one environment call and write its record."""
    t0 = time.time()
    cell = [None]
    marker = T.new_cover(name)
    tok_ms, tok_cov = _hub_ms.set(cell), T.cover.set(marker)  # thread-layer records inside are details of this call
    ok, rc, err = False, None, None
    try:
        out = await orig(*a, **kw)
        rc = _rc(out)
        ok = rc is None or rc == 0
        return out
    except BaseException as e:
        err = type(e).__name__
        raise
    finally:
        try:
            T.cover.reset(tok_cov)
            _hub_ms.reset(tok_ms)
            attrs = _call_attrs(box, phase, rc, cell[0], err)
            _write(name, tq if tq is not None else t0, t0, time.time(), ok, T.cover_attrs(marker, attrs), box)
        except Exception:
            _err()


def _wrap_call(env, box, meth, orig):
    async def call(*a, **kw):
        if not _active():
            return await orig(*a, **kw)
        return await _timed(box, meth, box.phase, orig, a, kw)

    return functools.update_wrapper(call, orig)


def _wrap_exec(env, box, meth, orig):
    async def exec(*a, **kw):
        if not _active():
            return await orig(*a, **kw)
        name, scope = "exec ?", contextlib.nullcontext()
        try:
            box.n_exec += 1
            name = "exec " + program(a[0] if a else kw.get("command", ""))
            extra = kit_env(box)
            scoped = ((_STATE.trials.get(box.trial) or {}).get("env") or {}) if extra else {}
            if scoped and resolves(env, "scoped_exec_env"):  # the agent config's env is a Harbor scope over the per-exec env: ours goes in a scope inside it,
                # with the kit's own keys only, so the per-exec env does not climb over the agent config's other keys
                kit = _with_kit_env({**((a[2] if len(a) >= 3 else kw.get("env")) or {}), **scoped}, extra)
                scope = env.scoped_exec_env({k: kit[k] for k in extra})
            elif extra:  # merged over the caller's own env for this exec
                if len(a) >= 3:
                    a = (a[0], a[1], _with_kit_env(a[2], extra), *a[3:])
                else:
                    kw["env"] = _with_kit_env(kw.get("env"), extra)
        except Exception:
            _err()
        agent = agent_phase.get() and box.role == "env"
        if agent:  # the processes this exec starts are the agent's: the ones stacks sample
            sandbox_stacks.agent(env, box, True)
        try:
            with scope:
                return await _timed(box, name, box.phase, orig, a, kw)
        finally:
            if agent:
                sandbox_stacks.agent(env, box, False)

    return functools.update_wrapper(exec, orig)


def _wrap_start(env, box, meth, orig):
    async def start(*a, **kw):
        if not _active():
            return await orig(*a, **kw)
        t0 = time.time()
        # asked when the trial said ENVIRONMENT_START: a start-slot wait (OpenEnv's supervisor) is waiting time
        tq = box.t_ask if box.t_ask is not None and box.t_ask <= t0 else t0
        if box.t_ask is None:
            box.t_ask = t0
        out = await _timed(box, "start", "start", orig, a, kw, tq=tq)
        box.t_up = time.time()
        try:
            await kit_install(env, box)
        except Exception:
            _err()
        try:
            if sandbox_stacks.stacks_wanted(box):
                await sandbox_stacks.start(env, box, box.kit["info"] if box.kit else None)
        except Exception:
            _err()
        return out

    return functools.update_wrapper(start, orig)


def _wrap_stop(env, box, meth, orig):
    async def stop(*a, **kw):
        if not _active():
            return await orig(*a, **kw)
        box.t_down0 = time.time()
        # the stacks' last pull and the kit's final pull at once: `stop` waits for the slower one only (<= 3 s)
        for r in await asyncio.gather(sandbox_stacks.stop(env, box), kit_pull(env, box, True), return_exceptions=True):
            if isinstance(r, Exception):
                _err()
        ok, err = False, None
        try:
            out = await _timed(box, "stop", "teardown", orig, a, kw, tq=box.t_down0)
            ok = True
            return out
        except BaseException as e:
            err = type(e).__name__
            raise
        finally:
            try:
                _sbx_done(box, ok, err)
            except Exception:
                _err()

    return functools.update_wrapper(stop, orig)


_WRAP = {"exec": _wrap_exec, "start": _wrap_start, "stop": _wrap_stop}


# ----------------------------------------------------------------------------------------------- patches
def _patch_factory(mod):
    cls = mod.EnvironmentFactory
    func = vars(cls)["create_environment_from_config"].__func__

    def create_environment_from_config(klass, *a, **kw):
        env = func(klass, *a, **kw)
        if _STATE is not None:
            try:
                adopt(env)
            except Exception:
                _err()
        return env

    functools.update_wrapper(create_environment_from_config, func)
    _replace(cls, "create_environment_from_config", classmethod(create_environment_from_config))


def _collect_swarm(th, agent_dir, rewards):
    """Parse a finished trial's downloaded pi/subagent logs off the event loop and write one `tswarm` record."""
    data = subagents.collect_trial(agent_dir)
    if data is not None:
        if rewards:
            data["rewards"] = rewards
        _rec("tswarm", trial=th, **data)


async def _on_event(th, ev, trial, event):
    st = _STATE
    if st is None:
        return
    try:
        t = time.time()
        if ev == "environment-start":
            # the public route to the environment, for one the factory hook did not see (adopt is idempotent)
            env = getattr(trial, "agent_environment", None)
            if env is not None:
                adopt(env)
        st.counts["events"] += 1
        _rec("tev", ev=ev, t=t, ro=th)
        phase = EVENT_PHASE.get(ev)
        for box in st.boxes.get(th, ()):
            if box.role != "env":
                continue
            if ev == "environment-start":
                box.t_ask = t
            if phase is not None:
                box.phase = phase
        if ev == "agent-start":
            agent_phase.set(True)
            # SwarmPi creates its worker capture session during setup(), after Trial.run recorded trial.keys:
            # register its session hash so worker model calls through the proxy join this trial.
            ws = getattr(getattr(trial, "agent", None), "_worker_session", None)
            sid = getattr(ws, "session_id", None)
            if sid:
                _rec("tkey", trial=th, cap=h8(sid), role="worker")
        elif ev == "agent-end":
            agent_phase.set(False)
        if ev in ("end", "cancel"):
            tr_info = st.trials.get(th) or {}
            if not tr_info.get("swarm_done"):
                tr_info["swarm_done"] = True
                agent_dir = getattr(getattr(trial, "paths", None), "agent_dir", None)
                if agent_dir is not None and os.path.isdir(str(agent_dir)):
                    vr = getattr(getattr(trial, "result", None), "verifier_result", None)
                    raw_r = getattr(vr, "rewards", None) if vr is not None else None
                    rewards = {k: float(v) for k, v in raw_r.items() if isinstance(v, (int, float))} if isinstance(raw_r, dict) else None
                    await sandbox_stacks.off_loop(_collect_swarm, th, str(agent_dir), rewards)
            with st.lock:
                st.boxes.pop(th, None)
                st.trials.pop(th, None)
    except Exception:
        _err()


def _trial_begin(st, trial):
    from harbor.trial.hooks import TrialEvent

    th = h8(trial.config.trial_name)
    if st.t_trial0 is None:
        st.t_trial0 = time.time()
    for ev in TrialEvent:
        trial.add_hook(ev, functools.partial(_on_event, th, ev.value, trial))
    missing = [p for p in SANDBOX_READS["trial"] if not resolves(trial, p)]
    st.status["trial_reads"] = "missing: " + ", ".join(missing) if missing else "ok"
    agent = trial.config.agent
    values = [(v, 0) for v in [*(agent.env or {}).values(), *(agent.kwargs or {}).values()]]
    strings = []
    while values and len(strings) < 256:  # nested: OpenEnv's pi seam passes the session key inside a kwarg dict
        v, d = values.pop()  # (`intercept_config`); 4 levels and 256 strings at most, so a cycle or a huge config ends
        if isinstance(v, str):
            strings.append(v)
        elif isinstance(v, dict) and d < 4:
            values += [(x, d + 1) for x in v.values()]
        elif isinstance(v, (list, tuple)) and d < 4:
            values += [(x, d + 1) for x in v]
    keys = sorted({h8(v) for v in strings if v})
    installed = False
    try:
        from harbor.agents.installed.base import BaseInstalledAgent

        installed = isinstance(getattr(trial, "agent", None), BaseInstalledAgent)
    except Exception:
        pass
    ro = T.rollout_of.get()
    name = _label(agent.name)
    if name is None:  # an agent given by import path: its class's own name
        try:
            name = _label(trial.agent.name())
        except Exception:
            pass
    # the agent config's PYTHONPATH and BASH_ENV: Harbor puts them over every agent exec, so the kit's are composed
    st.trials[th] = {"agent": name, "installed": installed, "env": {k: v for k, v in (agent.env or {}).items() if k in ("PYTHONPATH", "BASH_ENV")}}
    st.counts["trials"] += 1
    _rec("trial", trial=th, task=h8(trial.task.name), agent=name, installed=installed, keys=keys, ro=ro, t=time.time())
    _heartbeat(st)
    # the OpenEnv server: records of this trial's task (its environment calls, thread calls) carry the trial
    return T.rollout_of.set(th) if ro is None else None


def _patch_trial(mod):
    cls = mod.Trial
    orig = vars(cls)["run"]

    async def run(self, *a, **kw):
        st = _STATE
        if st is None or T._LOG is None:
            return await orig(self, *a, **kw)
        tok = None
        try:
            tok = _trial_begin(st, self)
        except Exception:
            _err()
        try:
            return await orig(self, *a, **kw)
        finally:
            if tok is not None:
                try:
                    T.rollout_of.reset(tok)
                except Exception:
                    _err()

    _replace(cls, "run", functools.update_wrapper(run, orig))


def _patch_hub(mod):
    cls = mod.Sandbox
    orig = vars(cls)["run"]

    def run(self, *a, **kw):
        cell = _hub_ms.get()
        box = vars(self).get("_agprof_box") if cell is None else None
        if box is not None and _active():  # a sandbox the harness drives itself: this command is one host call
            name = "exec ?"
            try:
                box.n_exec += 1
                name = "exec " + _cmd_program(a[0] if a else kw.get("cmd", ""))
            except Exception:
                _err()
            return _direct_call(box, name, orig, (self, *a), kw)
        out = orig(self, *a, **kw)
        if cell is not None:
            try:
                ms = getattr(out, "duration_ms", None)
                if isinstance(ms, (int, float)):
                    cell[0] = ms
            except Exception:
                _err()
        return out

    _replace(cls, "run", functools.update_wrapper(run, orig))


# ------------------------------------------------------------------------------ HF Sandboxes driven directly
# A harness that calls huggingface_hub's `Sandbox` itself, with no Harbor in between (a loop-owning agent that TRL
# runs in a thread call, for one): the sandboxes one rollout creates or takes from a pool share one trial
# of their own (agent `hf-direct`), so the builder joins them like a trial in the rollout child. The trial is keyed on
# the TRL rollout id, which every context TRL and asyncio copy carries; with none, on the context. Every `create`,
# `run`, file call and `kill` is a `tool` record. Phases: `setup` until the rollout's first model call after a sandbox
# exists (`_model_cap`), `agent` after it; the builder moves the calls made during the OpenEnv session's `verify`
# (`_wrap_session_cls`) to `grade`, or with no such event, the calls after the last model call to `after`. No in-box
# kit: each command already is a host call.
_direct: contextvars.ContextVar = contextvars.ContextVar("agprof_sbx_direct", default=None)  # the trial, with no rollout id
_DIRECT = itertools.count()
DIRECT_AGENT = "hf-direct"
FILE_CALLS = {"read": "download_file", "download": "download_file", "write": "upload_file", "upload": "upload_file",
              "list": "files list", "stat": "files stat", "exists": "files exists", "delete": "files delete", "mkdir": "files mkdir"}  # fmt: skip


def _cmd_program(cmd):
    """`Sandbox.run`'s command as a program name: a `bash -c SCRIPT` argv is named after its script."""
    if isinstance(cmd, (list, tuple)):
        if len(cmd) >= 3 and os.path.basename(str(cmd[0])) in ("bash", "sh") and cmd[1] in ("-c", "-lc"):
            return program(cmd[2])
        return program(shlex.join(str(c) for c in cmd))
    return program(cmd)


def _rc(out):
    """A command result's exit code, by the names Harbor (`return_code`), huggingface_hub (`exit_code`) and
    subprocess (`returncode`) give it; None for anything else."""
    for k in ("return_code", "exit_code", "returncode"):
        rc = getattr(out, k, None)
        if isinstance(rc, int):
            return rc
    return None


def _direct_of(create=False, agent=DIRECT_AGENT):
    """The direct trial of the rollout running here, or None; with `create`, a new one when there is none or (no TRL
    rollout id: a context that runs one rollout after another) when every sandbox of the last one is gone."""
    ro = T.rollout_of.get()
    with _STATE.lock:
        d = _STATE.direct.get(ro) if ro is not None else _direct.get()
        if ro is None and d is not None and d["boxes"] and all(b.closed for b in d["boxes"]):
            d = None
        if d is not None or not create:
            return d
        t = time.time()
        th = h8(f"hf-direct-{os.getpid()}-{next(_DIRECT)}-{t}")
        d = {"trial": th, "cap": h8(th), "agent": False, "boxes": []}
        if ro is not None:
            _STATE.direct[ro] = d
        else:
            _direct.set(d)
    _STATE.counts["trials"] += 1
    _rec("trial", trial=th, task=None, agent=agent, installed=False, keys=[d["cap"]], ro=ro, t=t)
    _rec("tev", ev="environment-start", t=t, ro=th)
    return d


ARGS = os.environ.get("AGPROF_SANDBOX_ARGS") == "1"  # record command text (see docs/SANDBOX.md, Privacy)
CMD_MAX, OUT_MAX = 2048, 600


def _cmd_text(box, a, kw, rc, out, t0):
    """With AGPROF_SANDBOX_ARGS=1: one `tcmd` record per exec into a tracked box: the command (first 2 KB), its exit
    code, whether `timeout` killed it (124, or 137 after `-k`), and the head and tail of its output."""
    cmd = a[0] if a else kw.get("command", "")
    text = ""
    for k in ("stdout", "stderr"):
        v = getattr(out, k, None)
        if isinstance(v, bytes):
            v = v.decode(errors="replace")
        if isinstance(v, str) and v:
            text += (("\n[stderr]\n" if k == "stderr" and text else "") + v)
    ctx = auto._ctx()
    _rec("tcmd", sb=box.sb, ro=ctx[0] if ctx[0] is not None else box.trial, sub=box.sub if box.sub is not None else ctx[3], t0=t0,
         cmd=(cmd if isinstance(cmd, str) else " ".join(map(str, cmd)))[:CMD_MAX], rc=rc, to=rc in (124, 137),
         head=text[:OUT_MAX], tail=text[-OUT_MAX:] if len(text) > OUT_MAX else "", n_out=len(text))  # fmt: skip


def _direct_call(box, name, fn, a, kw, phase=None):
    """Run one call into a sandbox the harness drives and write its `tool` record. Hub calls made inside this one
    (`upload` writes through `write`) pass through: the cell marks them, as Harbor's calls do."""
    t0, ok, rc, ms, err, phase = time.time(), False, None, None, None, phase or box.phase  # the phase it started in
    rt = None  # the container runtime's own failure (capture/teams.py runtime_error), not the command's
    tok = _hub_ms.set([None])
    try:
        out = fn(*a, **kw)
        rc, ms = _rc(out), getattr(out, "duration_ms", None)
        ok = rc is None or rc == 0
        if rc == 125 and isinstance(getattr(out, "stderr", None), str):  # `podman exec`/`docker exec`: the CLI failed
            rt = teams.runtime_error(out.stderr)
        return out
    except BaseException as e:
        err = type(e).__name__
        rc = getattr(getattr(e, "result", None), "exit_code", None)  # `run(check=True)`: SandboxCommandError
        rt = teams.runtime_error(str(e))
        raise
    finally:
        _hub_ms.reset(tok)
        try:
            attrs = _call_attrs(box, phase, rc if isinstance(rc, int) else None, ms if isinstance(ms, (int, float)) else None, err)
            if rt:
                attrs["rt_err"] = rt
            if ARGS and name.startswith("exec") and ok is not None:
                _cmd_text(box, a, kw, rc, locals().get("out"), t0)
            outer = getattr(auto._TL, "call", None)
            if outer:  # TRL runs the rollout in a thread call, whose record already counts this time
                attrs["nested"], attrs["tool"] = 1, outer
            _write(name, t0, t0, time.time(), ok, attrs, box)
        except Exception:
            _err()


def _patch_hub_direct(mod):
    def wrap_create(create0):
        """`Sandbox.create`, `SandboxPool.create`: the call returns the sandbox this rollout drives."""

        def create(owner, *a, **kw):
            # Harbor's own HF backend creates its sandbox inside the `start` it times (the cell is set): left to it
            if not _active() or _hub_ms.get() is not None:
                return create0(owner, *a, **kw)
            try:
                d = _direct_of(create=True)
                box = Box(next(_SB), d["trial"], "env", T.sub_index() if T.actor_of.get() is not None else None)
                box.phase, box.t_ask = "agent" if d["agent"] else "setup", time.time()
            except Exception:
                _err()
                return create0(owner, *a, **kw)
            sbx, err = None, None
            try:
                sbx = _direct_call(box, "start", create0, (owner, *a), kw, phase="start")
                return sbx
            except BaseException as e:
                err = type(e).__name__
                raise
            finally:
                try:
                    _STATE.counts["sandboxes"] += 1
                    _rec("sbx0", sb=box.sb, trial=box.trial, role="env", backend="hf-sandbox", image=h8(sbx.image if sbx is not None else None),
                         sub=box.sub, t=box.t_ask)  # fmt: skip
                    if sbx is None:
                        _sbx_done(box, False, err)
                    else:
                        box.t_up = time.time()
                        sbx.__dict__["_agprof_box"] = sbx.files.__dict__["_agprof_box"] = box
                        d["boxes"].append(box)
                except Exception:
                    _err()

        return functools.update_wrapper(create, create0)

    _replace(mod.Sandbox, "create", classmethod(wrap_create(vars(mod.Sandbox)["create"].__func__)))
    _replace(mod.SandboxPool, "create", wrap_create(vars(mod.SandboxPool)["create"]))

    kill0 = vars(mod.Sandbox)["_kill"]

    def _kill(self, *a, **kw):
        box = vars(self).get("_agprof_box")
        if box is None or box.closed or not _active():
            return kill0(self, *a, **kw)
        box.t_down0, ok, err = time.time(), False, None
        try:
            out = _direct_call(box, "stop", kill0, (self, *a), kw, phase="teardown")
            ok = True
            return out
        except BaseException as e:
            err = type(e).__name__
            raise
        finally:
            try:
                _sbx_done(box, ok, err)
            except Exception:
                _err()

    _replace(mod.Sandbox, "_kill", functools.update_wrapper(_kill, kill0))

    for meth, name in FILE_CALLS.items():
        orig = vars(mod.SandboxFiles)[meth]

        def call(self, *a, _orig=orig, _name=name, **kw):
            box = vars(self).get("_agprof_box") if _hub_ms.get() is None else None
            if box is None or not _active():
                return _orig(self, *a, **kw)
            return _direct_call(box, _name, _orig, (self, *a), kw)

        _replace(mod.SandboxFiles, meth, functools.update_wrapper(call, orig))


# ---------------------------------------------------------------------------------- sandboxes tracked by the user
# `track(box)`: a sandbox that rollout code drives itself, of any kind (a Podman or Docker container through its CLI, a
# local process box, a client of a remote service). Its `start`, `exec`, `stop` and Harbor's file methods, sync or
# async, are wrapped on the instance, and it joins its rollout's direct trial (agent `direct`) exactly as an HF Sandbox
# driven directly does: the same `trial`, `sbx0`/`sbx` and `tool` records and the same phases. No in-box kit: each
# command already is a host call.
TRACK_AGENT = "direct"
_in_track: contextvars.ContextVar = contextvars.ContextVar("agprof_sbx_in_track", default=None)  # the box a call runs in


def track(box, backend=None, image=None, actor=None):
    """Profile a sandbox your rollout code drives itself, and return it. `box` is any object with Harbor's
    environment method names: `start()`, `exec(command, ...)`, `stop()`, and optionally `upload_file`, `upload_dir`,
    `download_file`, `download_dir`; each may be sync or async, and any it lacks is skipped. Call it inside the
    rollout (a custom `generate_one`, or code it runs), before `start`. `backend` (`"podman"`) and `image` describe the
    sandbox (the image is hashed); `actor` puts it on the lane of one agent of a team (see `actor`), by default the
    agent `actor` names around this call, if any. With no capture active it returns `box` untouched."""
    st = _STATE
    if st is None or not _active() or getattr(box, "__dict__", {}).get("_agprof_box") is not None:
        return box
    try:
        tok = T.actor_of.set(str(actor)[: T.TASK_NAME_MAX]) if actor is not None else None
        try:
            sub = T.sub_index() if T.actor_of.get() is not None else None
        finally:
            if tok is not None:
                T.actor_of.reset(tok)
        d = _direct_of(create=True, agent=TRACK_AGENT)
        b = Box(next(_SB), d["trial"], "env", sub)
        b.phase = "agent" if d["agent"] else "setup"
        for meth in SANDBOX_ENV_METHODS:
            orig = getattr(box, meth, None)
            if callable(orig):
                wrap = _wrap_tracked_async if inspect.iscoroutinefunction(orig) else _wrap_tracked
                setattr(box, meth, functools.update_wrapper(wrap(b, meth, orig), orig))
        box.__dict__["_agprof_box"] = b
        d["boxes"].append(b)
        st.counts["sandboxes"] += 1
        _rec("sbx0", sb=b.sb, trial=b.trial, role="env", backend=_label(backend, 40) if backend else None, image=h8(image), sub=sub, t=time.time())
    except Exception:
        _err()
    return box


def _tracked_begin(box, meth, a, kw):
    """A call into a tracked sandbox starts: its record's name and phase."""
    if meth == "start":
        box.t_ask = time.time()
        return "start", "start"
    if meth == "stop":
        box.t_down0 = time.time()
        return "stop", "teardown"
    if box.phase == "setup" and T.turn_reqs.get():  # the rollout has made a model call: the agent runs
        box.phase = "agent"
    if meth != "exec":
        return meth, box.phase
    box.n_exec += 1
    return "exec " + _cmd_program(a[0] if a else kw.get("command", "")), box.phase


def _tracked_end(box, meth, ok, err):
    if meth == "start" and ok:
        box.t_up = time.time()
    elif meth == "stop" or meth == "start":  # a failed start ends the sandbox too
        _sbx_done(box, ok, err)


def _wrap_tracked(box, meth, orig):
    def call(*a, **kw):
        if not _active() or _in_track.get() is box:  # a call the sandbox makes into itself is part of the outer one
            return orig(*a, **kw)
        name, phase, ok, err = meth, box.phase, False, None
        try:
            name, phase = _tracked_begin(box, meth, a, kw)
        except Exception:
            _err()
        tok = _in_track.set(box)
        try:
            out = _direct_call(box, name, orig, a, kw, phase=phase)
            ok = True
            return out
        except BaseException as e:
            err = type(e).__name__
            raise
        finally:
            _in_track.reset(tok)
            try:
                _tracked_end(box, meth, ok, err)
            except Exception:
                _err()

    return call


def _wrap_tracked_async(box, meth, orig):
    async def call(*a, **kw):
        if not _active() or _in_track.get() is box:
            return await orig(*a, **kw)
        name, phase, ok, err = meth, box.phase, False, None
        try:
            name, phase = _tracked_begin(box, meth, a, kw)
        except Exception:
            _err()
        tok = _in_track.set(box)
        try:
            out = await _timed(box, name, phase, orig, a, kw)
            ok = True
            return out
        except BaseException as e:
            err = type(e).__name__
            raise
        finally:
            _in_track.reset(tok)
            try:
                _tracked_end(box, meth, ok, err)
            except Exception:
                _err()

    return call


def _bearer(headers):
    """The API key a request carries (`Authorization: Bearer`, `x-api-key`, `x-goog-api-key`): every agent SDK
    sends its key in one of these, and the capture proxy hands each rollout its session id as that key."""
    for k, v in headers:
        k = k.lower()
        if k == b"authorization" and v[:7].lower() == b"bearer ":
            return v[7:].strip().decode("latin-1")
        if k in (b"x-api-key", b"x-goog-api-key"):
            return v.strip().decode("latin-1")
    return None


def _patch_asgi(mod):
    cls = mod.Starlette
    orig = vars(cls)["__call__"]

    async def __call__(self, scope, receive, send):
        # an incoming model call to the capture proxy: the engine call it makes in this task is that session's
        if _STATE is not None and scope.get("type") == "http" and str(scope.get("path", "")).endswith(MODEL_ROUTES):
            try:
                _cap.set(h8(_bearer(scope.get("headers") or ())))
            except Exception:
                _err()
        return await orig(self, scope, receive, send)

    _replace(cls, "__call__", functools.update_wrapper(__call__, orig))


def _usage(resp):
    try:
        if "json" not in resp.headers.get("content-type", ""):
            return {}
        return json.loads(resp.content).get("usage") or {}
    except Exception:
        return {}


def _model_cap(request, stream=False):
    """The session hash a request is a model call of, else None: under the capture proxy any POST its task sends
    (an OpenEnv server); else a non-streamed POST to a model route made by a rollout that drives HF Sandboxes itself
    and has one, which is that trial's model call (its first one starts the trial's agent phase). A streamed one is
    left out: its response would be timed to its headers."""
    try:
        if request.method != "POST" or not _active():
            return None
        cap = _cap.get()
        if cap is not None or stream or not request.url.path.endswith(MODEL_ROUTES):
            return cap
        d = _direct_of()
        if d is None or not d["boxes"]:
            return None
        with _STATE.lock:
            first, d["agent"] = not d["agent"], True
            if first:
                for b in d["boxes"]:
                    b.phase = "agent"
        if first:
            _rec("tev", ev="agent-start", t=time.time(), ro=d["trial"])
        return d["cap"]
    except Exception:
        _err()
        return None


def _preq(cap, t0, resp, status):
    try:
        usage = _usage(resp) if resp is not None and status == 200 else {}
        _STATE.counts["preq"] += 1
        _rec("preq", cap=cap, t0=t0, t1=time.time(), p=usage.get("prompt_tokens", usage.get("input_tokens")),
             c=usage.get("completion_tokens", usage.get("output_tokens")), st=status, ro=T.rollout_of.get(), sub=T.sub_index())  # fmt: skip
    except Exception:
        _err()


def _patch_httpx(mod):
    """Model calls through `httpx`/`httpx2`, async and sync clients (OpenAI-compatible SDKs send with them)."""
    acls, cls = mod.AsyncClient, mod.Client
    aorig, orig = vars(acls)["send"], vars(cls)["send"]

    async def asend(self, request, *a, **kw):
        cap = _model_cap(request, kw.get("stream", False))
        if cap is None:
            return await aorig(self, request, *a, **kw)
        t0, resp, status = time.time(), None, None
        try:
            resp = await aorig(self, request, *a, **kw)
            status = resp.status_code
            return resp
        except BaseException as e:
            status = type(e).__name__
            raise
        finally:
            _preq(cap, t0, resp, status)

    def send(self, request, *a, **kw):
        cap = _model_cap(request, kw.get("stream", False))
        if cap is None:
            return orig(self, request, *a, **kw)
        t0, resp, status = time.time(), None, None
        try:
            resp = orig(self, request, *a, **kw)
            status = resp.status_code
            return resp
        except BaseException as e:
            status = type(e).__name__
            raise
        finally:
            _preq(cap, t0, resp, status)

    _replace(acls, "send", functools.update_wrapper(asend, aorig))
    _replace(cls, "send", functools.update_wrapper(send, orig))


def _patch_session(mod):
    cls = mod.HarborSession
    orig = vars(cls)["wait_for_completion"]

    def wait_for_completion(self, *a, **kw):
        if not _active():
            return orig(self, *a, **kw)
        t0, err, ctx = time.time(), None, (None, None, None, None)
        try:
            ctx = auto._ctx()
        except Exception:
            _err()
        try:
            return orig(self, *a, **kw)
        except BaseException as e:
            err = type(e).__name__
            raise
        finally:
            try:
                t1, res = time.time(), getattr(self, "result", None)
                if res is None:  # the server call failed: no trial name, no session id
                    trial = cap = None
                    ok, err = False, err or "transport"
                else:
                    trial, cap, ok = h8(res.trial_name), h8(res.session_id), bool(res.ok)
                    err = err or (None if ok else _label(res.exception_type, 60) or "not ok")
                _STATE.counts["sessions"] += 1
                _rec("ext", ro=ctx[0], trial=trial, cap=cap, ok=ok, err=err, t0=t0, t1=t1)
                attrs = {"src": "sandbox", "phase": "session"}
                if err is not None:
                    attrs["error"] = err
                outer = getattr(auto._TL, "call", None)
                if outer:  # TRL runs the session in a thread call, whose record already counts this time
                    attrs["nested"], attrs["tool"] = 1, outer
                _rec("tool", name="openenv session", tq=t0, t0=t0, t1=t1, ok=ok, ro=ctx[0], g=ctx[1], turn=ctx[2], sub=ctx[3], a=attrs)
            except Exception:
                _err()

    _replace(cls, "wait_for_completion", functools.update_wrapper(wait_for_completion, orig))


_SESSION_EVENTS = {"wait_for_completion": (None, "agent-end"), "verify": ("verification-start", "verification-end")}


def _session_event(ev):
    d = _direct_of() if ev and _active() else None
    if d is not None:
        _rec("tev", ev=ev, t=time.time(), ro=d["trial"])


def _wrap_session_cls(cls):
    """Wrap the `wait_for_completion` and `verify` a `ResourceSession` subclass defines itself: when the rollout
    drives HF Sandboxes itself, the builder splits its calls into the agent's and the verifier's at these events."""
    for name, (ev0, ev1) in _SESSION_EVENTS.items():
        orig = vars(cls).get(name)
        if not callable(orig) or getattr(orig, "_agprof", False):
            continue

        def call(self, *a, _orig=orig, _ev0=ev0, _ev1=ev1, **kw):
            _session_event(_ev0)
            try:
                return _orig(self, *a, **kw)
            finally:
                _session_event(_ev1)

        call = functools.update_wrapper(call, orig)
        call._agprof = True
        _replace(cls, name, call)


def _wrap_factory_cls(cls):
    """Wrap the `create` a `ResourceSessionFactory` subclass defines itself: where no TRL rollout context reaches the
    session (a session worker process, capture/workers.py), its rollout is `ep:<episode_id>`. TRL passes the rollout's
    `rollout_id` as the episode id, and the builder maps it back to the rollout."""
    orig = vars(cls).get("create")
    if not callable(orig) or getattr(orig, "_agprof", False):
        return

    def create(self, *a, _orig=orig, **kw):
        ep = kw.get("episode_id", a[2] if len(a) > 2 else None)
        if ep is not None and _active() and T.rollout_of.get() is None:
            T.rollout_of.set(f"ep:{ep}")
        return _orig(self, *a, **kw)

    create = functools.update_wrapper(create, orig)
    create._agprof = True
    _replace(cls, "create", create)


def _patch_resource_session(mod):
    for base, wrap in ((mod.ResourceSession, _wrap_session_cls), (mod.ResourceSessionFactory, _wrap_factory_cls)):
        todo = list(base.__subclasses__())
        while todo:  # the subclasses defined before this hook
            c = todo.pop()
            wrap(c)
            todo += c.__subclasses__()

        def __init_subclass__(cls, _base=base, _wrap=wrap, **kw):  # and every one defined after it (after `restore`: nothing)
            super(_base, cls).__init_subclass__(**kw)
            if _STATE is not None:
                _wrap(cls)

        base.__init_subclass__ = classmethod(__init_subclass__)


_PATCH = {"factory": _patch_factory, "trial": _patch_trial, "trial_events": lambda mod: None, "installed_agent": lambda mod: None, "hub": _patch_hub,
          "hub_direct": _patch_hub_direct, "proxy_in": _patch_asgi, "model_http": _patch_httpx, "model_http2": _patch_httpx,
          "session": _patch_session, "resource_session": _patch_resource_session}  # fmt: skip
