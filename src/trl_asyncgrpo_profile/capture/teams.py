"""
Teams of agents that share a message board (the `async_grpo_teams` example): what each agent does round by round, the
board's own costs, the Podman exec overhead, and the CPU of everything the teams run on.

The example calls these, each guarded so it runs without agprof:

    script = teams.board_tool(LEGION_TOOL_SCRIPT)          # the board CLI times itself (lock wait, file I/O, polls)
    podman run ... *teams.box_args(board_dir, agent) ...   # every bash in the box stamps its start
    with actor(agent.name), teams.round():                 # one agent's round, for the barrier waits
        ...
    teams.collect(board_dir, error=..., grades=...)        # at the team's end, before the board dir is removed

Every call does nothing with no capture active. Records (the rollout worker's log):

- `tround`: one agent's round: `ro`, `sub`, `r` (0, 1, ...), `t0`, `t1`.
- `tboard`: one board call, timed by the instrumented `legion-tool` inside the box (same kernel clock as the host):
  `ro`, `sub`, `cmd` (`post`, `read`, `wait`, `list`, ...), `args` (a summary: flags and sizes, no text), `ps` (the
  process's start, from /proc/self/stat against /proc/uptime, 10 ms ticks), `t0` (the script's first line ran), `t1` (it exited), `lw`/`ln`
  (seconds waiting for the board's fcntl lock, and how many locks), `lwx` (of which exclusive), `lh` (seconds the lock
  was held), `rs`/`rb` (board read seconds and bytes), `ws`/`wb` (write), `ss`/`sn` (seconds sleeping between
  `wait` polls, and polls), `n` (messages returned), `rc`, `err` (the error's type).
- `tsh`: the start of a bash inside a box (`BASH_ENV` hook): `ro`, `sub`, `pid`, `t`. The first one inside a host
  exec call is that command starting, so `t - exec.t0` is what `podman exec` took before it.
- `tteam`: the team's end: `ro`, `board` (the board dir's name, as the CPU sampler sees it), `names`, `error`,
  `grades`, `n_board`, `n_sh`, `lost` (lines that did not parse).
- `tthr`: a thread of the rollout worker first seen: `ident`, `nid` (native id), `name`.

A sampler process (capture/teams_sampler.py), started with the first call, writes `ext/teams-<host>-<pid>.jsonl`:
CPU per second of the rollout worker's threads and its reaped children (the `podman` CLI calls), of conmon/crun, and
of each box (by its pid namespace); and py-spy stacks of the rollout worker over the whole capture, every thread.
"""

import contextlib
import json
import os
import subprocess
import sys
import threading
import time

from . import tools as T


BOARD_MOUNT = "/run/legion-board"  # where every box of a team mounts the team's board dir
SUBDIR = ".agprof"  # the profiler's files inside the board dir
_lock = threading.Lock()
_rounds = {}  # (ro, sub) -> rounds started
_started = [False]


def _log():
    return T._LOG


def _start():
    """Once per process, with the first call: the sampler process and the thread-name recorder."""
    log = _log()
    if log is None or _started[0]:
        return
    with _lock:
        if _started[0]:
            return
        _started[0] = True
    try:
        out = log.out
        ext = os.path.join(out, "ext")
        os.makedirs(ext, exist_ok=True)
        err = open(os.path.join(ext, f"teams-sampler-{os.getpid()}.log"), "ab")
        subprocess.Popen([sys.executable, "-m", "trl_asyncgrpo_profile.capture.teams_sampler", out, str(os.getpid())],
                         stdin=subprocess.DEVNULL, stdout=err, stderr=err, start_new_session=True)  # fmt: skip
    except Exception as e:  # noqa: BLE001
        log.rec("tthr", t=time.time(), err=f"sampler not started: {type(e).__name__}")
    threading.Thread(target=_names, daemon=True, name="agprof-teams-names").start()


def _names():
    """Every 2 s, the threads not seen yet, so py-spy's thread ids and /proc's native ids get their Python names."""
    seen = set()
    while _log() is not None:
        for th in threading.enumerate():
            if th.ident not in seen:
                seen.add(th.ident)
                _log().rec("tthr", t=time.time(), ident=th.ident, nid=th.native_id, name=th.name[:64])
        time.sleep(2.0)


# ------------------------------------------------------------------------------------------------------- the board CLI
# Put in front of the script's own code (after its imports): times the board's lock, reads and writes, the `wait`
# polls, and appends one line per call to the board dir. Plain Python, no import beyond the standard library.
_PRELUDE = r'''
import atexit as _ap_atexit, builtins as _ap_builtins
_ap_c = time.perf_counter
_ap = {"t0": time.time(), "lw": 0.0, "ln": 0, "lwx": 0, "lh": 0.0, "rs": 0.0, "rb": 0, "ws": 0.0, "wb": 0, "ss": 0.0, "sn": 0, "rc": 0, "out": None}
_ap_open, _ap_flock, _ap_sleep, _ap_exit, _ap_print = _ap_builtins.open, fcntl.flock, time.sleep, sys.exit, _ap_builtins.print


class _ApFile:
    def __init__(s, f):
        s._f, s._lk = f, None
    def __enter__(s):
        return s
    def __exit__(s, *e):
        s.close()
    def close(s):
        c = _ap_c(); s._f.close(); _ap["ws"] += _ap_c() - c
        if s._lk is not None:
            _ap["lh"] += _ap_c() - s._lk; s._lk = None
    def fileno(s):
        return s._f.fileno()
    def __iter__(s):
        return s
    def __next__(s):
        c = _ap_c()
        try:
            line = next(s._f)
        finally:
            _ap["rs"] += _ap_c() - c
        _ap["rb"] += len(line)
        return line
    def read(s, *a):
        c = _ap_c(); d = s._f.read(*a); _ap["rs"] += _ap_c() - c; _ap["rb"] += len(d); return d
    def write(s, d):
        c = _ap_c(); n = s._f.write(d); _ap["ws"] += _ap_c() - c; _ap["wb"] += len(d); return n
    def __getattr__(s, k):
        return getattr(s._f, k)


def _ap_open_w(path, *a, **kw):
    f = _ap_open(path, *a, **kw)
    return _ApFile(f) if str(path).startswith("/run/legion-board/") else f


def _ap_flock_w(f, op):
    c = _ap_c(); r = _ap_flock(f, op); d = _ap_c() - c
    if not op & fcntl.LOCK_UN:
        _ap["lw"] += d; _ap["ln"] += 1; _ap["lwx"] += bool(op & fcntl.LOCK_EX)
        if isinstance(f, _ApFile):
            f._lk = _ap_c()
    return r


def _ap_sleep_w(s):
    c = _ap_c(); _ap_sleep(s); _ap["ss"] += _ap_c() - c; _ap["sn"] += 1


def _ap_exit_w(code=0):
    _ap["rc"] = code if isinstance(code, int) else 1
    _ap_exit(code)


def _ap_print_w(*a, **kw):
    if a and isinstance(a[0], str) and _ap["out"] is None:
        _ap["out"] = a[0][:200000]
    return _ap_print(*a, **kw)


def _ap_done():
    try:
        t1 = time.time()
        rec = {k: (round(v, 6) if isinstance(v, float) else v) for k, v in _ap.items() if k != "out"}
        rec["t1"], rec["pid"], rec["agent"] = t1, os.getpid(), globals().get("AGENT")
        argv = sys.argv[1:]
        rec["cmd"] = "list" if argv == ["--list"] else (argv[0].rsplit(".", 1)[-1][:16] if argv else "none")
        try:
            raw = sys.argv[3] if len(sys.argv) == 4 and sys.argv[3] != "-" else "{}"
            args = json.loads(raw) if len(raw) < 100000 else {}
            rec["args"] = {k: (v if isinstance(v, bool) or (isinstance(v, int) and k != "reply_to") else len(v) if isinstance(v, str) and k == "text" else True)
                           for k, v in args.items()} if isinstance(args, dict) else None
            if len(sys.argv) == 4 and sys.argv[3] == "-":
                rec["args"] = {"stdin": True}
        except Exception:
            rec["args"] = None
        out = _ap["out"]
        if out:
            try:
                o = json.loads(out)
                if isinstance(o, dict):
                    if "error" in o:
                        rec["err"] = str(o["error"]).split(":", 1)[0][:40]
                    for k in ("messages", "events"):
                        if isinstance(o.get(k), list):
                            rec["n"] = len(o[k])
            except Exception:
                pass
        with _ap_open("/proc/self/stat") as f:
            ticks = int(f.read().rsplit(")", 1)[1].split()[19])
        with _ap_open("/proc/uptime") as f:
            up = float(f.read().split()[0])
        rec["ps"] = round(time.time() - (up - ticks / os.sysconf("SC_CLK_TCK")), 3)  # 10 ms ticks
        fd = os.open("/run/legion-board/.agprof/calls.jsonl", os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o666)
        try:
            os.write(fd, (json.dumps(rec) + "\n").encode())
        finally:
            os.close(fd)
    except Exception:
        pass


if os.path.isdir("/run/legion-board/.agprof"):
    _ap_builtins.open, fcntl.flock, time.sleep, sys.exit, _ap_builtins.print = _ap_open_w, _ap_flock_w, _ap_sleep_w, _ap_exit_w, _ap_print_w
    _ap_atexit.register(_ap_done)
'''


def board_tool(script):
    """The board CLI's source with the timing prelude put after its first import line; unchanged with no capture."""
    if _log() is None:
        return script
    _start()
    lines = script.split("\n")
    at = next((i for i, line in enumerate(lines) if line.startswith("import ")), None)
    if at is None or "fcntl" not in lines[at]:
        return script
    return "\n".join(lines[: at + 1] + [_PRELUDE] + lines[at + 1 :])


# ---------------------------------------------------------------------------------------------------------- the boxes
_HOOK = (
    # every bash in the box (a `bash -c` of each tool call, the verifier's) logs its start: no fork, no trap, no output
    'printf "%s %s %s\\n" "$AGPROF_TEAM_AGENT" "$$" "$EPOCHREALTIME" 2>/dev/null >> "${BASH_SOURCE%/*}/sh.log"\n'
)


def box_args(board_dir, agent):
    """Extra `podman run` arguments for one agent's box: the bash start hook (`BASH_ENV`) and the box's names, which
    the CPU sampler reads from the box's PID 1 to tell the boxes apart. Empty with no capture."""
    if _log() is None:
        return []
    _start()
    try:
        d = os.path.join(board_dir, SUBDIR)
        os.makedirs(d, exist_ok=True)
        os.chmod(d, 0o777)  # rootless boxes write here as their own (mapped) users
        hook = os.path.join(d, "hook.sh")
        if not os.path.exists(hook):
            with open(hook, "w") as f:
                f.write(_HOOK)
    except OSError:
        return []
    return ["-e", f"BASH_ENV={BOARD_MOUNT}/{SUBDIR}/hook.sh", "-e", f"AGPROF_TEAM_AGENT={agent}",
            "-e", f"AGPROF_TEAM={os.path.basename(os.path.normpath(board_dir))}"]  # fmt: skip


# --------------------------------------------------------------------------------------------------------- the rounds
@contextlib.contextmanager
def round():  # noqa: A001
    """One round of the agent named by the enclosing `actor(name)`: a `tround` record when it ends."""
    log = _log()
    if log is None or T.actor_of.get() is None:
        yield
        return
    _start()
    ro, sub = T.rollout_of.get(), T.sub_index()
    with _lock:
        r = _rounds.get((ro, sub), 0)
        _rounds[(ro, sub)] = r + 1
    t0 = time.time()
    try:
        yield
    finally:
        log.rec("tround", ro=ro, sub=sub, r=r, t0=t0, t1=time.time())


# ------------------------------------------------------------------------------------------------- the team's end
def _sub_of(name, cache):
    """The rollout's index for agent `name`, as `actor(name)` gives it."""
    if name not in cache:
        tok = T.actor_of.set(str(name)[: T.TASK_NAME_MAX])
        try:
            cache[name] = T.sub_index()
        finally:
            T.actor_of.reset(tok)
    return cache[name]


def collect(board_dir, error=None, grades=None):
    """At the team's end (before its board dir is removed): the board calls and bash starts its boxes logged, and one
    `tteam` record. Call it in the rollout's own context."""
    log = _log()
    if log is None:
        return
    ro, subs, names, lost, n_board, n_sh = T.rollout_of.get(), {}, set(), 0, 0, 0
    d = os.path.join(board_dir, SUBDIR)
    try:
        with open(os.path.join(d, "calls.jsonl")) as f:
            for line in f:
                try:
                    c = json.loads(line)
                except ValueError:
                    lost += 1
                    continue
                agent = c.pop("agent", None)
                names.add(agent)
                log.rec("tboard", ro=ro, sub=_sub_of(agent, subs) if agent else None, **c)
                n_board += 1
    except OSError:
        pass
    try:
        with open(os.path.join(d, "sh.log")) as f:
            for line in f:
                parts = line.split()
                if len(parts) != 3:
                    lost += 1
                    continue
                try:
                    log.rec("tsh", ro=ro, sub=_sub_of(parts[0], subs), pid=int(parts[1]), t=float(parts[2].replace(",", ".")))
                    n_sh += 1
                except ValueError:
                    lost += 1
    except OSError:
        pass
    with _lock:
        for k in [k for k in _rounds if k[0] == ro]:
            del _rounds[k]
    log.rec("tteam", ro=ro, t=time.time(), board=os.path.basename(os.path.normpath(board_dir)), names={n: s for n, s in subs.items()},
            error=str(error).split(":", 1)[0][:60] if error else None, err_class=runtime_error(str(error)) if error else None,
            grades=grades, n_board=n_board, n_sh=n_sh, lost=lost)  # fmt: skip


def runtime_error(text):
    """A container runtime's own failure, by its message: `exec exit-file race` (Podman's exec exit file missing when
    many execs start at once), `OCI runtime`, `podman` (any other `Error:` from the CLI); None for anything else."""
    if not text or "Error:" not in text:
        return None
    if "/exit" in text and ("no such file" in text or "open " in text):
        return "exec exit-file race"
    if "OCI runtime" in text or "crun:" in text or "runc:" in text:
        return "OCI runtime"
    return "podman"
