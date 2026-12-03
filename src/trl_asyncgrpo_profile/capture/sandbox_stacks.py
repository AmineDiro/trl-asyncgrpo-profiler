"""
Stack samples of the Python processes inside a sandbox: opt-in, one sandbox in N (`AGPROF_SANDBOX_STACKS=N`).

py-spy records each Python process of the box in back-to-back chunks (`--rate 20 --duration 5 --format raw --idle
--nonblocking`), so each chunk has a time window and the process's ancestry, which ties it to the command that ran
it. Who runs py-spy depends on where the box is:

- a box on this machine whose processes the host can see (rootless Podman, Apptainer): the env server runs it from
  the host. The box is found by its pid namespace (the kit's install exec reports `pidns`); a host pid maps to its box
  pid through the last field of `/proc/<pid>/status` `NSpid`. When the box's root is a FUSE mount the host cannot
  read (Apptainer), py-spy runs as `nsenter -U --preserve-credentials -t <pid> py-spy ...`.
- an HF Sandbox (dedicated: root, ptrace allowed): the static py-spy binary is uploaded with the environment's public
  `upload_file`, a small `sh` sampler runs in the box (public `exec`) and writes chunk files; they come back with an
  exec of the same script every `AGPROF_SANDBOX_PULL_S` seconds and once at `stop`. Pooled HF Sandboxes do not get
  here (Harbor runs on dedicated ones), and a box where the agent user is not root is turned off.

    if sandbox_stacks.stacks_wanted(box):
        await sandbox_stacks.start(env, box, info)    # right after the kit's install exec; `info` its facts or None
    ...
    await sandbox_stacks.stop(env, box)                # in the stop wrapper, before the kit's final pull

Records (the env server's log): `sbstk` (`sb`, `on`, `how`: `host`, `host-nsenter`, `inside`; `why` when off, `rate`,
`chunk_s`, `pid`: the inside sampler's box pid; again at stop with `chunks`, `samples`), `istk` per chunk (`sb`, `pid`
and `anc`: box pids of the process and its ancestors, `t0`, `t1`, `clk`: `host` or `sb` for the box's own clock, `n`
samples, `file` relative to the log's directory, under `stacks/`). Nothing here raises; a failure turns stacks off for that sandbox with a one-phrase `why`.

What py-spy records: function names and file names (shortened to module paths or base names, its default) with line
numbers. No local variables (that needs `dump --locals`), no arguments, no command lines, no environment.
"""

import asyncio
import contextvars
import os
import re
import shlex
import shutil
import signal
import subprocess
import sys
import threading
import time

from . import tools as T


RATE = 20  # Hz
CHUNK_S = 5.0
SCAN_S = 1.0  # how often the box is searched for Python processes
MIN_AGE_S = 1.0  # a process is sampled once it has lived this long
MAX_PROCS = 4  # processes sampled at once per sandbox, oldest first (the in-box server, the agent, its tools)
ANC = 8  # ancestors kept per process
INSIDE_BACKENDS = ("hf-sandbox",)  # remote boxes where py-spy runs inside
PULL_S = 30.0
EXEC_S = 5.0  # bound on each exec of the inside sampler
START_S = 8.0  # bound on the whole inside start (sampler script, py-spy upload, start exec), on the sandbox's start path
FINAL_S = 3.0  # bound on the inside sampler's last pull, which `stop` waits for
FAILS = 3  # the inside puller gives up after this many failed pulls in a row (the box is gone)
MAX_PULL = 4 << 20  # bytes of chunk files per pull
_PY = re.compile(r"python[0-9.]*")
_STACK = re.compile(r"(.{1,8000}) (\d{1,9})")
_INDEX = re.compile(r"k (\d{1,10}) ([0-9,]{1,120}|-) (\d{1,12}\.\d{1,9}) (\d{1,12}\.\d{1,9}) (\d{1,6}) (-?\d{1,4})")

_RUNS = {}  # (log id, sb) -> HostSampler or Inside


def every():
    """N from `AGPROF_SANDBOX_STACKS` (one sandbox in N), 0 when off."""
    v = os.environ.get("AGPROF_SANDBOX_STACKS", "").strip()
    return int(v) if v.isdigit() else 0


def stacks_wanted(box):
    """True for one agent sandbox in N (by its number) when `AGPROF_SANDBOX_STACKS=N`; never for a verifier box."""
    n = every()
    return n > 0 and box.role == "env" and box.trial is not None and box.sb % n == 0


def _settings():
    def num(name, default, lo, hi):
        try:
            return min(hi, max(lo, float(os.environ.get(name) or default)))
        except ValueError:
            return default

    return int(num("AGPROF_SANDBOX_STACKS_RATE", RATE, 1, 200)), num("AGPROF_SANDBOX_STACKS_CHUNK_S", CHUNK_S, 1, 60)


def pyspy_binary():
    """`AGPROF_PYSPY`, else `py-spy` on PATH, else next to this Python (the `py-spy` wheel in the same venv)."""
    for p in (os.environ.get("AGPROF_PYSPY"), shutil.which("py-spy"), os.path.join(os.path.dirname(sys.executable), "py-spy")):
        if p and os.path.isfile(p) and os.access(p, os.X_OK):
            return p
    return None


def _rec(kind, **fields):
    log = T._LOG
    if log is not None:
        log.rec(kind, **fields)


def _key(box):
    return (id(T._LOG), box.sb)


# ------------------------------------------------------------------------------------------------ host side
def _read(path):
    try:
        with open(path) as f:
            return f.read()
    except OSError:
        return None


def _ns(pid):
    try:
        return os.readlink(f"/proc/{pid}/ns/pid")
    except OSError:
        return None


def _status(pid):
    """(ppid, box pid) from /proc/<pid>/status, or None."""
    s = _read(f"/proc/{pid}/status")
    if s is None:
        return None
    ppid = nspid = None
    for line in s.splitlines():
        if line.startswith("PPid:"):
            ppid = int(line.split()[1])
        elif line.startswith("NSpid:"):
            nspid = int(line.split()[-1])
    return ppid, nspid


def _start_ticks(pid):
    s = _read(f"/proc/{pid}/stat")
    try:
        return int(s.rsplit(")", 1)[1].split()[19])
    except (AttributeError, IndexError, ValueError):
        return None


def box_processes(pidns):
    """Host pids of the processes in the pid namespace `pidns` (`pid:[N]`)."""
    out = []
    for d in os.listdir("/proc"):
        if d.isdigit() and _ns(d) == pidns:
            out.append(int(d))
    return out


def is_python(pid):
    try:
        exe = os.path.basename(os.readlink(f"/proc/{pid}/exe"))
    except OSError:
        exe = ""
    comm = (_read(f"/proc/{pid}/comm") or "").strip()
    return bool(_PY.fullmatch(exe) or _PY.fullmatch(comm))


def ancestry(pid, pidns):
    """Box pids of `pid`'s ancestors inside the same box, nearest first."""
    out = []
    st = _status(pid)
    while st and st[0] and len(out) < ANC:
        ppid = st[0]
        if _ns(ppid) != pidns:
            break
        st = _status(ppid)
        if not st or st[1] is None:
            break
        out.append(st[1])
    return out


class HostSampler:
    """py-spy from the host on the Python processes of one box, in a thread of its own."""

    def __init__(self, sb, pidns, binary, nsenter, rate, chunk_s, log):
        self.sb, self.pidns, self.bin, self.nsenter, self.rate, self.chunk_s, self.log = sb, pidns, binary, nsenter, rate, chunk_s, log
        self.dir = os.path.join(log.out, "stacks")
        self.prefix = f"{log.lane}-sb{sb}"
        self.stop_ev = threading.Event()
        self.running = {}  # (host pid, start ticks) -> [Popen, t0, box pid, anc, chunk number, file]
        self.done = set()  # targets that exited
        self.chunks = self.samples = 0
        self.why = None
        self.tck = os.sysconf("SC_CLK_TCK")
        self.thread = threading.Thread(target=self._run, daemon=True, name=f"agprof-stacks-sb{sb}")

    def _cmd(self, hpid, out):
        cmd = [self.bin, "record", "--pid", str(hpid), "--rate", str(self.rate), "--duration", str(int(round(self.chunk_s))),
               "--format", "raw", "--idle", "--nonblocking", "-o", out]  # fmt: skip
        if self.nsenter:
            cmd = [self.nsenter, "-U", "--preserve-credentials", "-t", str(hpid), *cmd]
        return cmd

    def _launch(self, key, bpid, anc, k):
        name = f"{self.prefix}-p{bpid}-{key[1]}-{k}.txt"
        path = os.path.join(self.dir, name)
        with open(path + ".err", "wb") as err:  # a file, not a pipe: py-spy never blocks on a full pipe
            p = subprocess.Popen(self._cmd(key[0], path), stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=err,
                                 start_new_session=True)  # fmt: skip
        self.running[key] = [p, time.time(), bpid, anc, k, name]

    def _harvest(self, key):
        p, t0, bpid, anc, k, name = self.running.pop(key)
        t1 = time.time()
        path = os.path.join(self.dir, name)
        err = (_read(path + ".err") or "")[:4096]
        try:
            os.remove(path + ".err")
        except OSError:
            pass
        n = 0
        try:
            with open(path) as f:
                for line in f:
                    m = _STACK.fullmatch(line.rstrip("\n"))
                    if m:
                        n += int(m.group(2))
        except OSError:
            pass
        if n:
            self.chunks += 1
            self.samples += n
            self.log.rec("istk", sb=self.sb, pid=bpid, anc=anc, t0=t0, t1=t1, clk="host", n=n, file=f"stacks/{name}")
        elif os.path.exists(path):
            os.remove(path)
        alive = os.path.exists(f"/proc/{key[0]}") and _start_ticks(key[0]) == key[1]
        if not n and alive and "Permission Denied" in err and not self.chunks:
            self.why = "ptrace denied"
        if not alive or (not n and p.returncode not in (0, None)):
            self.done.add(key)
        return k

    def _run(self):
        try:
            os.makedirs(self.dir, exist_ok=True)
            while not self.stop_ev.is_set() and self.why is None and not self.log._closed:
                for key in [key for key, r in self.running.items() if r[0].poll() is not None]:
                    k = self._harvest(key)
                    if key not in self.done and self.why is None and not self.stop_ev.is_set():
                        self._launch(key, *self._target(key), k + 1)
                self._scan()
                self.stop_ev.wait(SCAN_S if not self.running else min(SCAN_S, 0.25))
        except Exception as e:  # noqa: BLE001
            self.why = self.why or f"sampler failed: {type(e).__name__}"
        finally:
            self._finish()

    def _target(self, key):
        st = _status(key[0])
        return (st[1] if st else None), ancestry(key[0], self.pidns)

    def _scan(self):
        if len(self.running) >= MAX_PROCS:
            return
        try:
            up = float(_read("/proc/uptime").split()[0])
        except (AttributeError, ValueError):
            return
        found = []
        for hpid in box_processes(self.pidns):
            ticks = _start_ticks(hpid)
            key = (hpid, ticks)
            if ticks is None or key in self.running or key in self.done or up - ticks / self.tck < MIN_AGE_S:
                continue
            if is_python(hpid):
                found.append(key)
        for key in sorted(found, key=lambda k: k[1])[: MAX_PROCS - len(self.running)]:
            bpid, anc = self._target(key)
            if bpid is not None:
                self._launch(key, bpid, anc, 0)

    def _finish(self):
        """SIGINT makes py-spy write what it has; give it a moment, then harvest."""
        for r in self.running.values():
            try:
                r[0].send_signal(signal.SIGINT)
            except OSError:
                pass
        end = time.time() + 3.0
        while self.running and time.time() < end:
            for key in [key for key, r in self.running.items() if r[0].poll() is not None]:
                self._harvest(key)
            time.sleep(0.05)
        for key in list(self.running):
            self.running[key][0].kill()
            self.running[key][0].wait()
            self._harvest(key)
        self.log.rec("sbstk", sb=self.sb, t=time.time(), chunks=self.chunks, samples=self.samples, why=self.why)

    def start(self):
        self.thread.start()

    def stop(self):
        """Returns at once; the thread writes the last chunks within ~3 s."""
        self.stop_ev.set()


def _host_mode(pidns):
    """('host' | 'host-nsenter', host pids) or (None, why)."""
    if not pidns:
        return None, "no pid namespace from the install exec"
    if pidns == _ns("self"):
        return None, "the sandbox shares the env server's pid namespace"
    pids = box_processes(pidns)
    if not pids:
        return None, "the sandbox's processes are not visible from the host"
    try:
        os.listdir(f"/proc/{pids[0]}/root/")
        return "host", pids
    except PermissionError:
        return "host-nsenter", pids
    except OSError:
        return "host", pids


# ----------------------------------------------------------------------------------------------- inside (HF)
# The in-box sampler. POSIX sh; py-spy and this script sit in $S. Index lines: `k <pid> <anc,...> <t0> <t1> <i> <rc>`.
#   sh stk.sh run <rate> <chunk s> <max>     every second: a Python process (by /proc/<pid>/exe) alive >= 1 s gets a
#                                            loop of py-spy chunks until it exits or `stop` appears
#   sh stk.sh pull <index offset> [final]   `== off <why>` if off, `== index <off> <n>` + bytes, then each new chunk
#                                            file as `== c <name> <n>` + bytes (and removes it); `final` stops first
STK_SH = r"""#!/bin/sh
S=${0%/*}
case $1 in
run)
  rate=$2 chunk=$3 max=$4
  printf '%s\n' "$$" > "$S/pid"
  tck=$(getconf CLK_TCK 2>/dev/null || echo 100)
  [ "$(id -u)" = 0 ] || { echo 'not root inside' > "$S/off"; exit 0; }
  while [ ! -e "$S/stop" ] && [ ! -e "${S%/*}/stop" ] && [ ! -e "$S/off" ]; do  # or the kit's final pull
    read -r up _ < /proc/uptime; up=${up%.*}
    for d in /proc/[0-9]*; do
      p=${d#/proc/}
      [ -e "$S/on.$p" ] && continue
      e=$(readlink "$d/exe" 2>/dev/null) || continue
      case ${e##*/} in python | python[0-9]*) ;; *) continue ;; esac
      st=; read -r st 2>/dev/null < "$d/stat" || continue
      set -- ${st##*) }
      [ $((up - ${20} / tck)) -ge 1 ] || continue
      n=0; for f in "$S"/on.*; do [ -e "$f" ] && n=$((n + 1)); done
      [ $n -ge "$max" ] && break
      a=; q=$2; i=0
      while [ "$q" -gt 1 ] && [ $i -lt 8 ]; do
        a="$a${a:+,}$q"; s2=; read -r s2 2>/dev/null < "/proc/$q/stat" || break
        set -- ${s2##*) }; q=$2; i=$((i + 1))
      done
      : > "$S/on.$p"
      (
        k=0
        while [ -d "/proc/$p" ] && [ ! -e "$S/stop" ]; do
          t0=$(date +%s.%N)
          case $t0 in *.) t0=${t0}0 ;; *[!0-9.]*) t0=$(date +%s).0 ;; esac  # busybox prints %N as nothing or as is
          "$S/py-spy" record --pid "$p" --rate "$rate" --duration "$chunk" --format raw --idle --nonblocking -o "$S/c.$p.$k" > "$S/e.$p" 2>&1 &
          printf '%s\n' "$!" > "$S/sp.$p"
          [ -e "$S/stop" ] && kill -INT "$!" 2>/dev/null  # the final pull may have read the previous chunk's pid
          wait $!
          rc=$?
          t1=$(date +%s.%N)
          case $t1 in *.) t1=${t1}0 ;; *[!0-9.]*) t1=$(date +%s).0 ;; esac
          if [ -s "$S/c.$p.$k" ]; then
            printf 'k %s %s %s %s %s %s\n' "$p" "${a:--}" "$t0" "$t1" "$k" "$rc" >> "$S/index"
          elif [ $rc != 0 ]; then
            [ -d "/proc/$p" ] && grep -q 'Permission' "$S/e.$p" 2>/dev/null && [ ! -s "$S/index" ] && echo 'ptrace denied' > "$S/off"
            break
          fi
          k=$((k + 1))
        done
        rm -f "$S/on.$p" "$S/sp.$p" "$S/e.$p"
      ) </dev/null >/dev/null 2>&1 &
    done
    sleep 1
  done
  ;;
pull)
  off=$2
  if [ "${3-}" = final ]; then
    : > "$S/stop"
    for f in "$S"/sp.*; do [ -e "$f" ] && read -r x < "$f" && kill -INT "$x" 2>/dev/null; done
    i=0; while [ $i -lt 20 ]; do n=0; for f in "$S"/on.*; do [ -e "$f" ] && n=1; done; [ $n = 0 ] && break; sleep 0.1; i=$((i + 1)); done
  fi
  [ -s "$S/off" ] && { printf '== off '; head -c 80 "$S/off"; }
  sz=$(wc -c 2>/dev/null < "$S/index"); sz=$((${sz:-0} + 0))
  [ "$off" -gt "$sz" ] && off=$sz
  printf '== index %s %s\n' "$off" $((sz - off))
  tail -c +$((off + 1)) "$S/index" 2>/dev/null | head -c $((sz - off))
  tail -c +$((off + 1)) "$S/index" 2>/dev/null | head -c $((sz - off)) | while read -r _ p _ _ _ k _; do
    f="$S/c.$p.$k"; [ -f "$f" ] || continue
    n=$(wc -c < "$f"); printf '== c c.%s.%s %s\n' "$p" "$k" "$n"; cat "$f"; rm -f "$f"
  done
  printf '== end\n'
  ;;
esac
"""


def _box_exec(env, command, timeout, **kw):
    """The environment class's own public `exec` (not the instance wrapper: these are not the trial's calls)."""
    return asyncio.wait_for(type(env).exec(env, command, timeout_sec=int(timeout), **kw), timeout)


def parse_pull(text, max_bytes=MAX_PULL):
    """What one pull of the in-box sampler printed: (index lines, {chunk name: {stack: n}}, why off or None, ok)."""
    if isinstance(text, bytes):
        text = text.decode("utf-8", "replace")
    lines = text[: max_bytes + 65536].split("\n")
    index, chunks, why, ok = [], {}, None, False
    cur = None
    for line in lines:
        if line.startswith("== "):
            head = line[3:].split(" ")
            cur = None
            if head[0] == "off":
                why = " ".join(re.sub(r"[^a-z ]", "", " ".join(head[1:])).split())[:40] or "off"
            elif head[0] == "index":
                cur = "index"
            elif head[0] == "c" and len(head) == 3 and re.fullmatch(r"c\.\d{1,10}\.\d{1,6}", head[1]):
                cur = chunks.setdefault(head[1], {})
            elif head[0] == "end":
                ok = True
            continue
        if cur == "index":
            m = _INDEX.fullmatch(line)
            if m:
                index.append({"pid": int(m.group(1)), "anc": [int(x) for x in m.group(2).split(",") if x.isdigit()][:ANC],
                              "t0": float(m.group(3)), "t1": float(m.group(4)), "k": int(m.group(5)), "rc": int(m.group(6))})  # fmt: skip
        elif isinstance(cur, dict):
            m = _STACK.fullmatch(line)
            if m and m.group(1).isprintable():
                cur[m.group(1)] = cur.get(m.group(1), 0) + int(m.group(2))
    return index, chunks, why, ok


class Inside:
    """py-spy inside a remote box: uploaded, started and pulled through the environment's public methods."""

    def __init__(self, env, box, d, rate, chunk_s, log):
        self.env, self.box, self.S, self.rate, self.chunk_s, self.log = env, box, d.rstrip("/") + "/stk", rate, chunk_s, log
        self.dir = os.path.join(log.out, "stacks")
        self.prefix = f"{log.lane}-sb{box.sb}"
        self.off = 0
        self.chunks = self.samples = 0
        self.why = None
        self.lock = asyncio.Lock()
        self.task = None
        self.done = False
        self.pid = None  # the sampler's box pid: the builder folds its processes (sleeps, subshells, py-spy) into its row

    async def begin(self, binary):
        S = shlex.quote(self.S)
        out = await _box_exec(self.env, f"mkdir -p {S} && cat > {S}/stk.sh <<'__AGPROF_STK__'\n{STK_SH}__AGPROF_STK__\necho ok", EXEC_S, user="root")
        if "ok" not in (out.stdout or ""):
            return "could not write the sampler"
        await type(self.env).upload_file(self.env, binary, f"{self.S}/py-spy")
        cmd = (f"chmod 755 {S}/py-spy && {S}/py-spy --version >/dev/null 2>&1 || {{ echo nobin; exit 0; }}; "
               f"setsid sh {S}/stk.sh run {self.rate} {int(round(self.chunk_s))} {MAX_PROCS} </dev/null >/dev/null 2>&1 & echo ok $!")  # fmt: skip
        out = await _box_exec(self.env, cmd, EXEC_S, user="root")
        if "nobin" in (out.stdout or ""):
            return "py-spy does not run in the sandbox"
        if "ok" not in (out.stdout or ""):
            return "could not start the sampler"
        m = re.search(r"^ok (\d{1,10})$", out.stdout or "", re.M)
        self.pid = int(m.group(1)) if m else None
        self.task = contextvars.Context().run(asyncio.ensure_future, self._puller())  # belongs to no trial
        return None

    async def _puller(self):
        period = float(os.environ.get("AGPROF_SANDBOX_PULL_S") or PULL_S)
        fails = 0
        while not self.done and fails < FAILS and T._LOG is self.log:
            await asyncio.sleep(period)
            fails = 0 if await self.pull(False) else fails + 1

    async def pull(self, final):
        """One pull of the sampler's chunks; True when it worked."""
        ok = False
        async with self.lock:
            if self.done:
                return False
            try:
                out = await _box_exec(self.env, f"sh {shlex.quote(self.S)}/stk.sh pull {self.off}" + (" final" if final else ""),
                                      FINAL_S if final else EXEC_S, user="root")  # fmt: skip
                text = out.stdout or ""
                index, chunks, why, _ = parse_pull(text)
                m = re.search(r"^== index (\d+) (\d+)$", text, re.M)
                if m:
                    self.off = int(m.group(1)) + int(m.group(2))
                self.why = self.why or why
                os.makedirs(self.dir, exist_ok=True)
                for r in index:
                    stacks = chunks.get(f"c.{r['pid']}.{r['k']}")
                    if not stacks:
                        continue
                    name = f"{self.prefix}-p{r['pid']}-{r['k']}-{self.chunks}.txt"
                    with open(os.path.join(self.dir, name), "w") as f:
                        f.writelines(f"{s} {n}\n" for s, n in stacks.items())
                    n = sum(stacks.values())
                    self.chunks += 1
                    self.samples += n
                    self.log.rec("istk", sb=self.box.sb, pid=r["pid"], anc=r["anc"], t0=r["t0"], t1=r["t1"], clk="sb", n=n,
                                 file=f"stacks/{name}")  # fmt: skip
                ok = True
            except asyncio.TimeoutError:
                self.why = self.why or ("final pull timed out" if final else None)
            except Exception as e:  # noqa: BLE001
                self.why = self.why or f"pull failed: {type(e).__name__}"
            if final:
                self.done = True
                self.log.rec("sbstk", sb=self.box.sb, t=time.time(), chunks=self.chunks, samples=self.samples, why=self.why)
        return ok

    async def stop(self):
        if self.task is not None:
            self.task.cancel()
        await self.pull(True)


# --------------------------------------------------------------------------------------------------- interface
def _backend(env):
    try:
        v = env.type()
        return str(getattr(v, "value", v))
    except Exception:
        return None


async def start(env, box, info):
    """Start sampling one sandbox. `info`: the kit's install facts (`pidns`, `uid`, `d`), or None when the kit is not
    installed. Writes one `sbstk` record saying whether stacks are on and, when not, why. Never raises."""
    log = T._LOG
    if log is None:
        return
    rate, chunk_s = _settings()
    how, why, pid = None, None, None
    try:
        binary = pyspy_binary()
        backend = _backend(env)
        if binary is None:
            why = "no py-spy binary (set AGPROF_PYSPY)"
        elif backend in INSIDE_BACKENDS:
            if not info:
                why = "in-box kit not installed"
            elif info.get("uid") != 0:
                why = "not root inside"
            else:
                run = Inside(env, box, info["d"], rate, chunk_s, log)
                why = await asyncio.wait_for(run.begin(binary), START_S)
                if why is None:
                    how, pid = "inside", run.pid
                    _RUNS[_key(box)] = run
        else:
            how, pids = _host_mode((info or {}).get("pidns"))
            if how is None:
                why = pids
            else:
                ns = None
                if how == "host-nsenter":
                    ns = shutil.which("nsenter")
                    if ns is None:
                        how, why = None, "nsenter missing"
                if how is not None:
                    run = HostSampler(box.sb, info["pidns"], binary, ns, rate, chunk_s, log)
                    _RUNS[_key(box)] = run
                    run.start()
    except asyncio.TimeoutError:
        how, why = None, "upload or start timed out"
    except Exception as e:  # noqa: BLE001
        how, why = None, f"start failed: {type(e).__name__}"
    _rec("sbstk", sb=box.sb, t=time.time(), on=how is not None, how=how, why=why, rate=rate, chunk_s=chunk_s, pid=pid)


async def stop(env, box):
    """Stop sampling one sandbox (before its last pull and its `stop`). Host sampling stops at once and writes its last
    chunks from its thread; inside sampling does one bounded pull. Never raises."""
    run = _RUNS.pop(_key(box), None)
    if run is None:
        return
    try:
        if isinstance(run, HostSampler):
            run.stop()
        else:
            await asyncio.wait_for(run.stop(), FINAL_S)
    except Exception:  # noqa: BLE001
        pass


def stop_all():
    """At the end of the profile: stop every sampler still running (its sandbox was never stopped while profiled)."""
    for run in list(_RUNS.values()):
        try:
            if isinstance(run, HostSampler):
                run.stop()
            elif run.task is not None:
                run.task.get_loop().call_soon_threadsafe(run.task.cancel)
        except Exception:  # noqa: BLE001
            pass
    _RUNS.clear()
