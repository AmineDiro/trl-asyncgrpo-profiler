"""
Stack samples of the agent's Python processes inside a sandbox: opt-in, one sandbox in N (`AGPROF_SANDBOX_STACKS=N`).

Only processes started while an agent-phase exec runs are sampled (the agent and the Python tools it starts), never
the box's exec server or other long-lived daemons, at most 4 at once per box. Each gets one long-lived py-spy
(`--rate 10 --idle --nonblocking --format chrometrace`) that runs until the process exits, `stop`, or
`AGPROF_SANDBOX_PULL_S` seconds (then a new one starts). chrometrace stamps every stack change, so the samples are
cut into `AGPROF_SANDBOX_STACKS_CHUNK_S` windows afterwards; each window keeps the process's ancestry, which ties it to
the command that ran it. Who runs py-spy depends on where the box is:

- a box on this machine whose processes the host can see (rootless Podman, Apptainer): the OpenEnv server runs it from
  the host, at most `MAX_PYSPY` at once over all boxes, from one thread per sampled box. The box is found by its pid
  namespace (the kit's install exec reports `pidns`); a host pid maps to its box pid through the last field of
  `/proc/<pid>/status` `NSpid`. When the box's root is a FUSE mount the host cannot read (Apptainer), py-spy runs as
  `nsenter -U --preserve-credentials -t <pid> py-spy ...`. Every walk of /proc (finding the box, then its new
  processes) runs in that thread, never on the OpenEnv server's event loop, and one walk serves every box for 0.5 s.
- an HF Sandbox (dedicated: root, ptrace allowed): the static py-spy binary is uploaded with the environment's public
  `upload_file`, a small `sh` sampler runs in the box (public `exec`) and writes one file per py-spy run; they come
  back with an exec of the same script every `AGPROF_SANDBOX_PULL_S` seconds and once at `stop`. The agent phase
  reaches it as a marker file, written by an exec that runs beside the agent's (not awaited). Pooled HF Sandboxes do
  not get here (Harbor runs on dedicated ones), and a box where the agent user is not root is turned off.

    if sandbox_stacks.stacks_wanted(box):
        await sandbox_stacks.start(env, box, info)    # right after the kit's install exec; `info` its facts or None
    sandbox_stacks.agent(env, box, True)               # an agent-phase exec starts; False when it returns
    ...
    await sandbox_stacks.stop(env, box)                # in the stop wrapper, before the kit's final pull

Records (the OpenEnv server's log): `sbstk` (`sb`, `on`, `how`: `host`, `host-nsenter`, `inside`; `why` when off, `rate`,
`chunk_s`, `pid`: the inside sampler's box pid; again at stop with `chunks`, `samples`, `runs`: py-spy processes
started, `capped`: processes not sampled because `MAX_PYSPY` py-spy were running), `istk` per window (`sb`, `pid` and
`anc`: box pids of the process and its ancestors, `t0`, `t1`, `clk`: `host` or `sb` for the box's own clock, `n`
samples, `file` relative to the log's directory, under `stacks/`). Nothing here raises; a failure turns stacks off
for that sandbox with a one-phrase `why`.

What py-spy records: function names and file names (cut here to module paths or base names) with line numbers. No
local variables (that needs `dump --locals`), no arguments, no command lines, no environment.
"""

import asyncio
import concurrent.futures
import contextvars
import functools
import json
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


RATE = 10  # Hz: half the CPU of 20 Hz, and inside run-to-run noise in the bench (docs/SANDBOX.md)
CHUNK_S = 2.0  # samples are cut into windows of this length (one `istk` record each)
SCAN_S = 1.0  # how often the box is searched for Python processes, while an agent-phase exec runs
MIN_AGE_S = 1.0  # a process is sampled once it has lived this long
MAX_PROCS = 4  # processes sampled at once per sandbox, oldest first (the agent, its Python tools)
MAX_PYSPY = 64  # host py-spy processes at once in this OpenEnv server, over every sandbox
ANC = 8  # ancestors kept per process
INSIDE_BACKENDS = ("hf-sandbox",)  # remote boxes where py-spy runs inside
PULL_S = 30.0
EXEC_S = 5.0  # bound on each exec of the inside sampler
START_S = 8.0  # bound on the whole inside start (sampler script, py-spy upload, start exec), on the sandbox's start path
FINAL_S = 3.0  # bound on the inside sampler's last pull, which `stop` waits for
FAILS = 3  # the inside puller gives up after this many failed pulls in a row (the box is gone)
MAX_PULL = 4 << 20  # bytes of py-spy files per pull
_PY = re.compile(r"python[0-9.]*")
_LIB = re.compile(r"^(?:.*/)?(?:site-packages|dist-packages|lib/python3\.\d+)/(.+)$")  # the last one: site-packages under lib/python3.x
_INDEX = re.compile(r"k (\d{1,10}) ([0-9,]{1,120}|-) (\d{1,12}\.\d{1,9}) (\d{1,12}\.\d{1,9}) (\d{1,6}) (-?\d{1,4})")
_SLOTS = threading.BoundedSemaphore(MAX_PYSPY)

_RUNS = {}  # (log id, sb) -> HostSampler or Inside
_IO = concurrent.futures.ThreadPoolExecutor(2, thread_name_prefix="agprof-io")  # the profiler's own threads


async def off_loop(fn, *a):
    """Run `fn(*a)` in the profiler's own two threads instead of on the event loop (parsing what a box sent back,
    writing records and stack files) and return its result. Not the loop's default executor, which the OpenEnv server's
    own work fills, and not `run_in_executor`, which the `threads` layer records as the caller's tool calls. Cancelling
    the caller waits for `fn` to finish before the CancelledError goes on: `fn` changes state the next pull reads."""
    fut = asyncio.wrap_future(_IO.submit(fn, *a))
    try:
        return await asyncio.shield(fut)
    except asyncio.CancelledError:
        await asyncio.wait([fut])
        raise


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
    """`AGPROF_PYSPY`, else `py-spy` on PATH, else next to this Python (the `py-spy` wheel in the same venv). Looked
    up once per (AGPROF_PYSPY, PATH)."""
    return _find_pyspy(os.environ.get("AGPROF_PYSPY"), os.environ.get("PATH"))


@functools.lru_cache(maxsize=8)
def _find_pyspy(asked, path):
    for p in (asked, shutil.which("py-spy", path=path), os.path.join(os.path.dirname(sys.executable), "py-spy")):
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


def _uptime():
    """Seconds since boot as /proc/uptime gives them, truncated to 10 ms (without the file read): a process's start
    ticks are truncated the same way, so one started right after an agent window opens is not taken for older."""
    return int(time.clock_gettime(time.CLOCK_BOOTTIME) * 100) / 100


NS_MAX_AGE_S = 0.5  # one walk of /proc serves every box's sampler for this long
_NS_WALK = [0.0, {}]  # [monotonic time of the last walk, {pid namespace: host pids}]
_NS_LOCK = threading.Lock()


def box_processes(pidns, fresh=False):
    """Host pids of the processes in the pid namespace `pidns` (`pid:[N]`). One walk of /proc (a readlink per process)
    serves every sampler for NS_MAX_AGE_S: with many boxes sampled at once, a walk per box held the GIL from the env
    server's event loop. `fresh`: walk again unless the last walk is under 50 ms old (a box that just came up)."""
    with _NS_LOCK:
        if time.monotonic() - _NS_WALK[0] > (0.05 if fresh else NS_MAX_AGE_S):
            by = {}
            for d in os.listdir("/proc"):
                if d.isdigit():
                    ns = _ns(d)
                    if ns is not None:
                        by.setdefault(ns, []).append(int(d))
            _NS_WALK[:] = [time.monotonic(), by]
        return list(_NS_WALK[1].get(pidns, ()))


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


def short_file(path):
    """A frame's file as py-spy shortens it: the module path under site-packages or the stdlib, else the base name."""
    m = _LIB.match(path)
    return m.group(1) if m else path.rsplit("/", 1)[-1]


def windows(text, t0, t1, chunk_s, rate):
    """{window start: {stack: samples}} of one py-spy chrometrace file whose run began at `t0` and ended by `t1`.
    Each thread's stack holds from one event's stamp to its next; a stretch of it counts `seconds x rate` samples in
    each `chunk_s` window it overlaps (stamps are offsets from py-spy's start, so window starts are on `t0`'s clock)."""
    try:
        events = json.loads(text)
    except ValueError:
        return {}
    acc, cur, last = {}, {}, {}  # (window, stack) -> samples; thread -> its frames now; thread -> stamp of its last event
    for e in events if isinstance(events, list) else ():
        if not isinstance(e, dict) or not isinstance(e.get("ts"), (int, float)) or e.get("ph") not in ("B", "E"):
            continue
        key, ts = (e.get("pid"), e.get("tid")), t0 + e["ts"] / 1e6
        st = cur.setdefault(key, [])
        if st and key in last and ts > last[key]:
            stack = ";".join(st)
            a = last[key]
            while a < ts:
                w = t0 + (a - t0) // chunk_s * chunk_s
                b = min(ts, w + chunk_s)
                acc[(w, stack)] = acc.get((w, stack), 0.0) + (b - a) * rate
                a = b
        last[key] = ts
        if e["ph"] == "B":
            args = e.get("args") if isinstance(e.get("args"), dict) else {}
            st.append(f"{e.get('name')} ({short_file(str(args.get('filename')))}:{args.get('line')})")
        elif st:
            st.pop()
    out = {}
    for (w, stack), n in acc.items():
        if round(n) > 0 and stack.isprintable():
            out.setdefault(w, {})[stack] = round(n)
    return {w: v for w, v in out.items() if w < t1}


class _Writer:
    """What both samplers share: one py-spy run's chrometrace becomes raw files and `istk` records, one per window."""

    def write(self, pid, anc, t0, t1, clk, text):
        os.makedirs(self.dir, exist_ok=True)
        n_all = 0
        for w, stacks in sorted(windows(text, t0, t1, self.chunk_s, self.rate).items()):
            name = f"{self.prefix}-p{pid}-{self.chunks}.txt"
            with open(os.path.join(self.dir, name), "w") as f:
                f.writelines(f"{s} {n}\n" for s, n in stacks.items())
            n = sum(stacks.values())
            self.chunks += 1
            self.samples += n
            n_all += n
            self.log.rec("istk", sb=self.sb, pid=pid, anc=anc, t0=w, t1=min(t1, w + self.chunk_s), clk=clk, n=n, file=f"stacks/{name}")
        return n_all


class HostSampler(_Writer):
    """py-spy from the host on the agent's Python processes in one box, in a thread of its own."""

    def __init__(self, sb, pidns, binary, rate, chunk_s, log):
        self.sb, self.pidns, self.bin, self.rate, self.chunk_s, self.log = sb, pidns, binary, rate, chunk_s, log
        self.nsenter = None
        self.run_s = float(os.environ.get("AGPROF_SANDBOX_PULL_S") or PULL_S)
        self.dir = os.path.join(log.out, "stacks")
        self.prefix = f"{log.lane}-sb{sb}"
        self.stop_ev = threading.Event()
        self.running = {}  # (host pid, start ticks) -> [Popen, t0, box pid, anc, file]
        self.done = set()  # host pids of targets that exited, or that were not started by an agent-phase exec
        self.capped = set()  # targets left out because MAX_PYSPY py-spy were running
        self.windows = []  # [start, end or None] of each agent-phase exec, in clock ticks since boot (the box shares the host's kernel)
        self.chunks = self.samples = self.runs = 0
        self.next_scan = 0.0
        self.why = None
        self.tck = os.sysconf("SC_CLK_TCK")
        self.thread = threading.Thread(target=self._run, daemon=True, name=f"agprof-stacks-sb{sb}")

    def agent(self, on):
        up = _uptime()
        if up is None:
            return
        if on:
            self.windows.append([up * self.tck, None])
        elif self.windows and self.windows[-1][1] is None:
            self.windows[-1][1] = up * self.tck

    def _cmd(self, hpid, out):
        cmd = [self.bin, "record", "--pid", str(hpid), "--rate", str(self.rate), "--duration", str(int(round(self.run_s))),
               "--format", "chrometrace", "--idle", "--nonblocking", "-o", out]  # fmt: skip
        if self.nsenter:
            cmd = [self.nsenter, "-U", "--preserve-credentials", "-t", str(hpid), *cmd]
        return cmd

    def _launch(self, key, bpid, anc):
        if not _SLOTS.acquire(blocking=False):
            self.capped.add(key)
            return
        self.capped.discard(key)
        path = os.path.join(self.dir, f"{self.prefix}-p{bpid}-run{self.runs}.json")
        try:
            with open(path + ".err", "wb") as err:  # a file, not a pipe: py-spy never blocks on a full pipe
                p = subprocess.Popen(self._cmd(key[0], path), stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=err,
                                     start_new_session=True)  # fmt: skip
        except BaseException:
            _SLOTS.release()
            raise
        self.runs += 1
        self.running[key] = [p, time.time(), bpid, anc, path]

    def _harvest(self, key):
        p, t0, bpid, anc, path = self.running.pop(key)
        _SLOTS.release()
        t1 = time.time()
        err = (_read(path + ".err") or "")[:4096]
        text = _read(path) or ""
        for f in (path, path + ".err"):
            try:
                os.remove(f)
            except OSError:
                pass
        n = self.write(bpid, anc, t0, t1, "host", text)
        alive = os.path.exists(f"/proc/{key[0]}") and _start_ticks(key[0]) == key[1]
        if not n and alive and "Permission Denied" in err and not self.chunks:
            self.why = "ptrace denied"
        if not alive or (not n and p.returncode not in (0, None)):
            self.done.add(key[0])

    def _find_box(self):
        """Find the box from the host and write the start `sbstk` record; False when stacks are off for it."""
        how, why = None, None
        try:
            how, pids = _host_mode(self.pidns)
            if how is None:
                why = pids
            elif how == "host-nsenter":
                self.nsenter = shutil.which("nsenter")
                if self.nsenter is None:
                    how, why = None, "nsenter missing"
        except Exception as e:  # noqa: BLE001
            how, why = None, f"start failed: {type(e).__name__}"
        self.log.rec("sbstk", sb=self.sb, t=time.time(), on=how is not None, how=how, why=why, rate=self.rate, chunk_s=self.chunk_s, pid=None)
        return how is not None

    def _run(self):
        if not self._find_box():
            return
        try:
            os.makedirs(self.dir, exist_ok=True)
            while not self.stop_ev.is_set() and self.why is None and not self.log._closed:
                for key in [key for key, r in self.running.items() if r[0].poll() is not None]:
                    self._harvest(key)
                    if key[0] not in self.done and self.why is None and not self.stop_ev.is_set():
                        self._launch(key, *self._target(key))  # the process outlived AGPROF_SANDBOX_PULL_S: a new run
                if self._scanning() and time.monotonic() >= self.next_scan:  # a /proc walk: once a second at most
                    self.next_scan = time.monotonic() + SCAN_S
                    self._scan()
                self.stop_ev.wait(min(SCAN_S, 0.25) if self.running else SCAN_S)
        except Exception as e:  # noqa: BLE001
            self.why = self.why or f"sampler failed: {type(e).__name__}"
        finally:
            self._finish()

    def _scanning(self):
        """While an agent-phase exec runs, and a little after (a process it started is picked once it is 1 s old)."""
        if not self.windows:
            return False
        end = self.windows[-1][1]
        up = _uptime()
        return end is None or (up is not None and up * self.tck - end < (MIN_AGE_S + SCAN_S) * self.tck)

    def _target(self, key):
        st = _status(key[0])
        return (st[1] if st else None), ancestry(key[0], self.pidns)

    def _scan(self):
        if len(self.running) >= MAX_PROCS:
            return
        up = _uptime()
        if up is None:
            return
        found = []
        for hpid in box_processes(self.pidns):
            if hpid in self.done:  # no read for these: a box's pids are not reused within its life
                continue
            ticks = _start_ticks(hpid)
            key = (hpid, ticks)
            if ticks is None or key in self.running or up - ticks / self.tck < MIN_AGE_S:
                continue
            if not any(w0 <= ticks and (w1 is None or ticks <= w1) for w0, w1 in self.windows) or not is_python(hpid):
                self.done.add(hpid)  # the exec server, a daemon, setup's processes, a shell: never sampled
                continue
            found.append(key)
        for key in sorted(found, key=lambda k: k[1])[: MAX_PROCS - len(self.running)]:
            bpid, anc = self._target(key)
            if bpid is not None:
                self._launch(key, bpid, anc)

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
        self.log.rec("sbstk", sb=self.sb, t=time.time(), chunks=self.chunks, samples=self.samples, runs=self.runs,
                     capped=len(self.capped), why=self.why)  # fmt: skip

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
        return None, "the sandbox shares the OpenEnv server's pid namespace"
    pids = box_processes(pidns, fresh=True)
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
#   sh stk.sh run <rate> <run s> <max>       every second while the agent marker is on (and 2 s after it went off): a
#                                            Python process (by /proc/<pid>/exe) alive >= 1 s and started after the
#                                            marker (less SLACK) gets a loop of py-spy runs until it exits or `stop`
#   sh stk.sh agent on|off                   the agent marker: `<on>` or `<on> <off>`, seconds since boot
#   sh stk.sh pull <index offset> [final]   `== off <why>` if off, `== index <off> <n>` + bytes, then each new py-spy
#                                            file as `== c <name> <n>` + bytes (and removes it); `final` stops first
STK_SH = r"""#!/bin/sh
S=${0%/*} SLACK=2  # s: a process born this long before the agent marker landed still counts (the marker exec races the agent's)
case $1 in
run)
  rate=$2 run=$3 max=$4
  printf '%s\n' "$$" > "$S/pid"
  tck=$(getconf CLK_TCK 2>/dev/null || echo 100)
  [ "$(id -u)" = 0 ] || { echo 'not root inside' > "$S/off"; exit 0; }
  while [ ! -e "$S/stop" ] && [ ! -e "${S%/*}/stop" ] && [ ! -e "$S/off" ]; do  # or the kit's final pull
    read -r up _ < /proc/uptime; up=${up%.*}
    on=; off=; read -r on off 2>/dev/null < "$S/agent"
    if [ -z "$on" ] || { [ -n "$off" ] && [ "$up" -gt $((off + 2)) ]; }; then sleep 1; continue; fi
    for d in /proc/[0-9]*; do
      p=${d#/proc/}
      [ -e "$S/on.$p" ] && continue
      case " $no " in *" $p "*) continue ;; esac  # not Python: one readlink per pid, not one a second
      st=; read -r st 2>/dev/null < "$d/stat" || continue
      set -- ${st##*) }
      b=$((${20} / tck))
      [ $((up - b)) -ge 1 ] || continue  # too young to judge: a shell may still exec Python
      e=$(readlink "$d/exe" 2>/dev/null) || continue
      case ${e##*/} in python | python[0-9]*) ;; *) no="$no $p"; continue ;; esac
      [ $b -ge $((on - SLACK)) ] || continue
      [ -z "$off" ] || [ $b -le "$off" ] || continue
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
          "$S/py-spy" record --pid "$p" --rate "$rate" --duration "$run" --format chrometrace --idle --nonblocking -o "$S/c.$p.$k" > "$S/e.$p" 2>&1 &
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
    n=$(wc -c < "$f"); printf '== c c.%s.%s %s\n' "$p" "$k" "$n"; cat "$f"; echo; rm -f "$f"
  done
  printf '== end\n'
  ;;
agent)
  read -r up _ < /proc/uptime; up=${up%.*}
  if [ "$2" = on ]; then printf '%s\n' "$up" > "$S/agent.t"
  else on=; read -r on _ 2>/dev/null < "$S/agent"; printf '%s %s\n' "${on:-$up}" "$up" > "$S/agent.t"; fi
  mv -f "$S/agent.t" "$S/agent"
  ;;
esac
"""


def _box_exec(env, command, timeout, **kw):
    """The environment class's own public `exec` (not the instance wrapper: these are not the trial's calls)."""
    return asyncio.wait_for(type(env).exec(env, command, timeout_sec=int(timeout), **kw), timeout)


def parse_pull(text, max_bytes=MAX_PULL):
    """What one pull of the in-box sampler printed: (index lines, {file name: its text}, why off or None, ok)."""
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
                cur = chunks.setdefault(head[1], [])
            elif head[0] == "end":
                ok = True
            continue
        if cur == "index":
            m = _INDEX.fullmatch(line)
            if m:
                index.append({"pid": int(m.group(1)), "anc": [int(x) for x in m.group(2).split(",") if x.isdigit()][:ANC],
                              "t0": float(m.group(3)), "t1": float(m.group(4)), "k": int(m.group(5)), "rc": int(m.group(6))})  # fmt: skip
        elif isinstance(cur, list):
            cur.append(line)
    return index, {k: "\n".join(v) for k, v in chunks.items()}, why, ok


class Inside(_Writer):
    """py-spy inside a remote box: uploaded, started and pulled through the environment's public methods."""

    def __init__(self, env, box, d, rate, chunk_s, log):
        self.env, self.box, self.S, self.rate, self.chunk_s, self.log = env, box, d.rstrip("/") + "/stk", rate, chunk_s, log
        self.sb = box.sb
        self.dir = os.path.join(log.out, "stacks")
        self.prefix = f"{log.lane}-sb{box.sb}"
        self.off = 0
        self.chunks = self.samples = self.runs = 0
        self.marks = set()  # the agent marker execs in flight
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
               f"setsid sh {S}/stk.sh run {self.rate} {int(round(float(os.environ.get('AGPROF_SANDBOX_PULL_S') or PULL_S)))} {MAX_PROCS} </dev/null >/dev/null 2>&1 & echo ok $!")  # fmt: skip
        out = await _box_exec(self.env, cmd, EXEC_S, user="root")
        if "nobin" in (out.stdout or ""):
            return "py-spy does not run in the sandbox"
        if "ok" not in (out.stdout or ""):
            return "could not start the sampler"
        m = re.search(r"^ok (\d{1,10})$", out.stdout or "", re.M)
        self.pid = int(m.group(1)) if m else None
        self.task = contextvars.Context().run(asyncio.ensure_future, self._puller())  # belongs to no trial
        return None

    def agent(self, on):
        """The agent marker, by an exec of its own that the agent's exec does not wait for."""

        async def mark():
            try:
                await _box_exec(self.env, f"sh {shlex.quote(self.S)}/stk.sh agent {'on' if on else 'off'}", EXEC_S, user="root")
            except Exception:  # noqa: BLE001
                pass

        t = contextvars.Context().run(asyncio.ensure_future, mark())  # belongs to no trial
        self.marks.add(t)
        t.add_done_callback(self.marks.discard)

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
                await off_loop(self._take, out.stdout or "")
                ok = True
            except asyncio.TimeoutError:
                self.why = self.why or ("final pull timed out" if final else None)
            except Exception as e:  # noqa: BLE001
                self.why = self.why or f"pull failed: {type(e).__name__}"
            if final:
                self.done = True
                self.log.rec("sbstk", sb=self.box.sb, t=time.time(), chunks=self.chunks, samples=self.samples, runs=self.runs,
                             why=self.why)  # fmt: skip
        return ok

    def _take(self, text):
        """One pull's output: its chunks become stack files and `istk` records (in the profiler's thread)."""
        index, chunks, why, _ = parse_pull(text)
        m = re.search(r"^== index (\d+) (\d+)$", text, re.M)
        if m:
            self.off = int(m.group(1)) + int(m.group(2))
        self.why = self.why or why
        for r in index:
            self.runs += 1
            self.write(r["pid"], r["anc"], r["t0"], r["t1"], "sb", chunks.get(f"c.{r['pid']}.{r['k']}") or "")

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
    installed. Writes one `sbstk` record saying whether stacks are on and, when not, why (for a box seen from the host,
    its sampler thread writes it once it has looked for the box in /proc). Never raises, and does no file or /proc
    work on the event loop."""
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
            run = HostSampler(box.sb, (info or {}).get("pidns"), binary, rate, chunk_s, log)
            _RUNS[_key(box)] = run
            run.start()
            return
    except asyncio.TimeoutError:
        how, why = None, "upload or start timed out"
    except Exception as e:  # noqa: BLE001
        how, why = None, f"start failed: {type(e).__name__}"
    _rec("sbstk", sb=box.sb, t=time.time(), on=how is not None, how=how, why=why, rate=rate, chunk_s=chunk_s, pid=pid)


def agent(env, box, on):
    """An agent-phase exec of this sandbox starts (`on`) or returned: the processes it starts are the ones sampled.
    Returns at once (inside: the marker goes in with an exec the agent's does not wait for). Never raises."""
    run = _RUNS.get(_key(box))
    if run is None:
        return
    try:
        run.agent(on)
    except Exception:  # noqa: BLE001
        pass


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
