"""
The teams sampler: a process of its own, started by capture/teams.py in the rollout worker, so its /proc walks and
stack parsing never take the worker's GIL. Usage: `python -m trl_asyncgrpo_profile.capture.teams_sampler OUT PID`.

Writes `OUT/ext/teams-<host>-<pid>.jsonl` until the rollout worker (PID) exits or the capture stops:

- `tcpu`, once a second: `t`, `dt`, `thr` ({native thread id: CPU seconds} of the worker's threads that ran), `own`
  (the worker's CPU), `kids` (CPU of children it reaped: every `podman` CLI call, with the conmon and crun it waited
  for), `rt` ({conmon, crun, podman, ...: CPU seconds} of the container runtime's processes alive at a tick), `box`
  ({box key: CPU seconds}: a box's processes, by pid namespace, or its cgroup when it has one), `n_proc`.
- `tbox`: a box first seen: `key`, `team` (board dir name), `agent`, `ns`, `how` (`cgroup` or `procs`).
- `tspy`: one py-spy run on the worker (`--threads --idle --nonblocking`, chrometrace, RATE Hz, CHUNK_S long): `t0`,
  `t1`, `rate`, `rc`, `why` when it gave nothing.
- `tsd`: a stack first seen: `i`, `s` (frames root first, `;`-joined, without the thread frame).
- `tstk`: one second of one thread class: `t` (window start), `th` (the thread's name with its pool number cut:
  `sandbox`, `tokenize`, `MainThread`), `i` (stack), `n` (samples, summed over the class's threads).

- `tbspy`: py-spy on a Python process inside a box (an agent's `python3` script, a `legion-tool` call that lives long
  enough), attached from the host when a tick first sees it: `t`, `pid`, `key` (box), `cmd`, `file` (raw collapsed
  stacks in `ext/boxspy/`); `tbspy_end`: `pid`, `t`, `rc`. The host user owns the rootless Podman user namespace, so
  Yama's ptrace_scope=1 lets it attach without PR_SET_PTRACER. A process that lives less than a tick is not seen.

Processes that start and end between two ticks are counted only through their parent: the `podman` CLI's in `kids`,
a box's short commands nowhere unless the box has a cgroup (they are reaped by conmon, outside the box).
"""

import json
import os
import re
import signal
import socket
import subprocess
import sys
import tempfile
import time


TICK_S = 1.0
BOX_SPY_RATE, BOX_SPY_MAX = 50, 24  # per process; at most this many box processes sampled at once
RATE = int(os.environ.get("AGPROF_TEAMS_PYSPY_RATE", "25"))
CHUNK_S = int(os.environ.get("AGPROF_TEAMS_PYSPY_CHUNK_S", "30"))
RUNTIME = ("conmon", "crun", "runc", "podman", "fuse-overlayfs", "slirp4netns", "catatonit", "pasta")
CLK = os.sysconf("SC_CLK_TCK")
_THREAD = re.compile(r"^thread \((\d+)\)(?::\s*(.*))?$")
_POOLNUM = re.compile(r"(-\d+)?(_\d+)?$")


def _read(path):
    try:
        with open(path, "rb") as f:
            return f.read().decode(errors="replace")
    except OSError:
        return None


def _stat(path):
    """(comm, ppid, own ticks, reaped children's ticks) from a /proc stat file."""
    s = _read(path)
    if not s:
        return None
    head, _, rest = s.rpartition(")")
    f = rest.split()
    return head.split("(", 1)[-1], int(f[1]), int(f[11]) + int(f[12]), int(f[13]) + int(f[14])


def thread_class(name):
    """A thread's class: its name with the pool's numbering cut (`sandbox_12` -> `sandbox`, `ThreadPoolExecutor-3_7`
    -> `ThreadPoolExecutor`, `agprof-spanlog-rollout` stays)."""
    if not name:
        return "?"
    return _POOLNUM.sub("", name) or name


class Sampler:
    def __init__(self, out, pid):
        self.out, self.pid, self.uid = out, pid, os.getuid()
        os.makedirs(os.path.join(out, "ext"), exist_ok=True)
        self.f = open(os.path.join(out, "ext", f"teams-{socket.gethostname()}-{pid}.jsonl"), "a", buffering=1)
        self.host_ns = os.readlink("/proc/self/ns/pid")
        self.last = {}  # pid -> (own + reaped ticks, start)
        self.thr = {}  # native tid -> ticks
        self.boxes = {}  # pidns -> key or None (not identified yet)
        self.cg = {}  # key -> cgroup cpu.stat path
        self.cg_last = {}
        self.stacks = {}
        self.spy, self.spy_t0, self.spy_out = None, None, None
        self.spy_bin = os.environ.get("AGPROF_PYSPY") or next(
            (p for p in (os.path.join(os.path.dirname(sys.executable), "py-spy"),) if os.path.exists(p)), "py-spy")
        self.tmp = tempfile.mkdtemp(prefix="agprof-teams-")
        self.self_ticks = None
        self.box_spy = {}  # pid -> Popen, for Python processes inside boxes
        self.box_seen = set()

    def rec(self, k, **f):
        f["k"] = k
        self.f.write(json.dumps(f) + "\n")

    # ----------------------------------------------------------------------------------------------- CPU
    def _box_of(self, ns, pid):
        """The key of the box whose pid namespace is `ns`, from the environment of its PID 1."""
        if self.boxes.get(ns):
            return self.boxes[ns]
        st = _read(f"/proc/{pid}/status") or ""
        nspid = next((line.split()[1:] for line in st.splitlines() if line.startswith("NSpid:")), [])
        if not nspid or nspid[-1] != "1":
            return None
        env = dict(kv.split("=", 1) for kv in (_read(f"/proc/{pid}/environ") or "").split("\0") if "=" in kv)
        team, agent = env.get("AGPROF_TEAM"), env.get("AGPROF_TEAM_AGENT")
        key = f"{team}/{agent}" if team and agent else f"ns{ns[5:-1]}"
        how = "procs"
        cg = (_read(f"/proc/{pid}/cgroup") or "").strip().splitlines()
        path = cg[0].split(":", 2)[-1] if len(cg) == 1 else None  # cgroup v2: one line
        own = (_read(f"/proc/{self.pid}/cgroup") or "").strip()
        if path and path != "/" and path != own.split(":", 2)[-1] and os.path.exists(f"/sys/fs/cgroup{path}/cpu.stat"):
            self.cg[key], how = f"/sys/fs/cgroup{path}/cpu.stat", "cgroup"  # its own cgroup, not the job's
        self.boxes[ns] = key
        self.rec("tbox", t=time.time(), key=key, team=team, agent=agent, ns=ns, how=how)
        return key

    def cpu(self, dt):
        t = time.time()
        rt, box, seen, n, by_ns, py_new = {}, {}, {}, 0, {}, []
        for name in os.listdir("/proc"):
            if not name.isdigit():
                continue
            pid = int(name)
            try:
                if os.stat(f"/proc/{pid}").st_uid != self.uid:
                    continue
                ns = os.readlink(f"/proc/{pid}/ns/pid")
            except OSError:
                continue
            s = _stat(f"/proc/{pid}/stat")
            if s is None:
                continue
            n += 1
            comm, ppid, ticks, kids = s
            tot = ticks + kids
            prev = self.last.get(pid)
            d = tot - prev if prev is not None else (tot if self.self_ticks is not None else 0)
            seen[pid] = tot
            if ns != self.host_ns:
                nsd = by_ns.setdefault(ns, [0, []])
                nsd[1].append(pid)
                if (comm.startswith("python") or comm == "legion-tool") and pid not in self.box_seen:
                    py_new.append((ns, pid))
                if d > 0:
                    nsd[0] += d
            elif pid != self.pid and d > 0 and (comm in RUNTIME or comm.startswith("conmon")):
                rt[comm] = rt.get(comm, 0) + d / CLK
        for ns, (d, pids) in by_ns.items():
            key = self.boxes.get(ns)
            for pid in pids if key is None else ():
                key = self._box_of(ns, pid)
                if key is not None:
                    break
            key = key or f"ns{ns[5:-1]}"
            if d > 0 and key not in self.cg:
                box[key] = box.get(key, 0) + d / CLK
        self.last = seen
        for ns, pid in py_new:
            self._spy_box(self.boxes.get(ns) or f"ns{ns[5:-1]}", pid)
        self._reap_box_spies()
        for key, path in self.cg.items():
            st = _read(path) or ""
            us = next((int(line.split()[1]) for line in st.splitlines() if line.startswith("usage_usec")), None)
            if us is not None:
                prev = self.cg_last.get(key)
                self.cg_last[key] = us
                if prev is not None and us > prev:
                    box[key] = (us - prev) / 1e6
        thr = {}
        for tid in os.listdir(f"/proc/{self.pid}/task") if os.path.exists(f"/proc/{self.pid}/task") else ():
            s = _stat(f"/proc/{self.pid}/task/{tid}/stat")
            if s is None:
                continue
            prev = self.thr.get(tid)
            self.thr[tid] = s[2]
            if prev is not None and s[2] > prev:
                thr[tid] = round((s[2] - prev) / CLK, 3)
        s = _stat(f"/proc/{self.pid}/stat")
        own = kids = None
        if s is not None:
            if self.self_ticks is not None:
                own, kids = (s[2] - self.self_ticks[0]) / CLK, (s[3] - self.self_ticks[1]) / CLK
            self.self_ticks = (s[2], s[3])
        if own is not None:
            self.rec("tcpu", t=t, dt=round(dt, 3), thr=thr, own=round(own, 3), kids=round(kids, 3),
                     rt={k: round(v, 3) for k, v in rt.items()}, box={k: round(v, 3) for k, v in box.items()}, n_proc=n)  # fmt: skip

    # ----------------------------------------------------------------------------------------------- py-spy
    def _spy_box(self, key, pid):
        self.box_seen.add(pid)
        if len(self.box_spy) >= BOX_SPY_MAX:
            self.rec("tbspy_skip", t=time.time(), pid=pid, key=key)
            return
        cmd = (_read(f"/proc/{pid}/cmdline") or "").replace("\0", " ").strip()[:500]
        d = os.path.join(self.out, "ext", "boxspy")
        os.makedirs(d, exist_ok=True)
        f = os.path.join(d, f"{key.replace('/', '__')}-{pid}.txt")
        try:
            p = subprocess.Popen([self.spy_bin, "record", "--pid", str(pid), "--rate", str(BOX_SPY_RATE), "--format", "raw", "--nonblocking",
                                  "--duration", "900", "-o", f], stdout=subprocess.DEVNULL, stderr=open(f + ".log", "w"))  # fmt: skip
        except OSError as e:
            self.rec("tbspy_end", t=time.time(), pid=pid, rc=None, why=repr(e)[:200])
            return
        self.box_spy[pid] = p
        self.rec("tbspy", t=time.time(), pid=pid, key=key, cmd=cmd, file=os.path.relpath(f, self.out))

    def _reap_box_spies(self, wait=False):
        for pid, p in list(self.box_spy.items()):
            if wait and p.poll() is None:
                p.send_signal(signal.SIGINT)
                try:
                    p.wait(10)
                except subprocess.TimeoutExpired:
                    p.kill()
            if p.poll() is not None:
                del self.box_spy[pid]
                self.rec("tbspy_end", t=time.time(), pid=pid, rc=p.returncode)

    def spy_start(self):
        self.spy_out = os.path.join(self.tmp, f"c{int(time.time())}.json")
        cmd = [self.spy_bin, "record", "--pid", str(self.pid), "--rate", str(RATE), "--duration", str(CHUNK_S + 30),
               "--format", "chrometrace", "--idle", "--threads", "--nonblocking", "-o", self.spy_out]  # fmt: skip
        self.spy_err = open(self.spy_out + ".log", "wb")
        try:
            self.spy = subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=self.spy_err, start_new_session=True)
            self.spy_t0 = time.time()
        except OSError as e:
            self.rec("tspy", t0=time.time(), t1=time.time(), rate=RATE, rc=None, why=f"py-spy did not start: {e.strerror}")
            self.spy = None

    def spy_stop(self):
        p, t0 = self.spy, self.spy_t0
        if p is None:
            return
        if p.poll() is None:
            p.send_signal(signal.SIGINT)
        try:
            p.wait(20)
        except subprocess.TimeoutExpired:
            p.kill()
            p.wait()
        t1 = time.time()
        self.spy = None
        why, n = None, 0
        text = _read(self.spy_out)
        if text:
            n = self.windows(text, t0, t1)
        else:
            tail = (_read(self.spy_out + ".log") or "").strip().splitlines()[-1:]
            why = ("py-spy: " + tail[0][:160]) if tail else f"py-spy wrote nothing (rc={p.returncode})"
        self.rec("tspy", t0=t0, t1=t1, rate=RATE, rc=p.returncode, n=n, why=why)
        for path in (self.spy_out, self.spy_out + ".log"):
            try:
                os.remove(path)
            except OSError:
                pass

    def windows(self, text, t0, t1):
        """One chrometrace run cut into 1 s windows per thread class: `tsd` and `tstk` records; the samples written."""
        try:
            events = json.loads(text)
        except ValueError:
            return 0
        acc, cur, last, cls = {}, {}, {}, {}
        for e in events if isinstance(events, list) else ():
            if not isinstance(e, dict) or e.get("ph") not in ("B", "E") or not isinstance(e.get("ts"), (int, float)):
                continue
            key, ts = e.get("tid"), t0 + e["ts"] / 1e6
            st = cur.setdefault(key, [])
            if st and key in last and ts > last[key]:
                stack, a = ";".join(st), last[key]
                c = cls.get(key, "?")
                while a < ts:
                    w = int(a)
                    b = min(ts, w + 1)
                    acc[(w, c, stack)] = acc.get((w, c, stack), 0.0) + (b - a) * RATE
                    a = b
            last[key] = ts
            if e["ph"] == "B":
                name = str(e.get("name"))
                m = _THREAD.match(name) if not st else None
                if m:
                    cls[key] = thread_class(m.group(2) or f"tid {m.group(1)}")
                    st.append("")  # the thread frame: kept for the nesting, left out of the stack
                    continue
                args = e.get("args") if isinstance(e.get("args"), dict) else {}
                fn = str(args.get("filename") or "")
                st.append(f"{name} ({_short(fn)}:{args.get('line')})")
            elif st:
                st.pop()
        n_all = 0
        for (w, c, stack), n in sorted(acc.items()):
            n = round(n)
            stack = stack.lstrip(";")
            if n <= 0 or w >= t1:
                continue
            i = self.stacks.get(stack)
            if i is None:
                i = self.stacks[stack] = len(self.stacks)
                self.rec("tsd", i=i, s=stack)
            self.rec("tstk", t=w, th=c, i=i, n=n)
            n_all += n
        return n_all

    def run(self):
        stop_files = [os.path.join(self.out, f) for f in ("stop", "end.json")]
        t_prev = time.time()
        self.spy_start()
        while True:
            time.sleep(max(0.0, TICK_S - (time.time() - t_prev)))
            now = time.time()
            alive = os.path.exists(f"/proc/{self.pid}")
            done = not alive or any(os.path.exists(p) and os.path.getmtime(p) > self.t_start for p in stop_files)
            if alive:
                try:
                    self.cpu(now - t_prev)
                except Exception as e:  # noqa: BLE001
                    self.rec("tcpu_err", t=now, err=repr(e)[:200])
            t_prev = now
            if self.spy is not None and (done or now - self.spy_t0 >= CHUNK_S or self.spy.poll() is not None):
                self.spy_stop()
                if not done:
                    self.spy_start()
            if done:
                break
        self._reap_box_spies(wait=True)
        self.f.close()


_LIB = re.compile(r".*/(?:site-packages|dist-packages|lib/python\d\.\d+)/(.*)$")


def _short(path):
    m = _LIB.match(path)
    return m.group(1) if m else path.rsplit("/", 1)[-1]


def main():
    out, pid = sys.argv[1], int(sys.argv[2])
    s = Sampler(out, pid)
    s.t_start = time.time()
    signal.signal(signal.SIGTERM, lambda *a: sys.exit(0))
    try:
        s.run()
    finally:  # a SIGTERM still lets the box samplers write their stacks (py-spy writes on SIGINT)
        s._reap_box_spies(wait=True)


if __name__ == "__main__":
    main()
