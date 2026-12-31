"""
Event-loop stalls, recorded while they happen: for each stall of a loop that runs `auto.heartbeat`, the task that was
running, the loop thread's Python stack, and how the thread spent the stall: on a CPU, runnable but waiting for a core
(run delay), or off CPU (sleeping, in a blocking syscall, waiting for the GIL or a lock).

One watchdog thread per loop. Before each sleep the heartbeat tells it when the sleep should end (`due`). The watchdog
sleeps until then and reads the loop thread's /proc schedstat (time on CPU, time waiting for a core) and the process's
CPU time. If the heartbeat has not woken LAG_THRESHOLD_S after `due`, the loop is stalled: the watchdog samples the loop
thread's stack (`sys._current_frames`) and the loop's current task every SAMPLE_S until the heartbeat wakes. On that
late wake-up the heartbeat reads both again, so the split covers [due, wake]. One `stall` record per stall.

With no stall, the cost is two short sleeps and one /proc read per heartbeat period in the watchdog thread, and one /proc
read in the loop thread when the heartbeat goes to sleep. Nothing in
the loop is patched, so asyncio and uvloop loops work the same: the current task comes from asyncio's table of running
tasks, which uvloop fills too (its tasks are asyncio.Task).

What the samples cannot see: the watchdog needs the GIL. While C code holds the GIL (in the loop thread or in another
thread) it gets its first sample only when the GIL is let go, and a stall shorter than that has no sample (`n` 0). When
the watchdog could not read the counters at `due` (more than SAMPLE_S late), the split starts where the heartbeat went to
sleep instead, so `win` then also covers the heartbeat's period. `oth` is the CPU time the process's other threads used
during the split's window (a GIL held elsewhere shows there), `busy` the busiest of them from the first sample to the
end.

So every stall also gets one snapshot of every thread from outside the process: the first watchdog of the process starts
a companion process (this file run with `python -I -S`: the standard library only, so it starts in tens of ms) that polls a shared 24-byte mmap where the
heartbeat writes its beat and `due` before each sleep (a memory store: no syscall, nothing that lets go of the GIL). When
the heartbeat is LAG_THRESHOLD_S late, the companion runs `py-spy dump --nonblocking` on the process, at most one per
beat and one every SPY_GAP_S, and appends it to `<lane>.<pid>.<n>.pyspy` next to the log. py-spy reads the process's memory
without stopping it: a stack may come out garbled, the process cannot crash. It marks the thread that holds the GIL
(`active+gil`). The record names the beat (`spy`) and the loop thread (`lt`: [native id, ident], py-spy prints one or
the other); the builder matches them. `gc` is the
garbage collector's collections per generation from the last `due` the watchdog reached on time to the record.
"""

import asyncio
import collections
import gc
import itertools
import mmap
import os
import re
import struct
import subprocess
import sys
import threading
import time

SAMPLE_S = 0.02
MAX_STACKS = 24  # distinct stacks kept per stall (the most sampled)
MAX_DEPTH = 80  # frames kept per stack, from the innermost
_STDLIB = os.path.dirname(os.path.abspath(os.__file__))
_HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # this package
_CURRENT = asyncio.tasks._current_tasks  # {loop: running task}; the C module's dict on 3.10 and 3.12
_CORO = 0x80 | 0x100 | 0x200  # CO_COROUTINE, CO_ITERABLE_COROUTINE, CO_ASYNC_GENERATOR
_LABELS = {}  # code object -> (name, short path, outside the stdlib and this package)
SPY_POLL_S = 0.01  # how often the companion reads the heartbeat
SPY_GAP_S = float(os.environ.get("AGPROF_STALL_SPY_GAP_S", "0.1"))  # at most one py-spy dump per SPY_GAP_S in a process
_SPY = None  # the Watch whose companion dumps this process
_WATCHES = itertools.count()  # beats restart with each heartbeat: each companion gets its own file


def _gc_counts():
    return [g["collections"] for g in gc.get_stats()]


def _code_info(code):
    v = _LABELS.get(code)
    if v is None:
        fn = code.co_filename
        if "site-packages/" in fn or "dist-packages/" in fn:
            short, app = re.split(r"(?:site|dist)-packages/", fn)[-1], not fn.startswith(_HERE)
        elif fn.startswith(_STDLIB + os.sep):
            short, app = fn[len(_STDLIB) + 1:], False
        else:
            short, app = os.path.basename(fn), not fn.startswith(_HERE)
        v = _LABELS[code] = (getattr(code, "co_qualname", code.co_name), short, app)
        if len(_LABELS) > 50000:
            _LABELS.clear()
    return v


def _sample(frame, base):
    """(stack, b, f, coros): `stack` the frame labels root to leaf; `b` how many outer frames are the loop's own (the
    code the heartbeat itself was called through), so the callback is stack[b:]; `f` the index of the innermost callback
    frame outside the standard library and this package (-1: none); `coros` the coroutine frames' names."""
    frames = []
    while frame is not None and len(frames) < MAX_DEPTH:
        frames.append(frame)
        frame = frame.f_back
    frames.reverse()
    stack, b, f, coros = [], 0, -1, []
    for i, fr in enumerate(frames):
        code = fr.f_code
        name, short, app = _code_info(code)
        stack.append(f"{name} ({short}:{fr.f_lineno})")
        if code in base:
            b, f, coros = i + 1, -1, []
        else:
            if app:
                f = i
            if code.co_flags & _CORO:
                coros.append(name)
    return ";".join(stack), b, f, coros


def _task_label(task, coros):
    if task is None:
        return "no task"
    name = task.get_name()
    chain = " > ".join(coros)
    return f"{name}: {chain}" if chain else name


def _threads_cpu(skip):
    out = {}
    try:
        for tid in os.listdir("/proc/self/task"):
            if tid in skip:
                continue
            try:
                with open(f"/proc/self/task/{tid}/schedstat", "rb") as fh:
                    out[tid] = int(fh.read().split()[0])
            except (OSError, ValueError, IndexError):
                pass
    except OSError:
        pass
    return out


def _thread_name(tid):
    for t in threading.enumerate():
        if str(t.native_id) == tid:
            return t.name
    try:
        with open(f"/proc/self/task/{tid}/comm") as fh:
            return fh.read().strip()
    except OSError:
        return tid


class Watch:
    """The watchdog of one event loop. Made, armed and told of late wake-ups by `auto.heartbeat`, in the loop thread."""

    def __init__(self, loop, period, threshold, write, out=None):
        """`out`: (directory, lane) of the log, for the py-spy companion's file (None: no companion)."""
        global _SPY
        self.loop, self.period, self.thr, self.write = loop, period, threshold, write
        self.ident, self.tid = threading.get_ident(), threading.get_native_id()
        self.kind = type(loop).__module__.split(".")[0]  # asyncio, uvloop
        # the code objects the heartbeat runs under (the loop's own frames): a sampled frame past the last of them is
        # the callback that is running
        self.base = set()
        f = sys._getframe(1)
        while f is not None:
            self.base.add(f.f_code)
            f = f.f_back
        try:
            self.fd = os.open(f"/proc/self/task/{self.tid}/schedstat", os.O_RDONLY)
        except OSError:
            self.fd = None
        self.lock = threading.Lock()
        self.beat, self.due, self.armed, self.on = 0, None, None, True
        self.ends = {}  # beat -> its late wake-up, until the watchdog writes its record
        self.gc_due, self.mm, self.spy = None, None, None
        from .sandbox_stacks import pyspy_binary

        spy = pyspy_binary()
        if out is None:
            self.status = "off: no log"
        elif spy is None:
            self.status = "off: no py-spy (AGPROF_PYSPY, PATH or next to this Python)"
        elif _SPY is not None:
            self.status = "off: another loop's watchdog has the process's py-spy companion"
        else:
            from .ptrace import allow_ptrace

            allow_ptrace()  # the companion is our child: Yama's ptrace_scope=1 lets only ancestors attach
            n = next(_WATCHES)
            shm = os.path.join(out[0], f".{out[1]}.{os.getpid()}.{n}.beat")
            self.shm = shm
            with open(shm, "wb") as fh:
                fh.write(bytes(24))
            with open(shm, "r+b") as fh:
                self.mm = mmap.mmap(fh.fileno(), 24)
            self.spy_name = f"{out[1]}.{os.getpid()}.{n}.pyspy"
            self.spy = subprocess.Popen([sys.executable, "-I", "-S", os.path.abspath(__file__), spy, str(os.getpid()), shm,
                                         os.path.join(out[0], self.spy_name), str(threshold)],
                                        stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)  # fmt: skip
            _SPY = self
            self.status = "ok"
        self.thread = threading.Thread(target=self._run, daemon=True, name="agprof-loopwatch")
        self.thread.start()

    def sched(self):
        """(ns on CPU, ns runnable waiting for a core) of the loop thread, or None without schedstat."""
        if self.fd is None:
            return None
        try:
            with self.lock:  # the heartbeat and the watchdog read the same file
                a = os.pread(self.fd, 128, 0).split()
            return int(a[0]), int(a[1])
        except (OSError, ValueError, IndexError):
            return None

    def snap(self):
        return time.perf_counter(), self.sched(), time.process_time()

    def arm(self, due):
        self.armed = self.snap()
        self.due = due
        self.beat += 1
        if self.mm is not None:  # `due` first, then the beat the companion keys on (it reads the beat twice)
            struct.pack_into("q", self.mm, 16, int(due * 1e9))
            struct.pack_into("q", self.mm, 8, self.beat)

    def woke(self, t0, t1):
        """The heartbeat woke late, after a stall from t0 to t1 (wall clock)."""
        self.ends[self.beat] = (self.beat, self.snap(), t0, t1, self.armed)

    def stop(self):
        global _SPY
        self.on = False
        if self.mm is not None:
            struct.pack_into("q", self.mm, 0, 1)  # the companion exits
            self.mm.close()
            self.mm, _SPY = None, None
        if self.fd is not None:
            fd, self.fd = self.fd, None
            try:
                os.close(fd)
            except OSError:
                pass

    def _run(self):
        try:
            self._loop()
            for b in list(self.ends):  # late wake-ups the heartbeat had before it stopped
                self._missed(b)
        finally:
            if self.spy is not None:
                try:
                    self.spy.wait(timeout=15)  # a dump in progress finishes (py-spy's own timeout is 10 s)
                except subprocess.TimeoutExpired:
                    self.spy.kill()
                try:
                    os.unlink(self.shm)
                except OSError:
                    pass

    def _loop(self):
        while self.on:
            beat, due = self.beat, self.due
            # stalls of beats the watchdog never got to (short of the GIL while several went by): no sample
            for b in [b for b in list(self.ends) if b < beat]:
                self._missed(b)
            if due is None:
                time.sleep(self.period)
                continue
            wait = due - time.perf_counter()
            if wait > 0:
                time.sleep(wait)
            if self.beat != beat:
                self._missed(beat)
                continue
            start = self.snap()
            if start[0] - due > SAMPLE_S:  # the watchdog could not run at `due`: from where the heartbeat slept
                start = None
            else:
                self.gc_due = _gc_counts()
            wait = due + self.thr - time.perf_counter()
            if wait > 0:
                time.sleep(wait)
            if self.beat != beat or not self.on:
                self._missed(beat, start)
                continue
            try:
                self._stall(beat, start)
            except Exception:
                pass

    def _missed(self, beat, start=None):
        """A stall the watchdog never saw while it lasted (it could not get the GIL): its record, with no sample, split
        from `start`, else from where the heartbeat went to sleep."""
        end = self.ends.pop(beat, None)
        if end is not None:
            try:
                self._write(end, start, collections.Counter(), collections.Counter(), 0, None)
            except Exception:
                pass

    def _stall(self, beat, start):
        skip = {str(self.tid), str(threading.get_native_id())}
        others0 = _threads_cpu(skip)
        stacks, tasks, n = collections.Counter(), collections.Counter(), 0
        while self.beat == beat and self.on:
            frame = sys._current_frames().get(self.ident)
            task = _CURRENT.get(self.loop)
            if self.beat != beat:
                break
            stack, b, f, coros = _sample(frame, self.base)
            del frame
            stacks[(stack, b, f)] += 1
            tasks[_task_label(task, coros)] += 1
            n += 1
            time.sleep(SAMPLE_S)
        others1 = _threads_cpu(skip)
        end = self.ends.pop(beat, None)
        if end is None:  # the heartbeat stopped during the stall
            return
        busy = max(((others1[k] - v, k) for k, v in others0.items() if k in others1), default=None)
        self._write(end, start, stacks, tasks, n, busy)

    def _write(self, end, start, stacks, tasks, n, busy):
        # start None: from the snapshot the heartbeat took when it went to sleep (the late wake-up keeps the one of
        # its own beat; the watchdog's `self.armed` may already be the next beat's)
        _, (p1, s1, c1), t0, t1, armed = end
        p0, s0, c0 = start or armed
        rec = {"t0": t0, "t1": t1, "loop": self.kind, "n": n,
               "stacks": [[s, b, f, c] for (s, b, f), c in stacks.most_common(MAX_STACKS)],
               "tasks": [[name, c] for name, c in tasks.most_common(8)]}  # fmt: skip
        if s0 is not None and s1 is not None:
            cpu = (s1[0] - s0[0]) / 1e9
            rec.update(win=round(p1 - p0, 4), cpu=round(cpu, 4), rq=round((s1[1] - s0[1]) / 1e9, 4), oth=round(max(0.0, c1 - c0 - cpu), 4))
        if busy is not None and busy[0] > 0:
            rec["busy"] = [_thread_name(busy[1]), round(busy[0] / 1e9, 4)]
        if self.gc_due is not None:
            rec["gc"] = [b - a for a, b in zip(self.gc_due, _gc_counts())]
        if self.spy is not None:
            rec.update(spy=[self.spy_name, end[0]], lt=[self.tid, self.ident])
        self.write(rec)


def _companion(spy, pid, shm, out, thr):
    """Dump process `pid` with py-spy once its heartbeat is `thr` seconds late, at most once per beat and per SPY_GAP_S,
    until the heartbeat stops or the process is gone. Each dump: a `== beat B t0 T0 t1 T1 rc RC` line (wall clock around
    py-spy), then py-spy's output."""
    thr_ns, done, last = int(thr * 1e9), 0, 0.0
    with open(shm, "r+b") as fh:
        mm = mmap.mmap(fh.fileno(), 24)
    with open(out, "ab") as fh:
        while os.getppid() == pid:
            stop, beat, due = struct.unpack_from("qqq", mm)
            if stop:
                break
            if beat and beat != done and time.monotonic_ns() > due + thr_ns and struct.unpack_from("q", mm, 8)[0] == beat \
                    and time.monotonic() - last >= SPY_GAP_S:  # fmt: skip
                done, last, t0 = beat, time.monotonic(), time.time()
                try:
                    r = subprocess.run([spy, "dump", "--pid", str(pid), "--nonblocking"], capture_output=True, timeout=10)
                    body, rc = r.stdout + r.stderr[-2000:], r.returncode
                except subprocess.TimeoutExpired:
                    body, rc = b"", "timeout"
                fh.write(f"== beat {beat} t0 {t0:.4f} t1 {time.time():.4f} rc {rc}\n".encode() + body)
                fh.flush()
            time.sleep(SPY_POLL_S)


if __name__ == "__main__":
    _companion(sys.argv[1], int(sys.argv[2]), sys.argv[3], sys.argv[4], float(sys.argv[5]))
