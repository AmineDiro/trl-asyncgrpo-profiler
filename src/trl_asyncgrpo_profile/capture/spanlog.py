"""Append-only JSONL, one writer per file. Every record carries `time.time()` stamps, so all processes share a clock."""
import collections
import json
import math
import os
import threading
import time


def clean(v):
    if isinstance(v, float) and not math.isfinite(v):
        return None
    if hasattr(v, "item"):  # tensors and numpy scalars
        return clean(v.item())
    return str(v)


def claim_dir(out: str, run_id: str) -> str:
    """
    The directory this run captures into: `out`, or `out.1`, `out.2`, ... when `out` already holds the capture of
    another run (a second run, or a requeued job, pointed at the same directory). Two runs appended to the same files
    would be built into one bundle with wrong numbers. Every process of one run passes the same `run_id` and gets the
    same directory; the first one to arrive writes the id into `<dir>/run_id`.
    """
    n = waited = 0
    while True:
        d = out if n == 0 else f"{out}.{n}"
        os.makedirs(d, exist_ok=True)
        marker = os.path.join(d, "run_id")
        try:
            owner = open(marker).read()
        except FileNotFoundError:
            if any(f.endswith(".jsonl") or f == "capture.json" for f in os.listdir(d)) and not os.path.exists(marker):
                n += 1  # a capture from before run ids existed
                continue
            try:
                with open(marker, "x") as f:
                    f.write(run_id)
                return d
            except FileExistsError:  # another process, of this run or of another one, was first: read what it wrote
                continue
        if owner == run_id:
            return d
        if owner == "" and waited < 40:  # created by another process an instant ago, not written yet
            waited += 1
            time.sleep(0.05)
            continue
        n += 1


class SpanLog:
    """Callers only serialize a record and append it to an in-memory queue; one writer thread per process does the file
    I/O. The files live on a network filesystem where a write or a flush can take seconds, and the callers are hooks in
    user code: an event loop and hundreds of agent threads that must never wait on it."""

    MAX_BACKLOG = 200_000  # lines not written yet; past this a record is dropped and counted in `dropped`
    FLUSH_S = 1.0

    def __init__(self, out: str, lane: str):
        os.makedirs(out, exist_ok=True)
        self.out = out
        self.lane = lane
        # append: the directory belongs to this capture alone (claim_dir), so there is nothing of another run to
        # keep out, and a process that opens its log twice must not erase what it wrote
        self._f = open(os.path.join(out, f"{lane}.jsonl"), "a", buffering=1 << 16)
        self.cost_s = 0.0  # time spent in this logger by the callers: the profiling overhead of the span records
        self.n = 0
        self.errors = 0
        self.dropped = 0
        self._closed = False
        self._start_writer()
        self.rec("pid", pid=os.getpid(), ppid=os.getppid())
        with open(os.path.join(out, f"{lane}.pid"), "w") as f:
            f.write(str(os.getpid()))

    def _start_writer(self):
        # also in a forked child, on its first record: the parent's writer thread did not survive the fork, and the
        # lines still queued are the parent's to write
        self._pid = os.getpid()
        self._q = collections.deque()
        self._wake = threading.Event()
        self._wlock = threading.Lock()  # held by the writer over a batch, only `flush` waits on it, never a caller
        self._stop = False
        self._writer = threading.Thread(target=self._write_loop, daemon=True, name=f"agprof-spanlog-{self.lane}")
        self._writer.start()

    def _write_loop(self):
        while True:
            self._wake.wait(self.FLUSH_S)
            self._wake.clear()
            stop = self._stop  # read before the drain: what was queued before `close` gets written
            with self._wlock:
                lines = []
                while self._q:
                    lines.append(self._q.popleft())
                try:
                    if lines:
                        self._f.write("".join(lines))
                        self._f.flush()
                except Exception:  # a full disk: nothing more is written
                    self.errors += len(lines)
                    self._closed = True
                    return
            if stop:
                return

    def flush(self):
        """Wait until what is queued now is in the file, for a reader of the file while the log is open."""
        self._wake.set()
        while self._q and self._writer.is_alive():
            time.sleep(0.005)
        with self._wlock:
            pass

    def rec(self, kind: str, **fields):
        """Queue one record. Never raises nor waits on the file: the hooks call this from inside user code (after a
        semaphore was acquired, in the `finally` of a request), where an exception would be the user's. A record that
        cannot be serialized is counted in `errors`, one the writer is too far behind for in `dropped`."""
        try:
            c0 = time.perf_counter()
            if self._closed:
                return
            if self._pid != os.getpid():
                self._start_writer()
            fields["k"] = kind
            line = json.dumps(fields, default=clean)
            if len(self._q) >= self.MAX_BACKLOG:
                self.dropped += 1
            else:
                self._q.append(line + "\n")
                self.n += 1
            self.cost_s += time.perf_counter() - c0
        except Exception:
            self.errors += 1

    def span(self, name: str, t0: float, t1: float, step=None, lane=None, **attrs):
        self.rec("span", lane=lane or self.lane, name=name, t0=t0, t1=t1, step=step, attrs=attrs or None)

    def close(self):
        if self._pid != os.getpid():
            self._start_writer()
        # past the backlog bound: the one record that says how many were dropped
        rec = {"cost_s": self.cost_s, "records": self.n, "hook_errors": self.errors, "dropped": self.dropped}
        self._q.append(json.dumps({**rec, "k": "overhead"}) + "\n")
        self._closed = True
        self._stop = True
        self._wake.set()
        self._writer.join(30)
        try:
            self._f.close()
        except Exception:
            pass
