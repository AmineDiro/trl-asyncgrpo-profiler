"""Append-only JSONL, one writer per file. Every record carries `time.time()` stamps, so all processes share a clock."""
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
    def __init__(self, out: str, lane: str):
        os.makedirs(out, exist_ok=True)
        self.out = out
        self.lane = lane
        # append: the directory belongs to this run alone (claim_dir), and a second rollout worker of the same
        # capture (two train() calls in one profile()) must not erase the first one's records
        self._f = open(os.path.join(out, f"{lane}.jsonl"), "a", buffering=1 << 16)
        self._lock = threading.Lock()
        self.cost_s = 0.0  # time spent in this logger: the profiling overhead of the span records
        self.n = 0
        self.errors = 0
        self._last_flush = time.time()
        self._closed = False
        self.rec("pid", pid=os.getpid(), ppid=os.getppid())
        with open(os.path.join(out, f"{lane}.pid"), "w") as f:
            f.write(str(os.getpid()))

    def rec(self, kind: str, **fields):
        """Write one record. Never raises: the hooks call this from inside user code (after a semaphore was acquired,
        in the `finally` of a request), where an exception would be the user's. A record that cannot be written is
        counted in `errors`; after a write error (a full disk) nothing more is written."""
        try:
            c0 = time.perf_counter()
            fields["k"] = kind
            line = json.dumps(fields, default=clean)
            with self._lock:
                if self._closed:
                    return
                try:
                    self._f.write(line + "\n")
                    self.n += 1
                    now = time.time()
                    if now - self._last_flush > 2.0:
                        self._last_flush = now
                        self._f.flush()
                except OSError:
                    self._closed = True
                    raise
                self.cost_s += time.perf_counter() - c0
        except Exception:
            self.errors += 1

    def span(self, name: str, t0: float, t1: float, step=None, lane=None, **attrs):
        self.rec("span", lane=lane or self.lane, name=name, t0=t0, t1=t1, step=step, attrs=attrs or None)

    def close(self):
        self.rec("overhead", cost_s=self.cost_s, records=self.n, hook_errors=self.errors)
        with self._lock:
            self._closed = True
            try:
                self._f.flush()
                self._f.close()
            except Exception:
                pass
