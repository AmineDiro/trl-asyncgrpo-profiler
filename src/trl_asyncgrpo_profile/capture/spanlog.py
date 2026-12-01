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


class SpanLog:
    def __init__(self, out: str, lane: str):
        os.makedirs(out, exist_ok=True)
        self.out = out
        self.lane = lane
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
        c0 = time.perf_counter()
        fields["k"] = kind
        line = json.dumps(fields, default=clean)
        with self._lock:
            if self._closed:
                return
            self._f.write(line + "\n")
            self.n += 1
            now = time.time()
            if now - self._last_flush > 2.0:
                self._f.flush()
                self._last_flush = now
            self.cost_s += time.perf_counter() - c0

    def span(self, name: str, t0: float, t1: float, step=None, lane=None, **attrs):
        self.rec("span", lane=lane or self.lane, name=name, t0=t0, t1=t1, step=step, attrs=attrs or None)

    def close(self):
        self.rec("overhead", cost_s=self.cost_s, records=self.n, hook_errors=self.errors)
        with self._lock:
            self._f.flush()
            self._f.close()
            self._closed = True
