"""
Session worker processes: TRL's OpenEnv harness with `session_processes=K` runs its sessions in K processes the rollout
child spawns, each on a thread pool, instead of in the rollout child's threads. Only compact results come back.

- `export(out)`, in the rollout child before its loop is built (capture/loop_hooks.py): puts the injected
  sitecustomize on `PYTHONPATH` and `AGPROF_ROLLOUT_OUT=out` in the environment. A spawned process inherits both.
- In a multiprocessing spawn child with that variable, the sitecustomize calls `start(out)`: the sandbox layer is armed
  and the process writes `<out>/rollout_w<k>.jsonl` (k: 0, 1, ... in order of start; its pid file names the process to
  the sidecar, so its CPU and py-spy lane are `rollout_w<k>`), and `rollout_w<k>.done` once it has closed it.
- Identity: no TRL rollout context reaches a worker, so the session factory's `create(..., episode_id=...)` (OpenEnv's
  public API, capture/sandbox.py) sets the rollout of the calling thread to `ep:<episode id>`. TRL makes it the rollout's
  `rollout_id`, which comes back in the result; the rollout loop's hook writes it as `rid` on its `rollout` record, and
  the builder maps the worker's records to that rollout. A worker's records are then the rollout child's own, as in
  a thread call.
"""

import atexit
import os
import threading
import time

from . import auto
from . import tools as T


ENV = "AGPROF_ROLLOUT_OUT"
INJECT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "inject")
IN_WORKER = [False]
EPISODE = "ep:"  # a worker's rollout: the episode id, told apart from a trial hash (the rollout of a trial's own calls)


def export(out):
    os.environ[ENV] = out
    path = [p for p in os.environ.get("PYTHONPATH", "").split(os.pathsep) if p]
    if INJECT not in path:
        os.environ["PYTHONPATH"] = os.pathsep.join([INJECT, *path])


def start(out):
    from .spanlog import SpanLog

    k = 0
    while True:  # the first free number: the log file is created by the process that takes it
        try:
            open(os.path.join(out, f"rollout_w{k}.jsonl"), "x").close()
            break
        except FileExistsError:
            k += 1
    IN_WORKER[0] = True
    auto.install(("sandbox",))
    log = SpanLog(out, f"rollout_w{k}")
    T._activate(log)

    def counts():
        while not log._closed:
            time.sleep(2.0)
            summ = auto.summary()
            if summ is not None:
                log.rec("auto", **summ)

    def close():
        summ = auto.summary()
        if summ is not None:
            log.rec("auto", **summ)
        log.close()
        open(os.path.join(out, f"rollout_w{k}.done"), "w").close()

    threading.Thread(target=counts, daemon=True, name="agprof-worker-counts").start()
    atexit.register(close)  # a spawn child leaves through sys.exit (a forked one through os._exit: not one of ours)
