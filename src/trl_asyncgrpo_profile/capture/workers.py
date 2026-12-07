"""
Session worker processes: TRL's OpenEnv harness with `session_processes=K` runs its sessions in K processes the rollout
child spawns, instead of in the rollout child's threads.

- `export(out)`, in the rollout child before its loop is built (capture/loop_hooks.py): puts the injected
  sitecustomize on `PYTHONPATH` and `AGPROF_ROLLOUT_OUT=out` in the environment, which a spawned process inherits.
- There the sitecustomize calls `start(out)`: the sandbox layer is armed and the process writes
  `<out>/rollout_w<k>.jsonl` (k = 0, 1, ... in order of start; its pid file makes `rollout_w<k>` its sidecar role, so
  its CPU and py-spy lane), then `rollout_w<k>.done` once closed.
- No TRL rollout context reaches a worker, so its records carry `ro` = `ep:<episode id>` (capture/sandbox.py), which
  the builder maps to the rollout whose `rollout` record has that `rid`.
"""

import atexit
import os

from . import auto
from . import tools as T
from .spanlog import SpanLog


ENV = "AGPROF_ROLLOUT_OUT"
INJECT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "inject")


def export(out):
    os.environ[ENV] = out
    path = [p for p in os.environ.get("PYTHONPATH", "").split(os.pathsep) if p]
    if INJECT not in path:
        os.environ["PYTHONPATH"] = os.pathsep.join([INJECT, *path])


def start(out):
    k = 0
    while True:  # the first free number: the process that creates the file takes it
        try:
            open(os.path.join(out, f"rollout_w{k}.jsonl"), "x").close()
            break
        except FileExistsError:
            k += 1
    auto.install(("sandbox",))
    log = SpanLog(out, f"rollout_w{k}")
    T._activate(log)

    def close():
        log.close()
        open(os.path.join(out, f"rollout_w{k}.done"), "w").close()

    atexit.register(close)
