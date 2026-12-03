"""
TRL's `examples/async_grpo_harbor/async_grpo_harbor.py`, run with `trainer.train()` inside `profile(...)`.

The example builds and trains its trainer inside `main()`, so this file does not edit it: it imports the example, swaps
its `HarnessAsyncGRPOTrainer` name for a subclass whose `train()` runs inside the profiler, and calls `main()` with the
same command line. Launched by `run.sh`.

Environment:
    TRL_SRC       a TRL checkout that has examples/async_grpo_harbor
    PROFILE_OUT   the capture directory; the OpenEnv server's `agprof exec --out` gets the same one
    PYSPY_STEPS   optional, `a:b`: CPU stacks of the trainer, rollout worker, vLLM and OpenEnv server over steps a to b - 1
"""

import os
import sys

sys.path.insert(0, os.path.join(os.environ["TRL_SRC"], "examples", "async_grpo_harbor"))
import async_grpo_harbor as example  # noqa: E402

from trl_asyncgrpo_profile import Steps, profile  # noqa: E402


PYSPY_STEPS = os.environ.get("PYSPY_STEPS")


class ProfiledTrainer(example.HarnessAsyncGRPOTrainer):
    def train(self, *args, **kwargs):
        pyspy = Steps(*map(int, PYSPY_STEPS.split(":"))) if PYSPY_STEPS else None
        with profile(self, os.environ["PROFILE_OUT"], pyspy=pyspy, meta={"example": "async_grpo_harbor"}):
            return super().train(*args, **kwargs)


example.HarnessAsyncGRPOTrainer = ProfiledTrainer

if __name__ == "__main__":
    example.main()
