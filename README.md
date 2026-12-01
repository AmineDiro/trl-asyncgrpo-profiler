# trl-asyncgrpo-profile

Profile a TRL `AsyncGRPOTrainer` run and look at where the time goes: trainer stages, the rollout worker, vLLM, the queue between them, GPUs, CPU stacks and GPU kernels, on one timeline.

**Status: first working version.** The capture context, the sidecar, the bundle writer, the CLI (`exec`, `build`, `check`, `ls`, `view`) and the viewer with drag and drop are built and were run on a real 4-GPU training job. Not built yet: `agprof push` and the Hub-backed run list, the hosted Space, overview-based drawing for long runs, rotation of capture files. Each document says what is built and what is still a plan.

## What it looks like

```python
from trl import AsyncGRPOTrainer
from trl_asyncgrpo_profile import profile

trainer = AsyncGRPOTrainer(model=..., args=..., train_dataset=..., reward_funcs=...)

with profile(trainer, "profiles/qwen-4gpu"):
    trainer.train()
```

That writes one file, `profiles/qwen-4gpu.agprof`. Then:

```bash
agprof view profiles/            # local viewer for every bundle in the folder
agprof ls profiles/              # one line of headline numbers per bundle
```

or drop the file on the viewer page. The page is static: the file is read in your browser and is not uploaded anywhere.

## Documents

| | |
|---|---|
| [docs/DESIGN.md](docs/DESIGN.md) | Goals, the three parts (capture, bundle, viewer), what is measured, milestones |
| [docs/HOOKS.md](docs/HOOKS.md) | How the context attaches to a trainer, every hook point in TRL, what happens when TRL changes |
| [docs/FORMAT.md](docs/FORMAT.md) | The capture directory and the `.agprof` bundle |
| [docs/VIEWER.md](docs/VIEWER.md) | CLI, the Space, how loading stays fast on long runs |
| [docs/sketch/](docs/sketch/) | The pseudocode the implementation started from |
| [examples/](examples/) | A real training script with `profile()` and its Slurm job |
