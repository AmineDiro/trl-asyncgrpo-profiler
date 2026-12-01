# trl-asyncgrpo-profile

Profile a TRL `AsyncGRPOTrainer` run and look at where the time goes: trainer stages, the rollout worker, vLLM, the queue between them, GPUs, CPU stacks and GPU kernels, on one timeline.

**Status: design only.** This repo holds the design documents and pseudocode. Nothing here runs yet. The working prototype this design comes from lives in a private project (`asyncgrpo-profile-map`); the design describes how to turn it into a library.

## What it will look like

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
agprof push profiles/qwen-4gpu.agprof --repo me/asyncgrpo-profiles   # keep it on the Hub
```

or drop the file on the viewer Space. The Space is static: the file is read in your browser and is not uploaded anywhere.

## Documents

| | |
|---|---|
| [docs/DESIGN.md](docs/DESIGN.md) | Goals, the three parts (capture, bundle, viewer), what is measured, milestones |
| [docs/HOOKS.md](docs/HOOKS.md) | How the context attaches to a trainer, every hook point in TRL, what happens when TRL changes |
| [docs/FORMAT.md](docs/FORMAT.md) | The capture directory and the `.agprof` bundle |
| [docs/VIEWER.md](docs/VIEWER.md) | CLI, the Space, how loading stays fast on long runs |
| [docs/sketch/](docs/sketch/) | Pseudocode for each module |
