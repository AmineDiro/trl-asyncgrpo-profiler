# trl-asyncgrpo-profile

Profile a TRL `AsyncGRPOTrainer` run and look at where the time goes: trainer stages, the rollout worker, vLLM, the queue between them, GPUs, CPU stacks and GPU kernels, on one timeline.

**Status: first working version**, checked on one setup (see "What was checked" below). Built: the capture context, the sidecar, the bundle writer, the CLI (`exec`, `build`, `check`, `ls`, `view`) and the viewer with local files and in-place run switching. Not built: `agprof push` and the Hub-backed run list (`?repo=`), the hosted Space, overview-based drawing and lazy loading for long runs, rotation of capture files, API-server diagnostics, multi-node capture. Each document says what is built and what is still a plan.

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

## What was checked

All on Slurm, 2026-12-01, with TRL `39a92dee8` plus PR #8677, vLLM 0.34.0, torch 2.14.0+cu130.

- **Real run, twice** (`examples/job.sbatch`: 4 x B300, 2 trainer ranks under FSDP2, vLLM with 2 engines and 8 API servers started through `agprof exec`, DeepSeek-R1-Distill-Qwen-1.5B, 60 steps, stock `AsyncGRPOTrainer` inside `with profile(...)`). Both runs wrote a bundle on exit (0.66 and 0.70 MB). In both, all 17 hooks attached, 0 hook errors, py-spy stacks for trainer rank 0, the rollout child, API server 0 and engine 0, and the GPU kernel view. The first run named only the two trainer GPUs; that was a sidecar bug (it skipped vLLM's unnamed GPU worker processes), fixed before the second run, which names all four.
- **Numbers next to the prototype** (same job shape and config, one run each, so differences of a few percent are run-to-run noise):

  | | prototype (`ProfTrainer` subclass) | library run 1 | library run 2 |
  |---|---|---|---|
  | mean step | 9.50 s | 9.39 s | 9.59 s |
  | trainer computing / starved | 47% / 44% | 48% / 42% | 46% / 45% |
  | tokens dropped stale | 5% | 6% | 6% |
  | generated tok/s | 52.0k | 51.3k | 51.7k |
  | trained samples/min | 425 | 430 | 426 |
  | span logging cost, whole run | not compared | 0.2 s rank 0, 0.5 s rollout child | 0.2 s, 0.5 s |

- **Builder against the prototype's**: on the prototype's raw capture of its run, the library's builder gives the same spans, requests, steps, series, flames, kernels and all 22 summary numbers (`tests/legacy.sbatch`).
- **Viewer**: headless Chromium opens the bundles through `agprof view`, clicks every map layer, drilldown tab and finding, zooms the timeline, switches runs without a page reload, adds a bundle through the file input (the code path drag and drop uses), reloads and finds it still listed, then forgets it. Zero console errors or warnings (`tests/view.sbatch`). Opening a run took about 150 ms to load and 100 ms to draw, served from localhost.

Not checked: any other TRL version, model, or trainer option (LoRA sync, environments, a custom `loop_cls`); an interrupted run; a hook going missing; vLLM started without `agprof exec`; vLLM on another host; runs longer than 60 steps; browsers other than Chromium; loading over a real network; a real drag-and-drop gesture.

Known effects of the profiler on the profile: with `cuda_sync=True` the trainer's CPU stacks show `torch.cuda.synchronize` and the hook wrappers as frames (17% of rank 0's samples in the run above). The two steps under torch.profiler are slower and are left out of the summary numbers.
