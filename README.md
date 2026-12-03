# trl-asyncgrpo-profile

Profile a TRL `AsyncGRPOTrainer` run and look at where the time goes: trainer stages, the rollout worker, vLLM, the queue between them, GPUs, CPU stacks and GPU kernels, on one timeline. With sandboxed rollouts (Harbor through OpenEnv), also each sandbox, the commands the agent runs inside it and the OpenEnv server ([docs/SANDBOX_QUICKSTART.md](docs/SANDBOX_QUICKSTART.md)).

![Timeline of a profiled run over seven optimizer steps](figures/timeline-hero.png)

*Seven optimizer steps of a real 4-GPU run on one time axis: each trainer rank's stages (red = waiting for data), why rank 0 waits, the load of both vLLM engines, how many rollouts run against how many may (hatched = new rollouts on hold), the queue, and GPU utilization.*

**Status: first working version**, checked on one setup (see [What was checked](#what-was-checked)). Not built: overview-based drawing and lazy loading for long runs, rotation of capture files, API-server diagnostics, multi-node capture.

## Quickstart

### 1. Install

Two places, two installs. The package is not on PyPI yet; install from GitHub.

```bash
# in the training environment (next to trl and vllm): capture and bundle building
uv pip install "trl-asyncgrpo-profile[capture,flames] @ git+https://github.com/AmineDiro/trl-asyncgrpo-profiler"

# on a laptop, to look at bundles: no torch, no numpy, nothing to install permanently
uvx --from git+https://github.com/AmineDiro/trl-asyncgrpo-profiler agprof view runs/
```

| Extra | Adds | Needed for |
|---|---|---|
| (none) | nothing, standard library only | `agprof view`, `ls`, `check`, `annotate`, `exec` |
| `capture` | numpy, psutil, nvidia-ml-py | `profile()` in the training script, `agprof build` |
| `flames` | py-spy | CPU stacks (`pyspy=Steps(...)`) |
| `hub` | huggingface_hub | `agprof push`, `pull`, `view --repo` |
| `all` | all of the above | |

### 2. Capture

Put `agprof exec --out` in front of the training command. The script doesn't change, and you keep your own trainer class and `loop_cls`.

```bash
agprof exec --out profiles/my-run --pyspy-steps 26:32 --kernel-steps 45:47 -- python train.py ...
```

`--pyspy-steps` (CPU stacks) and `--kernel-steps` (GPU kernels) are optional and take optimizer steps `FIRST:LAST`, last one excluded.

Every transformers `Trainer` the command trains (`AsyncGRPOTrainer` and TRL's other trainers included) has its `train()` run inside `profile(trainer, "profiles/my-run")`. To do it in the script instead, wrap the call yourself: `with profile(trainer, "profiles/my-run", pyspy=Steps(26, 32)): trainer.train()` (`from trl_asyncgrpo_profile import Steps, profile`).

Start vLLM through `agprof exec` if you want its CPU stacks (everything else is captured without it):

```bash
agprof exec -- vllm serve deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B --port 8000 ...
```

When training ends you have one file, `profiles/my-run.agprof` (under 1 MB for a 60-step run), next to the capture directory it was built from. [examples/](examples/) has a complete training script and its Slurm job.

### 3. Look

```bash
agprof view profiles/                 # the viewer, on every bundle under the folder
agprof ls profiles/                   # one line of headline numbers per bundle
agprof check profiles/my-run.agprof   # what was captured, what was not

agprof annotate profiles/my-run.agprof --label "4 GPUs, chunk size 1" --tag fix   # name it in the run list
agprof annotate profiles/my-run.agprof findings.json                              # attach written findings

agprof push profiles/*.agprof --space me/asyncgrpo-runs       # publish them as a private Space: a page to share
agprof push profiles/*.agprof --repo me/asyncgrpo-profiles    # or keep them in a private Hub dataset repo
agprof view --repo me/asyncgrpo-profiles                      # and look at them from any machine
```

`agprof view` serves the page from your machine only. On a remote machine it prints the `ssh -L` line to reach it. You can also drop `.agprof` files on the page: they are read in your browser and not uploaded. `agprof` alone lists every command with an example.

## What you get

[docs/GUIDE.md](docs/GUIDE.md) explains every part of the page: what it shows, where the numbers come from, and what a problem looks like there.

![The top of a profile: run index, time budget and ranked bottlenecks](figures/overview.png)

*The top of the page: the runs you have, where trainer rank 0's time went in the window, and the bottlenecks ranked.*

![Model map of GPU kernel time with one layer open](figures/kernels-map.png)

*GPU kernel time of the profiled steps as a map of the model: one block per layer, split into forward, recompute and gradients, with layer 5 opened to its submodules and top kernels.*

![CPU stacks of a vLLM API server](figures/drilldown-cpu.png)

*CPU stacks of a vLLM API server, sampled with py-spy while training runs.*

![System map](figures/map.png)

*The system map: the components, the flows between them and their numbers for the current window.*

The figures are generated in the viewer's dark theme from a real bundle by `sbatch tools/figures.sbatch` (or `python tools/figures.py figures/ <bundle>...` with Playwright installed). The script fails if the page logs a console error.

## Documents

| | |
|---|---|
| [docs/GUIDE.md](docs/GUIDE.md) | How to read a profile, section by section, with a glossary |
| [docs/ROADMAP.md](docs/ROADMAP.md) | What has to be fixed before wider use, what comes next, a map of the code |
| [docs/DESIGN.md](docs/DESIGN.md) | Goals, the three parts (capture, bundle, viewer), what is measured, milestones |
| [docs/SANDBOX_QUICKSTART.md](docs/SANDBOX_QUICKSTART.md) | Sandboxed rollouts, start here: what is profiled, how the pieces fit, the commands to run, what the viewer shows, costs |
| [docs/SANDBOX.md](docs/SANDBOX.md) | Sandboxed rollouts, the reference: setups and backends (Harbor, OpenEnv, HF Sandboxes), with `agprof exec --out` on the OpenEnv server (`openenv harbor serve`, the process that runs the Harbor sandboxes and the capture proxy); what is captured and how records join, settings, the viewer's Sandboxes section, records and bundle tables, costs, limits, privacy, hook points |
| [docs/SANDBOX_CASE_STUDY.md](docs/SANDBOX_CASE_STUDY.md) | One sandbox setup worked through (Harbor on Apptainer, mini-swe-agent): faster sandbox starts, and how the cost of stacks was brought down |
| [docs/TOOLS.md](docs/TOOLS.md) | Tool calls: what is recorded automatically in the rollout worker (stock tool calls, thread-pool calls, waits on asyncio primitives, event-loop lag, by default), `tool_span` for detail, what the profile shows |
| [docs/HOOKS.md](docs/HOOKS.md) | How the context attaches to a trainer, every hook point in TRL, what happens when TRL changes |
| [docs/FORMAT.md](docs/FORMAT.md) | The capture directory and the `.agprof` bundle |
| [docs/VIEWER.md](docs/VIEWER.md) | CLI, publishing to a Space, how loading stays fast on long runs |
| [docs/sketch/](docs/sketch/) | The pseudocode the implementation started from |
| [examples/](examples/) | A real training script with `profile()` and its Slurm job; [examples/harbor_sandbox/](examples/harbor_sandbox/) profiles TRL's Harbor example with its sandboxes |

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
- **CLI without the ML stack** (`tests/cli.sbatch`): in a fresh `uv venv` with only the base install (no torch, numpy, trl, psutil or huggingface_hub), `ls`, `check`, `annotate` and `view` work, and the viewer check passes with zero console errors on bundles annotated there: the page shows the label, the tag, the written finding and the intro. The expected failures (no bundle, not a bundle, a truncated bundle, a missing extra, bad findings) each print one line and exit 2. A taken port falls back to a free one, and in an SSH session `view` prints the `ssh -L` line.
- **Start time of `agprof --help`**: 32.6 s before the lazy imports (median of 5, training venv on network storage, because importing the package imported torch, transformers and trl), 0.10 s after in the same venv, 0.06 s in the fresh venv.
- **Hub** (`tests/cli.sbatch`, with the `[hub]` extra): the two real bundles pushed to a private dataset repo in two pushes, `index.json` rewritten each time (2 rows with path, label and tag), pulled back byte-identical, and opened with `agprof view --repo` in headless Chromium with zero console errors. A repo that does not exist gives a one-line error. Every entry of the pushed bundles was searched for the user name, the host name and absolute paths of the machine: none found.
- **Publishing to a Space** (`tests/space.sbatch`, against a live private Space): `agprof push --space` created a static private Space, a second push added a run, `--remove` dropped one, and pushing both again left two. Headless Chromium on the live Space (with an Authorization header, which is not the token-in-URL iframe a browser gets for a private Space) opened both runs, the first drawn about 0.5 s after navigation. Switching runs, adding a local file and forgetting it caused no document load; every request went to the Space's own origin apart from Google Fonts; zero console errors apart from the fonts' CORS noise that the header causes in this harness. Not checked: the Space opened by a person in a browser through huggingface.co, and a public Space.
- **Install line** (`tests/install.sbatch`): `uvx --from git+https://github.com/AmineDiro/trl-asyncgrpo-profiler agprof ...` from an empty uv cache, with the pushed main, runs `agprof`, `ls` and `check` in an environment with no torch, numpy, trl or huggingface_hub. The `uv pip install "...[capture,flames] @ git+..."` line for the training environment was not run; the real runs used the source tree on `PYTHONPATH`.
- **A second trainer setup, with tool calls**: text-to-SQL on BIRD databases (River's recipe) with Qwen3.6-35B-A3B and with Qwen3.5-9B, LoRA r32, 2 trainer ranks under `torchrun`, a custom `loop_cls` that runs its own multi-turn episode, 2 vLLM engines started through `agprof exec`, 30 steps each. Every trainer and loop hook attached with 0 hook errors, including the weight-sync hooks under LoRA; py-spy produced stacks for the four processes plus the native-frame sampler on the rollout worker. The episode code samples through `_post` without `generate_one_turn`, so its requests are recorded by the `_post` hook. 30,036 and 38,175 tool calls were recorded. Headless Chromium went through the tool calls lane, every part of the Tools tab (slot view zoom, longest waits, paged table, flame, CPU stacks, one rollout) at 1500 and 1280 px, and the published Space, with zero console errors. One run per model.
- **Sandboxes**: Harbor through OpenEnv on local Apptainer boxes, Qwen3-1.7B with LoRA r8, vLLM and the trainer on one H100 (hopper-dev, 2026-12-03, TRL `bcd020cab`, vLLM 0.33.0, Harbor 0.25.0, OpenEnv 0.15.0). `examples/harbor_sandbox/run.sh` as committed, with the three processes under `agprof exec` and no change to TRL's example, 4 steps at 8 rollouts in flight: one capture directory (no `.1`), a bundle with 4 trainer steps, 325 rollouts, 330 Harbor trials and 330 sandboxes (the last trials were in flight when training stopped), 2,277 model calls, the OpenEnv server's log and stacks, py-spy stacks of the trainer, the rollout worker, vLLM and the server, 0 hook errors. The costs of the in-box kit and stacks were measured on CPU benches with up to 96 boxes at once ([docs/SANDBOX_CASE_STUDY.md](docs/SANDBOX_CASE_STUDY.md)).
- **`agprof exec --out` on other trainers** (`tests/exec_trainer.sbatch`, CPU): a plain transformers `Trainer` and TRL's `SFTTrainer` on a tiny model are profiled with no change to the script, each `train()` call into its own directory, and a script that calls `profile()` itself is not captured twice.
- **Figures**: `tools/figures.sbatch` regenerates `figures/` from the second real run; it refuses to write if the page logs a console error.

Not checked: TRL versions other than the three used (39a92dee8 with PR 8677, ed2a24972, bcd020cab); full fine-tuning of a large model; environments other than Harbor through OpenEnv; TRL's stock tool calling (the hook on `_execute_tool_calls` is written and attached, but both tool runs used a custom loop that does not call it); an interrupted run; a hook going missing; vLLM started without `agprof exec`; vLLM on another host; runs longer than 60 steps; browsers other than Chromium; reading a bundle with Range requests over a real network (the Hub path downloads whole files); a real drag-and-drop gesture; `agprof push --public`; pushing to a repo that already holds many bundles.

Known effects of the profiler on the profile: with `cuda_sync=True` the trainer's CPU stacks show `torch.cuda.synchronize` and the hook wrappers as frames (17% of rank 0's samples in the run above). The two steps under torch.profiler are slower and are left out of the summary numbers.
