# trl-asyncgrpo-profile

Profile a TRL `AsyncGRPOTrainer` run and look at where the time goes: trainer stages, the rollout worker, vLLM, the queue between them, GPUs, CPU stacks and GPU kernels, on one timeline. With sandboxed rollouts (Harbor through OpenEnv, or a harness that drives HF Sandboxes itself), also each sandbox, the commands the agent runs inside it and the OpenEnv server ([docs/SANDBOX_QUICKSTART.md](docs/SANDBOX_QUICKSTART.md)).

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
| `flames` | py-spy | CPU stacks (`--pyspy-steps`, or `pyspy=Steps(...)` in the script) |
| `hub` | huggingface_hub | `agprof push`, `pull`, `view --repo` |
| `all` | all of the above | |

### 2. Capture

Put `agprof exec --out` in front of the training command. The script doesn't change, and you keep your own trainer class and `loop_cls`.

```bash
agprof exec --out profiles/my-run --pyspy-steps 26:32 --kernel-steps 45:47 -- python train.py ...
```

`--pyspy-steps` (CPU stacks) and `--kernel-steps` (GPU kernels) are optional and take optimizer steps `FIRST:LAST`, last one excluded.

Every transformers `Trainer` the command trains (`AsyncGRPOTrainer` and TRL's other trainers included) has its `train()` run inside `profile(trainer, "profiles/my-run")`. To do it in the script instead, wrap the call yourself: `with profile(trainer, "profiles/my-run", pyspy=Steps(26, 32)): trainer.train()` (`from trl_asyncgrpo_profile import Steps, profile`). On a trainer other than `AsyncGRPOTrainer` the profile has the trainer side only: steps, forward, backward, optimizer, GPU and process lanes, CPU stacks and GPU kernels. There is no rollout worker, queue, vLLM or weight-sync section.

Start vLLM through `agprof exec` to get its CPU stacks. When vLLM runs in a job of its own (another Slurm job, another node), also give it `--out` with the trainer's capture directory (`profiles/my-run` above, as an absolute path) on a filesystem both jobs see; without it vLLM's GPU has no lane.

```bash
agprof exec -- vllm serve deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B --port 8000 ...              # same job as the trainer
agprof exec --out /shared/profiles/my-run -- vllm serve deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B --port 8000 ...  # a job of its own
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
| [docs/DESIGN.md](docs/DESIGN.md) | Goals, the three parts (capture, bundle, viewer), what is measured |
| [docs/SANDBOX_QUICKSTART.md](docs/SANDBOX_QUICKSTART.md) | Sandboxed rollouts, start here: what is profiled, the commands, what the viewer shows |
| [docs/SANDBOX.md](docs/SANDBOX.md) | Sandboxed rollouts, the reference: setups and backends, records, settings, viewer, costs, limits, privacy |
| [docs/SANDBOX_CASE_STUDY.md](docs/SANDBOX_CASE_STUDY.md) | One sandbox setup worked through (Harbor on Apptainer, mini-swe-agent): faster sandbox starts, and how the cost of stacks was brought down |
| [docs/TOOLS.md](docs/TOOLS.md) | Tool calls: what is recorded with no code, `tool_span` for detail, what the profile shows |
| [docs/HOOKS.md](docs/HOOKS.md) | How the profiler attaches (`profile()` and `agprof exec --out`), every hook point, event-loop stalls, what happens when TRL changes |
| [docs/FORMAT.md](docs/FORMAT.md) | The capture directory and the `.agprof` bundle |
| [docs/CHECKED.md](docs/CHECKED.md) | What was run, on which versions, and what was not checked |
| [docs/VIEWER.md](docs/VIEWER.md) | The `view` server, publishing to a Space, how loading stays fast |
| [docs/sketch/](docs/sketch/) | The pseudocode the implementation started from |
| [examples/](examples/) | A real training script with `profile()` and its Slurm job; [examples/harbor_sandbox/](examples/harbor_sandbox/) profiles TRL's Harbor example with its sandboxes |

## What was checked

Two runs of one 4-GPU setup (2 trainer ranks under FSDP2, 2 vLLM engines, 60 steps), a LoRA tool-calling run with a custom loop, and a Harbor sandbox run on one H100, plus CPU tests for the builder, the CLI, the viewer and `agprof exec --out` on other trainers. Versions, numbers next to the prototype, and what was not checked: [docs/CHECKED.md](docs/CHECKED.md).

With `cuda_sync=True` the trainer's CPU stacks show `torch.cuda.synchronize` and the hook wrappers as frames (17% of rank 0's samples in the 4-GPU run). The two steps under torch.profiler are slower and are left out of the summary numbers.
