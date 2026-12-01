# Design

## Goal

One `with` block around `trainer.train()` produces one file. That file opens in a viewer that shows, on a shared clock, what the trainer, the rollout worker and vLLM were each doing, and which one the others were waiting for.

The prototype already answers real questions with this view: a 24 s `/pause` stall traced to vLLM's API server event loop, and a stale-drop oscillation traced to the rollout lookahead accounting (TRL #8677). The library keeps what the prototype measures and removes what made it a one-off: a `ProfTrainer` subclass in the training script, a Slurm script that starts the sampler and probes, a build step run by hand, and a page with the runs baked in.

## Non-goals

- A general PyTorch profiler. It knows `AsyncGRPOTrainer` and nothing else.
- Changes to TRL. Everything attaches from outside. A short list of TRL changes that would make the hooks more stable is in [HOOKS.md](HOOKS.md), as a separate later step.
- Live dashboards. The viewer reads finished (or interrupted) captures. Trackio covers live metrics.
- Multi-node capture in the first version. One node, any number of GPUs. The format leaves room for it.

## Parts

```mermaid
flowchart LR
  subgraph job["training job (one node)"]
    T0["trainer rank 0<br/>profile() context"] -->|spawns| C["rollout child<br/>loop hooks"]
    T1["trainer rank 1..n<br/>profile() context"]
    T0 -->|starts| S["sidecar process<br/>GPU, CPU, vLLM /metrics,<br/>health probe, py-spy"]
    V["vLLM (user-started)"]
    S -.scrape, probe, attach.-> V
  end
  T0 & T1 & C & S -->|append JSONL| D[("capture dir")]
  D -->|agprof build<br/>(automatic on exit)| B[["run.agprof"]]
  B --> L["agprof view (local)"]
  B --> H["Hub dataset repo"] --> SP["viewer Space"]
  B -->|drag and drop| SP
```

**1. Capture** (`trl_asyncgrpo_profile.capture`). The `profile()` context. On enter it wraps methods of the trainer instance, swaps the rollout worker's loop class for a profiled one, and on rank 0 starts the sidecar. Every process appends JSON lines to its own file in the capture directory. On exit it restores what it wrapped, stops the sidecar and, on rank 0, builds the bundle.

**2. Bundle** (`trl_asyncgrpo_profile.build`). Turns a capture directory into one `.agprof` file: a zip with a small manifest, a downsampled overview of the whole run, and the detail in time chunks. The build also works on a capture that ended early (preempted job, crash, `kill -9`).

**3. Viewer** (`trl_asyncgrpo_profile/viewer/`, static files). The current page (ranked bottlenecks, timeline, drilldown, collapsible system map, run index), with the data layer replaced by a bundle reader. The same files are served by `agprof view` and deployed to the Space.

## What is measured

Carried over from the prototype. Each row can be turned off; the viewer shows a section that was not captured as "not captured", never as zeros.

| Collector | Where it runs | What it records | Default |
|---|---|---|---|
| Trainer spans | every trainer rank | `wait_data`, `fetch`, `collate`, `forward`, `backward`, `clip`, `optimizer`, `sync_pause`, `sync_transfer`, `sync_resume`, `log`, per step | on |
| Sample fates | rank 0 | each sample pulled from the queue: trained or dropped as stale, with its model version | on |
| Rollout spans | rollout child | `backpressure` (new rollouts on hold), `score`, `score_block` | on |
| Requests | rollout child | one row per generation request: dispatch, done, prompt and completion tokens, model version, group | on |
| Rollout gauges | rollout child, 2 Hz | queue depth, rollouts running, KV cap, token allowance, produced tokens | on |
| Logged metrics | rank 0 | the dict the trainer logs each step | on |
| GPU, process, host | sidecar, 2 Hz | util, memory, power, NVLink and PCIe throughput per GPU; CPU and RSS per process; host CPU, memory, network | on |
| vLLM metrics | sidecar, 2 Hz | running and waiting requests, KV usage, token rates, preemptions, per engine | on if a vLLM URL is known |
| Health probe | sidecar, 2 Hz | time to answer `/health` on a new connection | on if a vLLM URL is known |
| CPU stacks | sidecar, py-spy | collapsed stacks for trainer rank 0, the rollout child, one API server, one engine | `pyspy=Steps(a, b)`, off by default |
| GPU kernels | rank 0, torch.profiler | kernel categories, top kernels, stream activity, module stacks | `kernels=Steps(a, a+2)`, off by default |
| API-server diagnostics | sidecar | keep-alive probes, accept queue, connections per API server | not built yet (the prototype's `diag.py`) |

All timestamps are `time.time()` on the node, so every process shares a clock without any synchronisation step.

### Cost of profiling

- Span logging times itself. Each process writes how long it spent in the logger and how many records it wrote, and the bundle manifest carries it (`capture.overhead`). The viewer shows it next to the run.
- `cuda_sync=True` (default) calls `torch.cuda.synchronize()` at the end of `forward` and `backward` so the time lands in the right stage. It can be turned off; the viewer then labels those stages as launch time, not GPU time.
- py-spy and torch.profiler run only inside their step windows. torch.profiler slows the steps it covers; those steps are marked in the bundle and left out of the summary numbers.

## Layout of the package

```
src/trl_asyncgrpo_profile/
  __init__.py          profile, Steps
  capture/
    context.py         profile(): enter/exit, restore, sidecar lifecycle, build on exit
    trainer_hooks.py   wraps on the trainer instance
    loop_hooks.py      mixin for the rollout loop (runs in the child)
    spanlog.py         append-only JSONL writer
    compat.py          the table of TRL names the hooks touch, and the probe
    sidecar.py         telemetry, vLLM scrape, health probe, py-spy window
    ptrace.py          lets py-spy attach to this process
    inject/sitecustomize.py   same, for processes started with `agprof exec`
  build/
    legacy.py          capture dir -> run dict (the prototype's builder as a function)
    bundle.py          run dict -> .agprof: columns, chunks, overview, manifest (needs numpy)
  bundlefile.py        read, check and annotate bundles with the standard library only
  hub.py               push / pull against a Hub dataset repo
  viewer/              static page (no build step, no framework); reader.js reads bundles
  cli.py               agprof view | ls | check | annotate | push (--repo, --space) | pull | exec | build
examples/              a real training script and its Slurm job
tests/                 build + viewer check on a capture, run on Slurm
```

The base install has no dependencies: the commands that look at bundles use the standard library. Extras: `[capture]` (numpy, psutil, nvidia-ml-py) for `profile()` and `agprof build`, in the training environment next to `trl` and `torch`; `[flames]` (py-spy); `[hub]` (huggingface_hub) for push, pull and `view --repo`; `[all]`.

## Milestones

1. **Port.** Move `prof.py`, `sampler.py`, `health_probe.py` and `build_run_json.py` into the package behind `profile()`, still writing the current `run.json`. The viewer does not change. Check: the same training script with `ProfTrainer` replaced by `with profile(trainer, ...)` gives the same summary numbers as a prototype run.
2. **Bundle.** `.agprof` writer and reader, manifest, columnar sections, overview. Convert the eight existing runs and compare each view against the current Space.
3. **Viewer and CLI.** `agprof view`, drag and drop, saved runs in the browser, run index from manifests.
4. **Hub.** `agprof push`, `?repo=` in the viewer, sign-in for private repos.
5. **Long runs.** Time chunks, rotation of capture files, chunk fetching on zoom. Check with a run of a few thousand steps.
6. **Compat CI.** A tiny real training run against TRL main every night, failing when a hook stops producing records.
