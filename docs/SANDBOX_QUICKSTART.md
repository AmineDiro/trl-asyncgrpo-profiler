# Sandboxes: start here

A short tour of sandbox profiling: what it covers, how the pieces fit, the commands to run, and what the viewer shows. [SANDBOX.md](SANDBOX.md) is the full reference; each section below links to its part. [examples/harbor_sandbox/](../examples/harbor_sandbox/) is a launcher that runs all of it on one GPU.

## What it profiles

Rollouts whose agent runs in a sandbox, the way TRL's `examples/async_grpo_harbor` does it:

- **AsyncGRPO + OpenEnv + Harbor, agent in the box.** The trainer's rollout worker opens one session per rollout on the OpenEnv server (`openenv harbor serve`, the process that runs the Harbor sandboxes and the capture proxy). The server runs a Harbor trial: it starts a sandbox, installs the agent (mini-swe-agent, pi, ...), runs it, grades, and stops the sandbox. The agent runs its own tool loop inside the box and reaches vLLM through the server's capture proxy. TRL sees one blocking call per rollout; the profiler opens it up.
- **HarborEnv in the rollout child.** An `environment_factory` that builds Harbor trials inside TRL's rollout worker, with no separate server. The same hooks attach there, with nothing to add.
- **Backends.** Local Apptainer (Harbor's `singularity` environment) and Podman/Docker boxes, sampled from the host. HF Sandboxes (`hf-sandbox`), where the kit runs inside the box and the records come back through Harbor's own exec channel; CPU stacks work on dedicated sandboxes only. An OpenEnv server that runs somewhere you can't start it (a Hugging Face Space behind a URL) can't be profiled: you only get the trainer side of each session.

Checked against Harbor 0.25.0 and OpenEnv 0.15.0 ([Hook points](SANDBOX.md#hook-points)).

## How it works

```mermaid
flowchart LR
  subgraph tr["training script: with profile(trainer, OUT)"]
    T["TRL trainer ranks<br/>steps, weight syncs"]
    R["rollout worker<br/>one session per rollout"]
  end
  V["vLLM<br/>agprof exec --"]
  subgraph es["agprof exec --out OUT -- openenv harbor serve"]
    E["OpenEnv server<br/>trials, sandbox calls,<br/>capture proxy, event loop"]
  end
  subgraph box["each sandbox (Apptainer, Docker, HF Sandbox)"]
    A["agent<br/>mini-swe-agent, pi, ..."]
    K["kit: bash hook, Python hook,<br/>/proc poller, optional py-spy"]
  end
  R -->|session| E
  E -->|start, exec, stop| box
  A -->|model calls| E
  E -->|forwards| V
  E -.->|pull every 30 s| K
  T --> D[("OUT/")]
  R --> D
  E --> D
  D -->|agprof build| B[["OUT.agprof"]]
  B -->|agprof view| W["viewer"]
```

What each piece records:

- **`profile()` in the training script.** The trainer's steps and weight syncs, and in the rollout worker each rollout's phases, its event-loop stalls, and which Harbor trial each rollout became (the `ext` record, from `HarborSession.wait_for_completion`). The `sandbox` layer is on by default and does nothing unless Harbor or OpenEnv is imported.
- **`agprof exec --out OUT` on the OpenEnv server.** It changes the environment and execs the command, so it adds no process. Inside the server, hooks on Harbor and OpenEnv record every sandbox (asked, up, ready, stopped), every call into it (start, each exec, uploads, stop) with its phase, every trial event, and every model call through the capture proxy. A heartbeat records the server's event-loop stalls and its loop thread's CPU, and the server samples its own stacks once with py-spy. Everything goes to `OUT/ext/envsrv-<host>-<pid>.jsonl`.
- **The kit, inside each box.** One exec right after `start` writes three small files into `/tmp` and starts a poller:
  - a bash hook (`BASH_ENV`, on the agent-run exec only): one line per bash the agent starts;
  - a Python hook (`sitecustomize`, Python agents only): each subprocess with its exact start, end and exit code;
  - a `/proc` poller, every 0.5 s: every process in the box, with CPU and memory;
  - with `AGPROF_SANDBOX_STACKS`, py-spy on the agent's Python processes.

  Nothing is sent from inside the box. Every 30 s, and once before `stop`, the OpenEnv server runs one more exec that prints what's new, and parses it on its own threads. Setup and verifier execs get nothing, and the image, the commands and their output stay as they were ([Inside the sandbox](SANDBOX.md#inside-the-sandbox)).
- **`agprof build`** joins rollouts to trials, puts each box's stamps on the host clock ([Clocks](SANDBOX.md#clocks)), and writes the sandbox tables into the bundle. **`agprof view`** draws them.

## How to run it

**1. Two lines in the training script.** Wrap `trainer.train()`, as for any profile:

```python
from trl_asyncgrpo_profile import profile

with profile(trainer, "profiles/my-run"):
    trainer.train()
```

TRL's `async_grpo_harbor.py` builds and trains its trainer inside `main()`; [examples/harbor_sandbox/train.py](../examples/harbor_sandbox/train.py) runs it under `profile()` without editing it.

**2. One prefix on the OpenEnv server**, with the same directory:

```bash
MAX_CONCURRENT_ENVS=9 agprof exec --out profiles/my-run -- openenv harbor serve --dataset D --port 8200 --capture-port 8300
```

The sandbox backend is chosen by the trainer (`--sandbox singularity`, `docker`, `hf-sandbox`, ...), not by the server. For vLLM's CPU stacks, start it under a bare `agprof exec -- vllm serve ...`.

Start the server first and the trainer second, with a fresh directory each run: a trainer pointed at a directory that already holds a run's capture writes into `profiles/my-run.1`, away from the server's records.

**3. Optional: stacks inside the boxes.** `AGPROF_SANDBOX_STACKS=1` in the OpenEnv server's environment samples the agent's Python processes in every box at 10 Hz. That's the recommended setting; `N` samples one box in N. The other settings (pull period, rate, command text) are in [Settings](SANDBOX.md#settings).

```bash
AGPROF_SANDBOX_STACKS=1 agprof exec --out profiles/my-run -- openenv harbor serve ...
```

**4. Build and look.** `profile()` builds a bundle when `train()` returns, while the server may still be writing. Stop the server, then rebuild:

```bash
agprof build profiles/my-run            # profiles/my-run.agprof
agprof check profiles/my-run.agprof     # what was captured, plus stacks cost, slow start and OpenEnv server lines
agprof sandbox profiles/my-run          # text: the trials, then the first one's phases, calls and commands
agprof view profiles/my-run.agprof      # the viewer on http://127.0.0.1:8123/
```

On a remote machine `agprof view` prints the tunnel to open from your own machine, `ssh -N -L 8123:127.0.0.1:8123 <you>@<host>`, then the URL. A directory with only OpenEnv server records (no trainer) builds and opens too.

**Several OpenEnv servers, or servers on other hosts.** Start every server under `agprof exec --out` with the same directory as the trainer, on a filesystem every host sees. Each server writes its own log, and the builder joins them on wall-clock time, so keep the hosts' clocks in sync (chrony). Spreading rollouts over several servers is the client's job: stock `harbor_env` takes one `--server`, so see upstream OpenEnv for that. Details in [The OpenEnv server](SANDBOX.md#the-openenv-server).

**HF Sandboxes.** The trainer passes `--sandbox hf-sandbox`, and the server needs a route the boxes can reach for its capture proxy (`--expose gradio`). Harbor's upload untar fails on HF Sandboxes without a patch: see TRL's `examples/async_grpo_harbor/README.md`. Stacks there upload an 8 MB py-spy binary into each sampled box.

## What you see

**Timeline.** Three lanes come from sandbox profiling:

- **TRL rollout worker event loop**: red where the rollout worker's loop was blocked. With HarborEnv in the rollout child, sandbox calls run on this loop, so their stalls land here.
- **OpenEnv server event loop**: the server's stalls (red, darker the longer) and its loop thread's CPU (a black line, up to one core). With several servers it is one collapsed row that opens to one row per server.
- **sandboxes**: how many boxes are alive, stacked by state (starting, busy, idle, stopping), with the `MAX_CONCURRENT_ENVS` cap as a dashed line when it was set. A click lists the rollouts alive at that moment.

**Drilldown → Sandboxes.** Two tabs:

- **All rollouts**: where sandbox time goes (one bar: start, agent install, agent run, verifier, stop and the time outside them, per rollout on average), the slowest commands and failed exit codes, and one row per rollout, sortable, with cells at or above p90 shaded. Findings appear when start or install is slow, or when stacks cost shows.
- **One rollout**: a one-sentence headline ("49.2 s rollout = 16.5 s start + 17.4 s agent install + 14.1 s agent run ..."), the agent run on one lane (model calls, tool commands, the agent's own time), the run turn by turn, and the waterfall of every host call, command and process. With stacks, a click on any of them shows its flame.

**Drilldown → OpenEnv servers.** One table row per server (sandbox cap, trials, model calls, loop busy share, stalls). A server's view has its stalls, the 12 longest, and its event-loop thread's CPU stacks, with time spent waiting for I/O folded into one "event loop idle" block.

Every part of these views is described in [What the viewer shows](SANDBOX.md#what-the-viewer-shows). What each sandbox could be recorded at (full, no-cgroup, host calls only, ...) is in [Levels](SANDBOX.md#levels).

## Costs

| What | Cost | Where it was measured |
|---|---|---|
| bash hook | about +0.3 ms per `bash -c` | `tests/kit.sbatch` |
| Python hook | about +0.04 ms per subprocess call | |
| `/proc` poller | 1.5 % of a core with 10 processes in the box, 3.6 % with 200 | |
| pulls | one exec into each box every 30 s, one before `stop` | |
| stacks in every box, 10 Hz | rollout wall p50 15.34 s against 15.50-16.14 s with stacks off | CPU bench, 16 boxes at once |
| the same, at 96 boxes at once | 229 against 235 rollouts/min (-3 %); runs of one arm differ by a few percent between jobs | CPU repro, job 593212 |
| py-spy, per sampled process | about 4.5 ms of CPU a second at 10 Hz, plus 14 ms per start | |
| stacks on HF Sandboxes | an 8 MB upload on each sampled box's start path (50-100 ms measured, capped at 8 s) | 4 dedicated sandboxes |
| the OpenEnv server's own py-spy | 100 Hz for 60 s: 227 rollouts/min against 229 without it | CPU repro, job 593212 |

On a GPU run with stacks in all 169 boxes, the stacks table added 38 KB compressed to the bundle. The measurements and the warning `agprof check` prints when sampling gets expensive are in [Cost of stacks](SANDBOX.md#cost-of-stacks).

## Making sandboxes fast

When a slow start or install finding shows up, check these, in order. Details and numbers in [Making sandboxes start fast](SANDBOX.md#making-sandboxes-start-fast):

- **Pre-bake the image.** Harbor redoes its exec-server bootstrap and the agent install in every box. Baking both into the image took start from 12.1 to 3.1 s and install from 11.2 to 2.3 s on one H100. Moving the apt sources out of the image cuts the unconditional `apt-get update`.
- **Run it from an unpacked directory.** An Apptainer image unpacked to node-local disk skips the FUSE helpers each `.sif` box runs: start 1.6 s and install 0.6 s at 32 boxes at once.
- **Check the OpenEnv server before the image.** If the finding names the server's event-loop stalls, the server is the limit: open its lane and its view ([The OpenEnv server](SANDBOX.md#the-openenv-server)), and spread rollouts over several servers.
- **Keep boxes warm.** A pool of started sandboxes takes start out of the rollout; that's a Harbor and OpenEnv feature, see upstream.
