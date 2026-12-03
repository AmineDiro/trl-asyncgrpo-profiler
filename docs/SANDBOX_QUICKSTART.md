# Sandboxes: start here

A short tour of sandbox profiling: what it covers, how the pieces fit, the commands to run, and what the viewer shows. [SANDBOX.md](SANDBOX.md) is the full reference; each section below links to its part. [examples/harbor_sandbox/](../examples/harbor_sandbox/) is a launcher that runs all of it on one GPU, and [SANDBOX_CASE_STUDY.md](SANDBOX_CASE_STUDY.md) works one setup through.

## What it profiles

Rollouts whose agent runs in a sandbox, with OpenEnv and Harbor (TRL's `examples/async_grpo_harbor` is one such setup):

- **AsyncGRPO + OpenEnv + Harbor, agent in the box.** The trainer's rollout worker opens one session per rollout on the OpenEnv server (`openenv harbor serve`, the process that runs the Harbor sandboxes and the capture proxy). The server runs a Harbor trial: it starts a sandbox, installs the agent (for example mini-swe-agent), runs it, grades, and stops the sandbox. The agent runs its own tool loop inside the box and reaches vLLM through the server's capture proxy. TRL sees one blocking call per rollout; the profiler opens it up.
- **Harbor in the rollout child.** An `environment_factory` (the `AsyncGRPOTrainer` argument) whose environments run Harbor trials themselves, inside TRL's rollout worker, with no separate server. The same hooks attach there, with nothing to add.
- **Backends.** Local Apptainer (Harbor's `singularity` environment), Podman and Docker boxes, sampled from the host. HF Sandboxes (`hf-sandbox`), where the kit runs inside the box and the records come back through Harbor's own exec channel; CPU stacks work on dedicated HF Sandboxes only (a box of your own, where the kit runs as root), not on pooled ones (shared boxes where the agent runs as an unprivileged user, uid 20000, and py-spy can't attach). Other remote backends (`e2b`, ...) get the kit through their `exec` but no stacks. An OpenEnv server that runs somewhere you can't start it (a Hugging Face Space behind a URL) can't be profiled: you only get the trainer side of each session. The full table is in [Setups](SANDBOX.md#setups).

Checked against Harbor 0.25.0 and OpenEnv 0.15.0 ([Hook points](SANDBOX.md#hook-points)).

## How it works

```mermaid
flowchart LR
  subgraph tr["training script, under agprof exec --out OUT"]
    T["TRL trainer ranks<br/>steps, weight syncs"]
    R["rollout worker<br/>one session per rollout"]
  end
  V["vLLM<br/>agprof exec --"]
  subgraph es["agprof exec --out OUT -- openenv harbor serve"]
    E["OpenEnv server<br/>trials, sandbox calls,<br/>capture proxy, event loop"]
  end
  subgraph box["each sandbox (Apptainer, Docker, HF Sandbox)"]
    A["agent<br/>its own tool loop"]
    K["kit: bash hook, Python hook,<br/>/proc poller, optional py-spy"]
  end
  R -->|session| E
  T -->|weight sync| V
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

- **`agprof exec --out OUT` on the training command.** It runs the trainer's `train()` inside `profile(trainer, OUT)`, with no change to the script, and records the trainer's steps and weight syncs, and in the rollout worker each rollout's phases, its event-loop stalls, and which Harbor trial each rollout became (from `harbor_env`'s `HarborSession.wait_for_completion`). The `sandbox` layer is on by default and does nothing unless Harbor or OpenEnv is imported.
- **`agprof exec --out OUT` on the OpenEnv server.** It changes the environment and execs the command, so it adds no process. Inside the server, hooks on Harbor and OpenEnv record every sandbox (asked, up, ready, stopped), every call into it (start, each exec, uploads, stop) with its phase, every trial event, and every model call through the capture proxy. A heartbeat records the server's event-loop stalls and its loop thread's CPU, and the server samples its own stacks once with py-spy. Everything goes to `OUT/ext/envsrv-<host>-<pid>.jsonl`.
- **The kit, inside each box.** One exec right after `start` writes three small files into `/tmp` and starts a poller:
  - a bash hook (`BASH_ENV`, on the agent-run exec only): one line per bash the agent starts;
  - a Python hook (`sitecustomize`, for agents known to be Python, today mini-swe-agent): each subprocess with its exact start, end and exit code;
  - a `/proc` poller, every 0.5 s: every process in the box, with CPU and memory;
  - with `AGPROF_SANDBOX_STACKS`, py-spy on the agent's Python processes.

  Nothing is sent from inside the box. Every 30 s, and once before `stop`, the OpenEnv server runs one more exec that prints what's new, and parses it on its own threads. Setup and verifier execs get nothing, and the image, the commands and their output stay as they were ([Inside the box: the kit](SANDBOX.md#inside-the-box-the-kit)).
- **`agprof build`** joins rollouts to trials, puts each box's stamps on the host clock ([Clocks](SANDBOX.md#clocks)), and writes the sandbox tables into the bundle. **`agprof view`** draws them.

## How to run it

[examples/harbor_sandbox/run.sh](../examples/harbor_sandbox/run.sh) does all of this on one GPU. By hand:

**0. Install.** The profiler goes in every environment that runs one of the three processes:

- the training environment (TRL, vLLM): `uv pip install "trl-asyncgrpo-profile[capture,flames] @ git+https://github.com/AmineDiro/trl-asyncgrpo-profiler"`;
- the environment that runs `openenv harbor serve`, if it's another one: the same line. `flames` brings py-spy, which the server's own stacks and the stacks inside the boxes need;
- on the host, for stacks inside Apptainer boxes: `nsenter` (util-linux), since py-spy enters each box's namespaces through it.

Checked on: TRL main at `bcd020cab`, vLLM 0.33.0, torch 2.14.0+cu130, transformers 5.25.1, Harbor 0.25.0, OpenEnv 0.15.0 (`harbor_env` from its v0.15.0 tag), the versions TRL's `examples/async_grpo_harbor/README.md` installs (older TRL checkouts pinned `openenv[harbor]==0.7.0`, which was not checked). With other versions a hook can fail to attach; `agprof check` lists every hook that didn't.

**1. Pick one capture directory**, as an absolute path, and give the same path to every process:

```bash
OUT=$PWD/profiles/my-run
```

Use a fresh one each run: a trainer pointed at a directory that already holds a run's capture writes into `$OUT.1`, away from the server's records.

**2. Start vLLM, then the OpenEnv server, then the trainer.** The server probes the engine when it starts, and the trainer opens its sessions on the server and syncs its weights to vLLM, so each needs the one before it to be up (wait for `/health`). The commands below are the ones `run.sh` runs, with Qwen/Qwen3-1.7B and LoRA r8:

```bash
# vLLM: a bare `agprof exec --` only lets py-spy attach to it, for its CPU stacks
VLLM_SERVER_DEV_MODE=1 VLLM_ALLOW_RUNTIME_LORA_UPDATING=1 agprof exec -- vllm serve Qwen/Qwen3-1.7B \
    --host 127.0.0.1 --port 8000 --gpu-memory-utilization 0.35 --max-model-len 12288 \
    --enable-auto-tool-choice --tool-call-parser hermes --reasoning-parser qwen3 \
    --default-chat-template-kwargs '{"enable_thinking": false}' \
    --logprobs-mode processed_logprobs --return-tokens-as-token-ids \
    --enable-lora --max-lora-rank 8 --max-loras 6

# the OpenEnv server: records its sandboxes, trials and model calls into $OUT/ext/
MAX_CONCURRENT_ENVS=5 agprof exec --out "$OUT" -- openenv harbor serve --dataset path/to/harbor/tasks \
    --llm-url http://127.0.0.1:8000 --model Qwen/Qwen3-1.7B \
    --host 127.0.0.1 --port 8200 --capture-port 8300 --expose direct --no-rollouts --no-run-history

# the trainer: TRL's example, unchanged; its train() runs inside profile(trainer, $OUT)
agprof exec --out "$OUT" --pyspy-steps 2:4 --meta example=async_grpo_harbor -- \
    python examples/async_grpo_harbor/async_grpo_harbor.py --server http://127.0.0.1:8200 \
    --vllm-url http://127.0.0.1:8000 --model Qwen/Qwen3-1.7B --split path/to/harbor/tasks \
    --harness mini-swe-agent --sandbox singularity --n-tasks 3 --lora-r 8 --learning-rate 1e-5 \
    --max-concurrent-rollouts 4 --num-generations 4 --max-steps 3 --max-staleness 4 --agent-step-limit 8
```

- `MAX_CONCURRENT_ENVS` is the trainer's `--max-concurrent-rollouts` plus one: the client keeps one extra session open for metadata.
- `--expose direct` serves the capture proxy on the host, which local boxes (Apptainer, Podman, Docker) reach. Boxes that run elsewhere (HF Sandboxes) need `--expose gradio`, a route they can reach.
- The trainer picks the backend. TRL's example defaults to `--sandbox e2b`, so set it: `singularity` (Apptainer), `docker`, `hf-sandbox`, ...
- `--pyspy-steps` (CPU stacks over those optimizer steps) and `--meta` are optional. In your own script, `with profile(trainer, OUT): trainer.train()` does the same as the prefix ([HOOKS.md](HOOKS.md)).

**3. Optional: stacks inside the boxes.** `AGPROF_SANDBOX_STACKS=1` in the OpenEnv server's environment samples the agent's Python processes in every box at 10 Hz. That's the recommended setting; `N` samples one box in N. The other settings (pull period, rate, command text) are in [Settings](SANDBOX.md#settings).

```bash
AGPROF_SANDBOX_STACKS=1 MAX_CONCURRENT_ENVS=5 agprof exec --out "$OUT" -- openenv harbor serve ...
```

**4. Stop the server, then build and look.** The trainer builds a bundle when `train()` returns, while the server may still be writing. Stop the server with Ctrl-C or `kill -INT` and wait for it to exit: it writes its last records then. `kill -9` loses them, and boxes still running show as open. Then rebuild:

```bash
agprof build "$OUT"                     # $OUT.agprof
agprof check "$OUT.agprof"              # what was captured, hooks that didn't attach, stacks cost, slow start, OpenEnv server lines
agprof sandbox "$OUT"                   # text: the trials, then the first one's phases, calls and commands
agprof view "$OUT.agprof"               # the viewer on http://127.0.0.1:8123/
```

On a remote machine `agprof view` prints the tunnel to open from your own machine, `ssh -N -L 8123:127.0.0.1:8123 <you>@<host>`, then the URL. A directory with only OpenEnv server records (no trainer) builds and opens too.

**Several OpenEnv servers, or servers on other hosts.** Start every server under `agprof exec --out` with the same directory as the trainer, on a filesystem every host sees. Each server writes its own log, and the builder joins them on wall-clock time, so keep the hosts' clocks in sync (chrony). Spreading rollouts over several servers is the client's job: stock `harbor_env` takes one `--server`, so see upstream OpenEnv for that. Details in [The OpenEnv server](SANDBOX.md#the-openenv-server).

**HF Sandboxes.** The trainer passes `--sandbox hf-sandbox`, and the server needs a route the boxes can reach for its capture proxy (`--expose gradio`). Harbor's upload untar fails on HF Sandboxes without a patch: see TRL's `examples/async_grpo_harbor/README.md`. Stacks there upload an 8 MB py-spy binary into each sampled box.

## What you see

**Timeline.** Three lanes come from sandbox profiling:

- **TRL rollout worker event loop**: red where the rollout worker's loop was blocked. With Harbor in the rollout child, sandbox calls run on this loop, so their stalls land here.
- **OpenEnv server event loop**: the server's stalls (red, darker the longer) and its loop thread's CPU (a black line, up to one core). With several servers it is one collapsed row that opens to one row per server.
- **sandboxes**: how many boxes are alive, stacked by state (starting, busy, idle, stopping), with the `MAX_CONCURRENT_ENVS` cap as a dashed line when it was set. A click lists the rollouts alive at that moment.

**Drilldown → Sandboxes.** Two tabs:

- **All rollouts**: where sandbox time goes (one bar: start, agent install, agent run, verifier, stop and the time outside them, per rollout on average), the slowest commands and failed exit codes, and one row per rollout, sortable, with cells at or above p90 shaded. Findings appear when start or install is slow, or when stacks cost shows.
- **One rollout**: a one-sentence headline that adds up the rollout (start + agent install + agent run + ...), the agent run on one lane (model calls, tool commands, the agent's own time), the run turn by turn, and the waterfall of every host call, command and process. With stacks, a click on any of them shows its flame.

**Drilldown → OpenEnv servers.** One table row per server (sandbox cap, trials, model calls, loop busy share, stalls). A server's view has its stalls, the 12 longest, and its event-loop thread's CPU stacks, with time spent waiting for I/O folded into one "event loop idle" block.

Every part of these views is described in [What the viewer shows](SANDBOX.md#what-the-viewer-shows). What each sandbox could be recorded at (full, no-cgroup, host calls only, ...) is in [Levels](SANDBOX.md#levels).

## Costs

| What | Cost |
|---|---|
| bash hook | about +0.3 ms per `bash -c` |
| Python hook | about +0.04 ms per subprocess call |
| `/proc` poller | 1.5 % of a core with 10 processes in the box, 3.6 % with 200 |
| pulls | one exec into each box every 30 s, one before `stop` |
| py-spy, per sampled process | about 4.5 ms of CPU a second at 10 Hz, plus 14 ms per start |
| stacks in every box, 10 Hz | inside the noise with 16 boxes at once on a CPU bench; -3 % rollouts/min at 96 boxes at once |
| stacks on HF Sandboxes | an 8 MB upload on each sampled box's start path (bounded to 8 s) |

How these were measured, and the warning `agprof check` prints when sampling gets expensive, are in [Costs](SANDBOX.md#costs).

## Making sandboxes fast

When a slow start or install finding shows up, check these, in order ([Making sandboxes start fast](SANDBOX.md#making-sandboxes-start-fast)):

- **Check the OpenEnv server first.** If the finding names the server's event-loop stalls, the server is the limit: open its lane and its view ([The OpenEnv server](SANDBOX.md#the-openenv-server)), and spread rollouts over several servers.
- **Bake into the image what every box redoes**: the backend's own bootstrap and the agent install.
- **Run the image from local disk.** For Apptainer, an image unpacked to node-local disk skips the FUSE helpers each `.sif` box runs.
- **Keep boxes warm.** A pool of started sandboxes takes start out of the rollout; that's a Harbor and OpenEnv feature, see upstream.

[SANDBOX_CASE_STUDY.md](SANDBOX_CASE_STUDY.md) does each step for Harbor on Apptainer with mini-swe-agent: rollout wall went from 35.7 s to 11.2 s.
