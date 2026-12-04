# Harbor sandboxes, profiled

TRL's `examples/async_grpo_harbor` on one GPU, with the profiler on every part: vLLM, the OpenEnv server with one local sandbox per rollout, mini-swe-agent inside each box, and the trainer. At the end you have one bundle with the trainer, the rollout worker, vLLM, the OpenEnv server and every sandbox on one timeline. How the pieces fit is in [docs/SANDBOX_QUICKSTART.md](../../docs/SANDBOX_QUICKSTART.md).

| File | What it is |
|---|---|
| [run.sh](run.sh) | the launcher: vLLM under `agprof exec --`, the OpenEnv server and TRL's `async_grpo_harbor.py` each under `agprof exec --out $OUT --`; after training it stops the server and runs `agprof build`, `check` and `sandbox` |
| [dataset/](dataset/) | three tiny Harbor tasks with partial credit (write a file, count lines), so a small model gets mixed rewards from the first step |

The defaults follow a run that worked on one 80 GB H100: Qwen3-1.7B with LoRA r8, vLLM at 35 % of the GPU, 4 rollouts in flight, 3 steps. Without the profiler it took about 18 minutes, 2.5 to 4 of them for vLLM to start. `run.sh` itself, as committed, ran on one H100 on 2026-12-03 with `MAX_STEPS=4 CONCURRENCY=8 VLLM_MEM=0.5 PYSPY_STEPS=2:4 AGPROF_SANDBOX_STACKS=1` and the task image unpacked to node-local disk: about 8 minutes from start to bundle, 4 steps, 330 sandboxes, one capture directory.

## Prerequisites

- One GPU for vLLM and the trainer, and CPUs for the sandboxes (the run above had 4 in flight).
- A TRL checkout with `examples/async_grpo_harbor`, and the environment its README sets up: TRL, vLLM, peft, OpenEnv with `openenv[harbor]` and its `envs/` directory on `PYTHONPATH` (the wheel lacks `harbor_env`). The profiler's hooks were checked against Harbor 0.25.0 and OpenEnv 0.15.0.
- The profiler in the same environment: `uv pip install "trl-asyncgrpo-profile[capture,flames] @ git+https://github.com/AmineDiro/trl-asyncgrpo-profiler"`. The `flames` extra brings py-spy, needed for CPU stacks.
- Apptainer (`singularity` on `PATH`, as Harbor calls it) or Docker, for the sandboxes.
- A task image: bash, and curl for the agent install. A prebuilt `.sif` path or an image name Harbor can pull. Pre-baking the agent into it makes every rollout faster ([SANDBOX_CASE_STUDY.md](../../docs/SANDBOX_CASE_STUDY.md) does it for this setup).

## Run

```bash
cd examples/harbor_sandbox
TRL_SRC=/path/to/trl TASK_IMAGE=/path/to/task-image.sif ./run.sh
```

With CPU stacks of the trainer, vLLM and the OpenEnv server over steps 2 and 3, and of the agent in every sandbox:

```bash
TRL_SRC=/path/to/trl TASK_IMAGE=/path/to/task-image.sif PYSPY_STEPS=2:4 AGPROF_SANDBOX_STACKS=1 OUT=profiles/harbor-stacks ./run.sh
```

Docker instead of Apptainer: `SANDBOX=docker TASK_IMAGE=<image name>`. Your own tasks: `DATASET=/path/to/harbor/tasks` (then `TASK_IMAGE` is not used). The other settings (model, steps, concurrency, ports) are at the top of `run.sh`. Every run needs a fresh `OUT`; `run.sh` refuses one that exists.

Logs land next to the capture: `profiles/harbor-run-logs/` has `vllm.log`, `harbor.log`, `train.log` and Harbor's trial files. If the boxes can't resolve DNS during the agent install, bind the host's resolver in (`APPTAINER_BIND=/etc/resolv.conf` for Apptainer).

## Look

```bash
agprof view profiles/harbor-run.agprof
```

Over SSH it prints the `ssh -N -L 8123:127.0.0.1:8123 ...` line to open on your own machine. Then:

- the timeline's **sandboxes** and **OpenEnv server event loop** lanes: how many boxes are up and what they're doing, and whether the server's loop stalls ([the lanes](../../docs/GUIDE.md#the-lanes));
- **Drilldown → Sandboxes → All rollouts**: where each rollout's wall goes (start, agent install, agent run, verifier), and **One rollout**: one rollout turn by turn, each model call and tool command at its place;
- **Drilldown → OpenEnv server**: **Event loop stalls**, what blocked the server's loop, how long and how often, and with `PYSPY_STEPS` **Event loop flame** ([GUIDE.md](../../docs/GUIDE.md#rollout-worker)).

`agprof sandbox profiles/harbor-run` prints the same trials as text.

## Slurm

`run.sh` runs as is inside a one-GPU job; the commented `#SBATCH` lines at its top are a starting point. The capture directory has to be on a disk the job can write; copy it out before node-local disk is cleaned.
