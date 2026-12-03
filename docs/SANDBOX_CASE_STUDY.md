# Sandboxes: a case study

One setup worked through with the profiler: TRL's AsyncGRPO with the OpenEnv server (`openenv harbor serve`, the process that runs the Harbor sandboxes and the capture proxy), Harbor 0.25 on local Apptainer boxes, and mini-swe-agent in each box. It covers two things: making sandboxes start fast, and how the cost of stacks inside the boxes was brought down. The general reference is [SANDBOX.md](SANDBOX.md).

GPU runs: Qwen3-1.7B with LoRA on one H100, small Harbor tasks. CPU benches: the same server and agent with a stub model in place of vLLM.

## Making sandboxes start fast

On the base task image most of a short rollout was the box getting ready: 12.1 s starting each sandbox and 11.2 s installing the agent, of a 35.7 s rollout. Neither is a pull or an image conversion; both are work Harbor redoes in every box, because `--writable-tmpfs` throws everything away between boxes:

- **Start**: Harbor's singularity `bootstrap.sh` runs `apt-get update` (on apt-based images, every time: 1.9 s here), creates `/opt/harbor-server` with `python3 -m venv --without-pip`, downloads `get-pip.py` and runs `pip install uvicorn fastapi` for its in-box exec server. It then polls the server's `/health` once a second.
- **Agent install**: `MiniSweAgent.install()` always runs: `curl` uv's installer when `uv` is missing, `uv python install 3.12`, `uv tool install --python 3.12 mini-swe-agent --with litellm --with orjson --with fastapi`, `mini-swe-agent --help`.

Both skip what the image already has: the venv when `/opt/harbor-server/bin/python3` exists, the pip install when it can `import uvicorn, fastapi`, and every install step finds its work done when uv, Python 3.12 and the same tool install are there (re-running the install line then took 0.3 s). So bake them in once. Inside a writable copy of the image (`apptainer build --sandbox`, then `apptainer exec --fakeroot --writable`), run:

```bash
export HOME=/root UV_COMPILE_BYTECODE=1        # compile the tool's .pyc at bake time
# MiniSweAgent.install()'s command, word for word, so the in-box run finds everything installed
bash -c 'set -euo pipefail; if ! command -v uv >/dev/null 2>&1; then curl -LsSf https://astral.sh/uv/install.sh | sh; fi && export PATH="$HOME/.local/bin:$PATH" && uv python install 3.12 && uv tool install --python 3.12 mini-swe-agent --with litellm --with orjson --with fastapi'
# bootstrap.sh's server venv, made as bootstrap.sh makes it
/usr/bin/python3 -m venv --without-pip /opt/harbor-server
uv pip install --python /opt/harbor-server/bin/python3 uvicorn fastapi
```

then `apptainer build` it back to a `.sif` and point the tasks' `docker_image` at it. For a faster start still, move `/etc/apt/sources.list*` out of the way in the image, so the unconditional `apt-get update` has nothing to fetch (1.87 → 0.09 s). The trade-off: a task or agent that runs `apt-get install` at run time fails on that image.

**Run it from an unpacked directory.** Each box on a mounted `.sif` runs its own `squashfuse_ll` and `fuse-overlayfs`; a directory gets a kernel overlay and no FUSE helper. Harbor takes `docker_image` as a prebuilt image only when the name ends in `.sif` (and the path exists, which a directory passes), and Apptainer runs a directory as a sandbox whatever its name. So unpack the image to node-local disk inside the job, under a name that still ends in `.sif`, and point the tasks there:

```bash
apptainer build --sandbox /local/disk/task-fast-noapt.sif task-fast-noapt.sif   # 4 s, 2.1 GB
```

Medians per rollout, same tasks:

| | base image (4 in flight) | baked, no apt sources, `.sif` (4 in flight) | the same, unpacked on local disk (32 in flight) |
|---|---|---|---|
| sandbox start | 12.1 s | 3.1 s | 1.6 s |
| agent install | 11.2 s | 2.3 s | 0.6 s |
| rollout wall | 35.7 s | 16.3 s | 11.2 s |

The unpacked directory also took the agent's `import litellm` from about 6 s to 1.2 s at 32 boxes at once, since reads no longer go through FUSE. What is left: Apptainer itself (0.35 s), the exec server importing uvicorn and fastapi (about 0.7 s), Harbor's once-a-second health poll, and about eight round trips of the install command finding its work done; Harbor has no setting to skip the install.

## Bringing down the cost of stacks

The first design sampled every Python process of a box (the in-box exec server included, for the box's whole life) in 5 s py-spy runs, and the OpenEnv server walked `/proc` for each sampled box 4 times a second. A CPU bench measured each part: 64 rollouts, 16 boxes at a time on a 16-CPU node, one variant after the other, with the job cgroup's CPU and PSI and every py-spy process's CPU read every 0.5 s. Medians over the driver's window:

| variant (every box unless said) | rollout wall p50 | busy cores | py-spy cores | OpenEnv server cores | PSI cpu some | py-spy starts | samples |
|---|---|---|---|---|---|---|---|
| stacks off (4 runs) | 15.50, 15.78, 15.53, 16.14 s | 9.6-10.1 | 0 | 0.21 | 0.3 % | 0 | 0 |
| old design, 20 Hz, 5 s runs (2 runs) | 16.69, 17.38 s | 10.9-11.1 | 0.33-0.34 | 1.40 | 1.9-2.4 % | 380-388 | 48,000 |
| (a) old, exec server and older daemons left out | 17.80 s | 10.8 | 0.21 | | 2.3 % | 189 | 16,267 |
| (b) old, 30 s runs | 16.44 s | 11.0 | 0.34 | 1.40 | 2.2 % | 182 | 50,011 |
| (c) old, 10 Hz | 16.56 s | 11.2 | 0.20 | 1.42 | 2.0 % | 386 | 23,554 |
| (d) old, no `--idle` | 16.57 s | 11.2 | 0.34 | 1.34 | 1.7 % | 379 | 24,639 |
| new design, 20 Hz | 16.09 s | 10.5 | 0.22 | 0.51 | 0.6 % | 104 | 27,617 |
| **new design, 10 Hz (the default)** | **15.34 s** | 10.5 | 0.13 | 0.51 | 0.5 % | 108 | 13,247 |
| new design, 1 in 4 | 15.71 s | 9.9 | 0.05 | 0.25 | 0.3 % | 31 | 7,044 |
| old design, 1 in 4 | 15.75 s | 10.5 | 0.09 | 0.44 | 0.5 % | 101 | 11,750 |

- The largest cost was the server's own sampler threads, not py-spy: about 1.2 cores above the unsampled server, from walking `/proc` for each box 4 times a second. Now a box is walked once a second at most, only while an agent-phase exec runs plus 2 s after, and one walk serves every box for 0.5 s.
- py-spy's CPU is per sample: 0.45 ms a sample with `--idle`, plus 14 ms per start. (b) The 5 s restarts were therefore small. (d) Dropping `--idle` halves the samples but not py-spy's CPU, since it still reads every thread; `--idle` stays, because without it the agent's time waiting on the model is missing from its flame.
- (a) The exec server was 2/3 of all samples (it waits in `select` for the box's whole life).
- (c) The rate halves py-spy's CPU.

The new design samples only processes started by an agent-phase exec, with one long-lived chrometrace py-spy per process cut into 2 s windows afterwards.

**On the GPU**, 32 rollouts in flight, the unpacked image, 5 steps:

| stacks | trials | rollout wall p50 / p90 | agent phase p50 | ready p50 | PSI some p50 / p90 / max |
|---|---|---|---|---|---|
| old, 1 in 4, 20 Hz | 172 | 10.41 / 13.10 s | 6.31 s | 2.96 s | 0.17 / 0.79 / 1.7 % |
| old, every box, 20 Hz | 180 | 12.31 / 18.07 s | 6.34 s | 3.26 s | 0.27 / 0.83 / 3.52 % |
| new, every box, 20 Hz (4 walks/s) | 205 | 11.95 / 15.72 s | 6.64 s | 3.10 s | 0.25 / 0.89 / 1.44 % |
| **new, every box, 10 Hz** | 169 | **9.88 / 13.95 s** | 6.10 s | 2.74 s | 0.03 / 0.29 / 0.49 % |

Sampling every box the old way cost +18 % rollout wall p50 (+38 % p90). The new design at 10 Hz came in at 9.88 s, with all 169 agent sandboxes holding flames of the agent process (14,692 samples, `extra/sbstacks.json` 38 KB compressed). The node was shared with other jobs and how many rollouts finish in 5 steps varies, so these numbers back the CPU bench's ranking but cannot resolve differences much under a second. Rebuilt with the current builder, the old every-box run gets the stacks-cost warning (about 1.3 cores of the server's node); the new one (0.08 cores) does not.

**At 96 sandboxes at once** (CPU bench, 480 rollouts, a 32-CPU node, the arms one after the other), the first walk of each box used to run on the server's event loop, and then one walk a second per box from its thread; a thread walking `/proc` holds the GIL as much as the loop would:

| arm | rollouts/min | rollout wall p50 / p90 | OpenEnv server loop stalls (total, max) | box stacks' frames on the loop thread |
|---|---|---|---|---|
| box stacks off | 235 | 24.8 / 27.6 s | 60.4 s, 0.85 s | none |
| box stacks on, a walk per box | 201 (-14 %) | 29.0 / 32.5 s | 78.7 s, 1.05 s | 8 % of its samples |
| box stacks on, shared walk off the loop | 229 (-3 %) | 25.0 / 29.9 s | 62.1 s, 1.01 s | 0 % |
| the same, with the server's own py-spy (100 Hz for 60 s) | 227 | 26.0 / 28.7 s | 63.5 s, 0.95 s | 0 % |

Moving the walks to threads alone gave 211 rollouts/min; the shared walk is what helped.
