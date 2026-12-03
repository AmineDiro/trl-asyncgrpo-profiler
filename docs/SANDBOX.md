# Sandboxes

What a rollout's sandbox does: when it was asked for, came up, ran each command, was torn down, and the model calls the agent made from inside it (the host floor); and, when the in-box kit runs, what happened inside: each command the agent ran, the processes it spawned, and where the agent's time went between model calls.

## Use

TRL with OpenEnv's `harbor_env` server (`examples/async_grpo_harbor`): start the server under `agprof exec` with the same directory `profile()` writes to.

```bash
agprof exec --out profiles/my-run -- openenv harbor serve --dataset D --port 8200 --capture-port 8300 --sandbox singularity
```

Harbor used inside the rollout child (an `environment_factory` that builds Harbor trials): nothing to add, the `sandbox` layer is on with `profile()`.

Then `agprof build profiles/my-run` as usual (a directory with only the server's records builds too: an env server profiled on its own opens in the viewer like any run), and:

```bash
agprof sandbox profiles/my-run          # the trials, then the first one: phases, every call with wall and exit code, model calls, commands inside
agprof sandbox profiles/my-run 1a2b     # one trial, by hash prefix or number
agprof view profiles/my-run.agprof      # Drilldown -> Sandboxes: All rollouts and one rollout; the timeline's "sandboxes" lane
```

## What the viewer shows

Everything below sits in the drilldown's **Sandboxes** section (next to Trainer, Rollout worker and vLLM in its component picker), with two tabs, **All rollouts** and **One rollout**, plus one lane on the timeline. Clicking the sandboxes lane, a row of Tools → Slowest rollouts, Tools → One rollout's "Open rollout N in Sandboxes", or a row of the long, open and failed commands opens that section; a rollout's "Show on the timeline" goes back to the timeline with the rollout pinned. A capture with no trainer (an env server profiled on its own) opens with the drilldown on that section. Nothing is drawn for data that was not captured: a sandbox without the in-box kit has no command rows, not empty ones, and its note says why.

**One rollout.** The rollout's lanes as before (its model calls are the generation lane), then, per sandbox it used:

- a note: the sandbox number, backend, its level and why not more, how many commands and processes were seen inside, and its clock: "same clock as the host", "sandbox clock aligned to ±6 ms from 14 pulls", or "durations only".
- a sandbox lane: every host call to the sandbox (start, setup execs and uploads, the agent run, download, grade, stop), coloured by phase. Starting is hatched; the time a start waited for a start slot before it began is drawn as waiting (hatched red). A sandbox with no stop recorded has a dashed red outline to the end.
- one row per command run inside, indented under the command that started it: the agent-run bash at the top (named after the agent process it holds, drawn faint), the agent's tool calls under it, and any bash a tool call started under that. A command that exited with a code other than 0 has a red edge and its code in the label. Its hover card gives wall time, exit code, CPU, which hook saw it, and the clock bound. A command only the bash hook saw (an agent that runs its tools with `bash -c` itself, not through Python) has no exit code, and its end is known to within one poller tick (`t1` last seen running, `t1_hi` seen gone). Where walls are added up or compared (the Programs table's walls, the ▲ slower-than-usual flag, the turn-by-turn view's command bars, the agent's own time) such a command counts the middle of that tick.
- under each command, its processes (up to 6 per command): hatched for the time off CPU with the share on CPU solid (the poller knows a process's CPU total, not when it was spent), and a fuzzy end when the poller only knows the process was gone by the next tick. Processes that belong to no command (setup, the grader, the kit's own poller) are listed after the commands.
- the list under the chart gets the commands too, with exit code and CPU.
- with stacks on for this sandbox: a flame of the stacks of its Python processes (each under its process: the agent and its Python tools), and a click on a command row redraws it as the flame of that command and the commands under it. The note says "stacks: 3,200 samples at 20 Hz", or "stacks off:" and why.

It answers: what did the agent run, in what order, which call failed, which one took the time, and was it on CPU or waiting; with stacks, which functions the agent and its Python tools spent that time in.

**Tools → Overview**, after the rollout time bar:

- *Sandboxes*: how many, the levels they reached and, grouped, why not more.
- *Becoming ready*: a histogram of asked → ready for the agent (AGENT_START), cold starts (the first start of an image hash in the run) and warm ones in two colours, with p50, p90 and max. Below it, for the fastest half, the p50-p90 band and the slowest tenth: the mean time per sandbox waiting for a start slot, starting (split into "box process starting" and "bootstrap until it answered" when the box's PID 1 start time is known), setup, and setup done → agent start. Then a table per image: starts, cold, p50, p90, failures. It answers: how long does a rollout wait for its sandbox, and is it the queue, the image, the boot or the agent install.
- *Sandbox time*: the wall time of the rollouts that had a sandbox, split into waiting for a start slot, starting, setup, the agent run (model calls / tool calls / agent on CPU / other), download, grade, teardown, and outside the sandbox. It answers: what share of a rollout is the sandbox, and which part.
- *Commands*: every command run inside, by program: calls, failures (`–` when none of them has a known exit code), wall p50 and p90, total, and CPU share (on-CPU over wall). It answers: which tools are slow, which fail, which are compute and which wait.
- *Agent between model calls*: inside the agent run, the time with no model call in flight, split into tool calls, the agent process on CPU with no tool running, and the rest. It answers: when the model is not generating, is the agent running tools, thinking on CPU, or idle.
- *Left running*: sandboxes with no stop recorded when the capture ended, their age, rollout and last inside record; else "0 sandboxes alive".

**Timeline.** A "sandboxes" lane: how many sandboxes are alive, stacked by state (busy while a call runs in them, idle while up with none, starting hatched, stopping). Counted exactly from the sandboxes and their calls, so a capture without telemetry has it too. A dashed line at `MAX_CONCURRENT_ENVS`, and the starting band's part spent waiting for a start slot hatched red, appear only when the env server had `MAX_CONCURRENT_ENVS` or `OPENENV_HARBOR_MAX_SANDBOX_STARTS` set; without one the label says "no cap set". It answers: how many sandboxes run at once, are they busy or sitting idle, and do starts pile up against the cap.

## Stacks

Opt-in: `AGPROF_SANDBOX_STACKS=N` in the env server's environment samples one agent sandbox in N (by its number; verifier boxes never). Only the agent's Python processes are sampled: those started while an agent-phase exec runs (the agent and the Python tools it starts) that have lived at least 1 s, at most 4 at once per box. The box's exec server, other long-lived daemons, setup's processes (the agent install) and the verifier's are never sampled. Each sampled process gets one long-lived py-spy (`--idle --nonblocking --format chrometrace`, 10 Hz) that runs until the process exits, until `stop`, or for `AGPROF_SANDBOX_PULL_S` seconds (default 30), after which a new one starts. chrometrace stamps every stack change, so the samples are cut afterwards into windows of `AGPROF_SANDBOX_STACKS_CHUNK_S` seconds (default 2), one `istk` record each, with the process's ancestry (box pids) that ties it to the command it ran under. py-spy writes its file when its process exits, so a box that dies keeps what was sampled up to then. On the host, at most 64 py-spy processes run at once over all sandboxes of one env server (`MAX_PYSPY`); a process left out for that is counted in `capped`. `AGPROF_SANDBOX_STACKS_RATE` changes the rate. The py-spy binary is `AGPROF_PYSPY`, else `py-spy` on `PATH`, else the one next to the env server's Python (the `py-spy` wheel).

| Runtime | Who runs py-spy | How | Tested |
|---|---|---|---|
| Podman rootless (crun) | the env server, from the host | the box's processes are found by its pid namespace (the kit's install exec reports `pidns`); host pid → box pid from `/proc/<pid>/status` `NSpid` | real container on hopper-cpu (`tests/stacks_real.sbatch`), and a box in its own user and pid namespaces (`unshare -Urpmf`, `tests/test_sandbox_stacks.py`) |
| Apptainer (`--fakeroot --pid`) | the env server, from the host | same; the box's root is a FUSE mount the host cannot read, so py-spy runs as `nsenter -U --preserve-credentials -t <pid> py-spy ...` | real box on hopper-cpu (`tests/stacks_real.sbatch`) |
| HF Sandboxes, dedicated | the box itself, as root | the static py-spy binary (8 MB) goes in with the environment's `upload_file`; a small `sh` sampler starts with `exec` and writes one file per py-spy run that an exec of the same script brings back every `AGPROF_SANDBOX_PULL_S` seconds (default 30) and once at `stop` (bounded to 3 s). The whole start (sampler script, upload, start exec) is bounded to 8 s; a slower upload turns stacks off for that sandbox. The agent phase reaches the sampler as a marker file, written by an exec that runs beside the agent's and that nothing waits for, so a process started up to 2 s before the marker landed still counts. The sampler also stops when the kit's final pull runs, so one left behind by a timed-out start does not outlive the trial | real HF Sandboxes (dedicated, `cpu-basic`, `python:3.12`, 4 sandboxes on 2026-12-03: on in all 4, 19 chunks, 1,732 samples, start with the 8 MB upload 50-100 ms), and a local stand-in (a namespaced box, root inside, ptrace allowed, that calls itself `hf-sandbox`). The sampler and everything it runs (a `sleep 1` a second, a subshell and a py-spy per sampled process) are the profiler's: the builder folds them into the sampler's own process row, as the poller's are |
| HF Sandboxes, pooled | nobody | py-spy cannot attach there (only `py-spy record -- cmd`, which would rewrite the agent's command), and the agent runs as uid 20000; Harbor does not run on pools, and the sampler turns itself off when it is not root | |

A non-Python agent (pi is Node) is never sampled, and its Python tools and the in-box exec server still are; the sandbox's note, the agent run's flame and `agprof sandbox` then say "the agent (pi) is not a Python process: no stacks of it". Every failure turns stacks off for that sandbox with one phrase in its note, never an error: `no py-spy binary`, `ptrace denied`, `nsenter missing`, `not root inside`, `in-box kit not installed`, `the sandbox's processes are not visible from the host`, `the sandbox shares the env server's pid namespace`, `py-spy does not run in the sandbox`, `upload or start timed out`. The host sampler stops at once at `stop` (SIGINT makes py-spy write what it has; its thread writes the last chunks within ~3 s); the HF sampler does one pull, at the same time as the kit's final pull, so `stop` waits at most 3 s for both. Samplers and pullers still running when the profile ends (`restore`) are stopped then, and a puller gives up after 3 failed pulls in a row.

What py-spy records: function names, file names shortened to the module path or base name (its default) and line numbers; the builder cuts any path left to the module path or base name. No local variables (that needs `py-spy dump --locals`), no arguments, no command lines, no environment. A file's base name can still say something about the task (`solve_parser.py`): bundles with stacks show the agent's and its tools' own file names.

Measured on hopper-cpu (`tests/stacks.sbatch`, jobs 580332 and 580347; a box in its own namespaces sampled from the host): a CPU-bound loop's rate moved by -0.1 % and +0.5 % at 20 Hz and by -0.6 % and +1.1 % at 100 Hz, inside the 0.1-0.8 % two unsampled runs differ by, so no slowdown is measurable; py-spy itself used 0.5 % of a core per sampled process at 20 Hz and 2 % at 100 Hz. An agent-like process sampled for 300 s (model calls over HTTP, parsing stdlib files between calls, Python and shell tools; 75 chunks, 15,555 samples, 103 KB of raw py-spy files) added 2.7 KB compressed to the bundle (`extra/sbstacks.json`: 442 rows, 57 stacks, 58 frames). A real agent has more distinct frames (mini-swe-agent with litellm and httpx: hundreds), which is what grows; the target is 60 KB compressed per sampled rollout.

## Cost of stacks

Recommended: `AGPROF_SANDBOX_STACKS=1` (every agent sandbox) at the default 10 Hz. On the real GPU run below it costs nothing that shows in rollout timings. Stacks stay opt-in: on HF Sandboxes each sampled box uploads the 8 MB py-spy binary on its start path (bounded to 8 s), and the cost was measured on local Apptainer boxes only.

**Where the cost came from.** The first design sampled every Python process of a box (the in-box exec server included, for the box's whole life) in 5 s py-spy runs, and the env server walked `/proc` for each sampled box 4 times a second. A bench on hopper-cpu measured each part separately: the CPU demo (`openenv harbor serve`, mini-swe-agent, the stub model, local Apptainer boxes from the unpacked noapt image), 64 rollouts, 16 boxes at a time, 16 CPUs, one variant after the other on one node, with the job cgroup's CPU and PSI and every py-spy process's CPU read every 0.5 s (`agprof-sandbox/lite/bench.sbatch`, jobs 585135 and 585280). The medians are over the driver's window:

| variant (every box unless said) | rollout wall p50 | busy cores | py-spy cores | env server cores | PSI cpu some | py-spy starts | samples |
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

What this says, part by part:

- The largest cost was the env server's own sampler threads, not py-spy: about 1.2 cores above the unsampled server, from walking `/proc` (and reading every entry's pid namespace) for each box 4 times a second. Now a box is walked once a second at most, and only while an agent-phase exec runs plus 2 s after.
- py-spy's CPU is per sample: 0.45 ms a sample with `--idle` (about 4.5 ms a second per process at 10 Hz), plus 14 ms per py-spy start (attach, symbol load, through `nsenter`). (b) The 5 s restarts were therefore small (about 0.05 cores at 16 boxes). (d) Dropping `--idle` halves the samples but not py-spy's CPU, since it still reads every thread. `--idle` stays: without it a waiting thread has no samples, so the agent's time waiting on the model is missing from its flame and chrometrace's stamps can no longer place samples in time.
- (a) The exec server was 2/3 of all samples (it waits in `select` for the box's whole life). On the GPU run with the old design, 62,069 of 83,715 samples were not the agent's.
- (c) The rate halves py-spy's CPU.

**The new design** (`capture/sandbox_stacks.py`): only processes started by an agent-phase exec, one long-lived chrometrace py-spy per process cut into 2 s windows afterwards, and at most one `/proc` walk a second per box during the agent window. At 10 Hz that is inside the noise of the unsampled runs on this bench.

**On the GPU** (hopper-dev, one H100, 48 CPUs; Qwen3-1.7B with LoRA, `demo/run_gpu.sbatch` with `CONCURRENCY=32 VLLM_MEM=0.62 MAX_STEPS=5 PROFILE=1 PYSPY_STEPS=2:3`, the unpacked noapt image through `fast/tasks/easy-noapt-dir`). Harbor's own trial times; trainer wall from its first log line to step 5; cgroup CPU and PSI every 5 s:

| run | stacks | trials | rollout wall p50 / p90 | agent phase p50 | ready p50 | trainer wall | step 1 → 5 | PSI some p50 / p90 / max |
|---|---|---|---|---|---|---|---|---|
| 584437 `gpu-full` | old, 1 in 4, 20 Hz (+ kernels at steps 3:4) | 172 | 10.41 / 13.10 s | 6.31 s | 2.96 s | 181.4 s | 67.6 s | 0.17 / 0.79 / 1.7 % |
| 584692 `gpu-full-stacks` | old, every box, 20 Hz, **base image** | 167 | 51.54 / 56.47 s | 14.41 s | 33.5 s | 469.5 s | 223.0 s | 1.75 / 23.27 / 29.14 % |
| 585331 `gpu-full-stacks-old-noapt` | old, every box, 20 Hz | 180 | 12.31 / 18.07 s | 6.34 s | 3.26 s | 183.9 s | 61.8 s | 0.27 / 0.83 / 3.52 % |
| 585205 `gpu-full-stacks-lite-v1` | new, every box, 20 Hz (4 walks/s) | 205 | 11.95 / 15.72 s | 6.64 s | 3.10 s | 192.8 s | 87.7 s | 0.25 / 0.89 / 1.44 % |
| 585466 `gpu-full-stacks-lite` | **new, every box, 10 Hz** | 169 | **9.88 / 13.95 s** | 6.10 s | 2.74 s | 161.5 s | 53.1 s | 0.03 / 0.29 / 0.49 % |

Job 584692 is not a measure of stacks. It ran with the default `SPLIT_DIR` (`demo/tasks/easy`, the base SIF), so every box ran `apt-get update` and the pip bootstrap of Harbor's exec server, and agent install was not baked in. That is the 11-25 s start and install it showed. With the same unpacked image as 584437 (585331), sampling every box the old way cost +18 % rollout wall p50 (+38 % p90). The new design at 10 Hz came in at 9.88 s, -5 % against 584437 sampling one box in four, with all 169 agent sandboxes holding flames of the agent process (14,692 samples, 85 per sandbox p50, `extra/sbstacks.json` 38 KB compressed). No stacks-off GPU run was made: the node is shared with other users' jobs, and how many rollouts finish in 5 steps varies (169 to 205 here). The GPU numbers back the CPU bench's ranking but cannot resolve differences much under a second.

**Choosing N and the rate.** Use N=1 at 10 Hz. Raise the rate to 20 Hz only for a few sandboxes (N=4 or more): with every box sampled it cost +2.5 % rollout wall on the CPU bench (16 boxes), and the windows are 2 s anyway. Each sampled agent process costs about 4.5 ms of CPU a second at 10 Hz, plus 14 ms once; 32 at once is about 0.15 cores, plus the env server's walks (about 0.3 cores at 16 boxes). Python tools that live under 1 s are never sampled. In the GPU run, none of the `python3` tool calls was sampled.

**The warning.** The builder computes `meta.summary.sandbox.stacks_cost` from what the bundle already has: the most sampled sandboxes alive at once (their up → stop overlap), py-spy runs (`runs` from `sbstk`, or the chunk count in captures from before long-lived runs) and samples. Sampling's CPU on the env server's node is estimated as runs × 14 ms + samples × 0.45 ms, plus, for old captures, 0.075 cores per sampled box alive (their `/proc` walks). With 1 sandbox in N > 1, it also compares the sampled sandboxes' agent phase p50 with the unsampled ones'. `agprof check` (a `WARNING` line) and the viewer (All rollouts) show the warning when 8 or more sampled sandboxes were alive at once and the estimate is 0.5 cores or more, or the sampled agent phase was 5 % slower. Rebuilt with this builder, 584692 reads "stacks sampled in 190 sandboxes at 20 Hz with up to 32 sampled at once: sampling used about 1.4 cores of the env server's node while they ran (1,575 py-spy runs, 255,096 samples); rollout timings include that load". 585331 reads the same with 1.3 cores. The new-design run (0.08 cores) and 584437 get no warning.

## Levels

Each sandbox reaches one level, shown in its note, in `agprof sandbox` and in `extra/sandboxes.json` (`level`, `why`):

| Level | What is known | Why not more (examples) |
|---|---|---|
| `full` | host calls, commands, processes, cgroup counters, on an aligned clock | |
| `no-cgroup` | the same without per-sandbox CPU and memory counters | the sandbox has no cgroup of its own (Apptainer, Podman on Slurm) |
| `durations` | commands and processes with true lengths; where they sit in time is a guess | no clock bracket from the sandbox, or the sandbox clock jumped (its pull brackets do not meet) |
| `partial`, `lost` | inside records up to a point | the reason the kit gave |
| `host` | host calls only | the in-box kit could not be installed (the reason: no writable directory, the install exec failed or timed out) |
| `open` | what was recorded until the capture ended | no stop recorded; with inside records, "up to the last pull" |

## Clocks

Every inside stamp is on the sandbox's own clock. Each pull (and the install exec) prints the sandbox clock between the host's send and receive, which bounds the offset: `inside - t1 <= offset <= inside + res - t0`, where `res` (`in_res`) is the resolution of that reading: 1 µs, or 1 s where `date` has no `%N` (busybox, which prints it as is or, in recent Alpine, as nothing), whose whole seconds truncate. There the poller's first line finds the moment the second turns (within ~30 ms, before its first tick, so up to 1.2 s after the install), and the reader applies that line before any stamp of the same pull, so the `u<uptime>` stamps of bash < 5.0 are read through it. The builder intersects every bracket of a sandbox (`clock_bounds`):

- a local backend (Apptainer, Podman, Docker, any backend not in `REMOTE_BACKENDS`) whose brackets contain 0, or that has none: `clk = "host"`, the same clock, nothing shifted.
- a remote backend (`hf-sandbox`, `e2b`, `daytona`, `modal`, ...) or a local one whose brackets exclude 0: `clk = "sb"`, stamps shifted by the midpoint, `unc` = half the width (a few ms at 10 ms round trips).
- brackets that do not meet, or a remote backend with none: `clk = "dur"`, `unc = -1`. Lengths are true; positions are anchored so the first inside stamp sits where the sandbox came up, and the viewer draws such commands with a dashed outline.

No subtraction mixes clocks: a command's wall time is the difference of two stamps from the same sandbox.

## Joins

- TRL rollout → trial: the trial name OpenEnv returned (`ext.trial`), cross-checked with the session hash.
- A TRL rollout whose result was lost (`ext.trial` is null, `err: "transport"`): paired with the one trial no rollout claimed whose window overlaps it, when that rollout has exactly one such trial and that trial exactly one such rollout (`join: "time"`). With zero or several candidates both stay unjoined; the trial gets a rollout row of its own (`join: null`) and counts in `trials_without_rollout`.
- Inside record → sandbox: the pull that read it. Command → its parent command: the command whose pid is the record's `ppid`, or the nearest ancestor that is a command, walking the poller's process tree (`pid` → `ppid`) and matching on time (pids are reused). Process → its command: the same walk, starting at the process itself.
- Command → host exec: `x`, the place of the host call in its sandbox's calls by start time, also set on that call's attributes in `extra/tools.json` (`a.sb`, `a.x`).
- Command naming: the first word of the command (the Python hook: the shell string's first word or `argv[0]`'s base name; the bash hook: `$BASH_EXECUTION_STRING`'s first word). When that is `cd`, `export`, `set`, `timeout` or `env`, the command is named after its longest child process (`cd /app && pytest` is `pytest`; the agent-run bash, `set -o pipefail; ...`, is named after the agent).

## What is recorded

| Record | Where | Fields |
|---|---|---|
| `tool` | every environment call | `name` (`start`, `stop`, `exec <program>`, `upload_dir`, ...), `tq` (asked), `t0`, `t1`, `ok`, `ro`; `a = {src: "sandbox", phase, sb, rc, in_ms}` |
| `sbx0`, `sbx` | an environment built, stopped | `sb`, `trial`, `role`, `backend`, `image` (hash); `t_ask`, `t_up`, `t_ready`, `t_down0`, `t_down1`, `ok`, `err`, `n_exec`, `in_state` |
| `tev` | every Harbor trial event | `ev`, `t`, `ro` (the trial) |
| `trial` | a trial starts | `trial`, `task` (hashes), `agent`, `keys` (hashes of the agent's env and kwarg strings, at any depth: pi's seam nests the session key in a kwarg dict), `ro` (the TRL rollout when the trial runs in the rollout child) |
| `preq` | a model call through the capture proxy | `cap` (session hash), `t0`, `t1`, `p`, `c`, `st` (HTTP status or error type); one per attempt |
| `ext` | a TRL rollout's `wait_for_completion` | `ro`, `trial`, `cap`, `ok`, `err` (`transport` when the server call failed and no trial is known), `t0`, `t1` |
| `sbsrv` | the env server's log opens | `caps`: `MAX_CONCURRENT_ENVS`, `OPENENV_HARBOR_MAX_SANDBOX_STARTS` when set; `stacks_every`: `AGPROF_SANDBOX_STACKS` (0 when off) |

Inside a sandbox (the in-box kit, read back by the puller; every time is on the sandbox's own clock, CPU in seconds, RSS in bytes):

| Record | From | Fields the builder reads |
|---|---|---|
| `sbkit` | the install exec, right after `start` | `sb`, `trial`, `t0`, `t1` (host send and receive), `ok`, `in_state`, and when it worked `in_clk` (the sandbox clock read in between) and `in_res` (its resolution), `in_pid1` (the box's PID 1 start, sandbox clock), `btime`, `pidns`, `cg_own` |
| `sbpull` | each pull exec (every 30 s, `AGPROF_SANDBOX_PULL_S`, and one before `stop`) | `sb`, `t0`, `t1` (host send and receive), `in_clk` (the sandbox clock read in between), `in_res`, `bytes`, `ok`, `final`, `rec` (poller alive), `bad` (lines dropped), `n`, `err` |
| `icmd` | the bash hook (`src: "sh"`) or the agent's Python hook (`src: "py"`) | `sb`, `pid`, `ppid`, `t0`, `t1` (null when it was still running at the final pull; then `noend`), `rc`, `u`, `s`, `name`. For bash, `rc` is null and the end comes from the poller: `t1` last seen running (its start when the poller never saw it), `t1_hi` the tick that found it gone (`t1` read at the early edge of the clock bound, `t1_hi` at the late edge plus uptime's 10 ms step, so the real end is always between them), `u`, `s` the process's own CPU as of its last tick (null when never seen) |
| `iproc` | the process poller (every 0.5 s) | `sb`, `pid`, `ppid`, `comm` (its latest name: an exec or Node's `process.title` renames it), `t0` (from the kernel's start time), `t1` (last seen alive), `t1_hi` (seen gone), `u`, `s`, `rss`, `open` (still running at the final pull) |
| `ires` | the poller, when the sandbox has its own cgroup (1 Hz) | `sb`, `t`, `cpu`, `thr` (cumulative seconds), `nthr`, `mem`, `peak`, `oom` (read, not drawn yet) |
| `sbstk` | stacks, at start and at stop | `sb`, `on`, `how` (`host`, `host-nsenter`, `inside`), `why` (when off), `rate`, `chunk_s`, `pid` (`inside`: the sampler's box pid); at stop `chunks`, `samples`, `runs` (py-spy processes started), `capped` (host: processes left out because 64 py-spy were running), `why` |
| `istk` | stacks, one per window of a py-spy run | `sb`, `pid` and `anc` (box pids of the process and its ancestors, nearest first), `t0`, `t1`, `clk` (`host`, or `sb` for the sandbox's own clock), `n` (samples), `file` (the window's stacks in py-spy's raw format, `frames count` per line, relative to the log's directory: `ext/stacks/...`) |

Phases: `start` and `teardown` are the `start` and `stop` calls; the calls in between take the phase of the trial's last event: `setup` after ENVIRONMENT_START, `agent` after AGENT_START, `download` after AGENT_END, `grade` after VERIFICATION_START. A separate verifier environment is `grade` throughout. `exec <program>` names the first command that is not setup (`set`, `cd`, `export`, an `if [ ... ]` test, an assignment): its base name only.

Privacy: trial, task and image names and session ids are 8-hex hashes; no command text, argument, output, environment or provider id is recorded.

## In the bundle

Times are seconds since the run's start (`meta.t0_unix`), on the host clock. A value that was not captured is `null`, never 0.

- `extra/tools.json`: the host calls join the tool rows; their attributes carry `sb` (run-wide sandbox number) and `x` (the call's place among its sandbox's calls).
- `extra/sandboxes.json`, one row per sandbox: `sb`, `ro`, `trial`, `role`, `backend`, `image` (hash); `t_ask`, `t_up`, `t_ready`, `t_down0`, `t_down1`, `ok`, `err`, `n_exec`; the ready split `start_wait` (start-slot wait, already included in `ask_up` and `ask_box`: do not add it to them), `ask_up`, `ask_box` and `box_healthy` (when the box's PID 1 start falls inside the start), `up_setup`, `setup_agent`; `ready_s` and `ready_at` (asked to `agent` start, else to the `first call` answered, else to `up`); `cold` (first start of its image in the run); `phase_s`; `clk`, `clk_lo`, `clk_hi`, `clk_n`; `level`, `why`; `alive_at_end`; `n_cmd`, `n_cmd_failed`, `n_proc` (null without inside records), `n_pull`, `t_last_pull`.
- `extra/sbcmds.json`, one row per command inside, columns `sb`, `ro`, `x`, `pid`, `ppid`, `parent` (row index of the command that started it), `depth`, `t0`, `t1`, `t1_hi` (bash-only commands: seen gone; their `t1` is last seen running), `unc` (clock bound in seconds; 0 same clock; -1 durations only), `rc` (null for bash-only commands), `u`, `s` (CPU in seconds, of the command and everything under it: for a `py` row the `RUSAGE_CHILDREN` delta of the call that reaped it; for a bash-only row its own process, the processes it ran and the commands under it, as of the poller's last tick), `name`, `src`, `open` (still running at the final pull), `run` (the agent-run command that holds the agent process).
- `extra/sbprocs.json`, the 64 longest processes per sandbox: `sb`, `ro`, `cmd` (row index in `sbcmds`, or null), `pid`, `ppid`, `comm`, `t0`, `t1`, `t1_hi`, `unc`, `u`, `s`, `rss`, `open`, `agent`; the rest under `folded`: `sb`, `ro`, `comm`, `count`, `wall`, `cpu`.
- `extra/sbstacks.json`, one row per (chunk, stack): `sb`, `ro`, `pid` (box pid), `t0`, `t1` (the chunk), `cmd` (row in `sbcmds` it ran under, or null), `stack` (index into `stacks`), `n` (samples); `stacks`: lists of frame indices, root first; `frames`: frame names, run-wide. `sandboxes.json` gains `stk` (true: sampled, false: off, null: not asked), `stk_how`, `stk_why`, `stk_n` (samples in the bundle), `stk_rate`, `stk_skip` (the agent's `comm` when stacks were on, the agent lived past 1 s and py-spy has no sample of it: a non-Python agent such as pi, which is Node; else null), `stk_miss` (true when the same holds for a Python agent: py-spy did not sample it).
- `extra/rollouts.json` gains `sb`, `sb_s` (seconds by phase), `trial`, `join` (`trial`, `same process`, `time`, or null) and `agent_split`: inside the agent-run exec, `window`, `between` (no model call in flight), `calls`, and with inside records `tools`, `agent_cpu`, `other`, `n_tools` (`approx: true` on a durations-only sandbox, where tool time is the sum of the calls' lengths).
- Model calls become the rollout's requests (its generation lane).
- Series `sandbox/{starting,idle,busy,stopping,waiting}` on the telemetry grid when there is one; `sandbox/cap` and `sandbox/start_cap` only when the env server had `MAX_CONCURRENT_ENVS` or `OPENENV_HARBOR_MAX_SANDBOX_STARTS` set. The viewer's lane counts from the table instead, so it needs no telemetry.
- `meta.summary.sandbox`: trials, sandboxes, joins (`rollouts_joined_by_time`, `trials_without_rollout`), model calls, levels, clocks, `commands`, `commands_failed`, `processes`, ready p50/p90/max, `alive_at_end`, caps, `stacks` (sampled sandboxes and samples), `stacks_every` (`AGPROF_SANDBOX_STACKS`: 1 sandbox in N, 0 off, null when the capture predates it), `stacks_cost` (`peak` sampled sandboxes alive at once, py-spy `runs` and `samples`, `cores`: py-spy's estimated CPU while they ran, `agent_p50_on` / `agent_p50_off` / `agent_delta` with 1 in N > 1, and `warn`: see "Cost of stacks").

## Hook points

Names checked against Harbor 0.25.0, OpenEnv 0.15.0 (`harbor_env` from its v0.15.0 tag), huggingface_hub 2.5.0, Starlette and httpx as OpenEnv 0.15.0 resolves them. Each is probed in `capture/compat.py` (`SANDBOX_MODULES`) when its module is imported, a missing one turns that one component off with a status line in the `auto` record, and `tests/test_sandbox.py::test_names_exist_in_the_pinned_versions` resolves them all against the installed versions.

| What | Name | Public | If it is missing |
|---|---|---|---|
| reach each environment | `harbor.environments.factory.EnvironmentFactory.create_environment_from_config` | yes (a public classmethod) | the `ENVIRONMENT_START` hook adopts `trial.agent_environment`; a separate verifier environment is then not seen |
| which agents run inside | `harbor.agents.installed.base.BaseInstalledAgent` (`isinstance(trial.agent, ...)`) | yes | status `installed_agent` off: no agent counts as installed, so only the oracle gets the kit's hooks |
| the trial's agent and environment | `trial.agent`, `trial.agent_environment` (instance attributes, `SANDBOX_READS`) | yes | status `trial_reads` names the missing one; the agent's class name and the adoption above are skipped |
| the kit's env vars over the agent config's | `BaseEnvironment.scoped_exec_env` (Harbor's overlay of `AgentConfig.env` on the agent's execs, which beats the per-exec env) | yes | status `environment_reads` names it (with the other `SANDBOX_READS` of an environment); the kit's vars then go in the per-exec env, where the agent config's `PYTHONPATH` or `BASH_ENV` override them (the Python or bash hook is off for those execs). Used only when the agent config sets one of the two: the kit's vars, and only those, go in a scope of their own inside Harbor's |
| time each call | the environment instance's `start`, `stop`, `exec`, `upload_file`, `upload_dir`, `download_file`, `download_dir` (BaseEnvironment's abstract methods), wrapped on the instance | yes | that method is not timed |
| trial phases | `Trial.run` (wrapped), `Trial.add_hook`, `TrialEvent` | yes | no trial record, no phases: every call is `setup` |
| HF server-side time | `huggingface_hub.Sandbox.run` (patched where it is defined, the module `huggingface_hub._sandbox`) | class public, module path private | no `in_ms` |
| model calls: whose | `starlette.applications.Starlette.__call__` (the ASGI entry of the capture proxy, read: `path`, the bearer token) | yes | no model calls |
| model calls: timing | `httpx.AsyncClient.send` (POSTs made while serving a model route) | yes | no model calls |
| TRL rollout to trial | `harbor_env.harness.HarborSession.wait_for_completion`, reads `result.trial_name`, `session_id`, `ok`, `exception_type` | yes (`harbor_env` is not on PyPI) | trials get rollout rows of their own |

Not used, on purpose: OpenEnv's `SessionRegistry.resolve` and `InferenceClient.completion` (private to the proxy); the bearer token on the incoming request is the same session id, and httpx is what the proxy sends with.

## Inside the sandbox

Right after `start`, one exec (as root, umask 022 so an agent user other than root can read the files, at most 5 s) writes three plain-text files into `/tmp/.agprof-<tag>` (`$HOME/.agprof-<tag>` when `/tmp` is not writable) and starts a background `sh` poller. During the agent-run exec only, and only when the trial's agent runs inside the box (an installed agent, or the oracle), the exec gets `BASH_ENV=$D/hook.sh`, and for mini-swe-agent also `PYTHONPATH=$D/py:<the image's or caller's value>`. Setup and verifier execs get nothing. The kit's own execs (install, pulls) go through the environment class's `exec`, so they are not `tool` records. When the agent config (`AgentConfig.env`) sets `PYTHONPATH`, Harbor's scope would override the per-exec env, so the kit puts its composed value (its directory, then the config's value) in a `scoped_exec_env` of its own inside Harbor's. When the agent config or the exec itself sets `BASH_ENV`, that one is kept and the bash hook is off for those execs (status `kit_bash_env`). Harbor 0.25.0 already has the public per-phase env hook asked for upstream (U6 in the design): `scoped_exec_env`, which is what `Trial` puts `AgentConfig.env` through around the agent's setup and run. The exec wrapper could use it for every agent exec instead of merging into the per-exec env, but it would still need the wrapper to know when the agent phase starts, so the merge stays.

- `hook.sh` (bash ≥ 4.0; documented bash only; tested on bash 4.0, 4.1, 4.2, 4.3, 4.4, 5.0, 5.1, 5.2 and 5.3, the official `bash` images, Alpine with busybox, run with Apptainer, plus the host's 5.1): every non-interactive bash logs one start line: pid, parent pid, time, the first word, and its start time (`/proc/$$/stat` field 22 in clock ticks, read with the `read` builtin, `-` when unreadable). The reader keys bash commands on pid and start time, as the poller keys processes, so a pid the box reuses is another command, and the poller's `x` line for an older process with that pid does not end it. A start line without a start time (a kit from before it was logged) falls back to the pid, and an `x` line ends such a command only when that process was born within 1 s before the command's stamp (`BORN_S`). It sets no trap, so bash still execs the last command of `bash -c` as it would without the hook: the command keeps bash's pid, a signal death reaches the caller as such (`-9`, no `Killed` line), and a command killed by pid (a timeout) leaves nothing behind. It forks nothing, writes nothing to the command's output, unsets its variables and puts `$_` and `$?` back (with the image's own `BASH_ENV`, which the hook sources last, `$?` and `PIPESTATUS` are what that file left, but `$_` is the file's path, which `.` sets, not the file's last argument): about +0.3 ms per `bash -c` (`tests/kit.sbatch`, job 580634). dash and bash run as `sh` ignore it. The end of the command comes from the poller (the bash's pid gone, within one 0.5 s tick); its exit code is not known. A bash that execs another bash (`bash -c "bash -c '...'"`) logs two start lines for one pid and one start time; the reader keeps the first, so it is one command named after the outer command's first word. A Python agent's commands get both from the Python hook.
- `sitecustomize.py` (Python agent only; public `subprocess.Popen` methods `__init__`, `wait`, `poll`, wrapped with `functools.wraps` so `inspect.signature` is unchanged): every subprocess the agent starts, with exact start, end and return code; CPU from `getrusage(RUSAGE_CHILDREN)` when that child was the only one running (a Popen reaped elsewhere, such as by asyncio's child watcher, or garbage collected, no longer counts), else from the poller. Its lines carry no start time: a pid cannot be reused before the agent reaps the child, and the hook writes the end line when it does, so `s` and `e` of one pid are already in order; and reading `/proc/<pid>/stat` after `Popen` returns would read whatever has that pid when the child was reaped by someone else in between (asyncio's child watcher, `SIGCHLD` ignored). It takes its own directory out of `PYTHONPATH` at once (keeping every other entry, empty ones included), so tools never load it, and runs the image's own `sitecustomize`. About +0.04 ms per call.
- `rec.sh` (POSIX sh, dash and busybox; documented `/proc` files): every 0.5 s, the processes of its uid (all of them as root), with a line when one changes its name. Its cost grows with the number of processes it walks: about 1.5 % of a core with 10 processes, 2 % with 55, 3.6 % with 200, 17 % with 1,000 and 52 % with 3,000 (dash and busybox alike; one walk takes 0.02, 0.08 and 0.33 to 0.43 s at 200, 1,000 and 3,000). The final pull stops it and waits (at most 1.5 s) for a tick that began after `stop`, so what ended before the final pull is seen gone (the final pull took up to 0.85 s with 3,000 processes); past about 5,000 processes that tick can outlast the wait, and what it had not listed yet comes out still running.

Every piece fails closed: an unwritable directory, a missing `/proc`, a failed install or pull changes nothing the agent sees, and shows as the level above.

What the agent can observe, the price of the hooks: `BASH_ENV` (and `PYTHONPATH`) in the environment of the agent-run exec, so `env` lists them and every Python started from the agent-run bash or its children loads the Python hook when `PYTHONPATH` is set (it does nothing in a process other than the agent's first one, then takes itself off `PYTHONPATH` for its children); in a hooked bash, `set` also lists `BASH_ARGC=([0]="0")` (from sourcing the file), `EPOCHREALTIME` (read once) and `PIPESTATUS`, and `bash -x`/`bash -v` trace or echo the hook's lines (`-x` shows only the line that sources the image's own `BASH_ENV`). No trap, function or `__agprof_*` variable is left behind, and a command's own EXIT trap works as without the hook.

The same process twice: when a Python agent runs `bash -c`, that bash is in both logs (an `icmd` with `src: py` from the agent's side and one with `src: sh` from the bash's side, same `sb` and `pid`). The builder keeps the `py` row (start and end as the agent saw them, the exit code it got) and, when the agent's hook left CPU out, takes the `sh` row's (the poller's), then drops the `sh` row.

Privacy: programs and `comm` only as base names matching `[A-Za-z0-9._+-]{1,32}`; command text (first 120 characters) only with `AGPROF_SANDBOX_ARGS=1` on the host; never environment, output or paths. A program's base name can still name the task's own script (`solve_parser.py` run as `python3 solve_parser.py` is `python3`, but `./solve_parser.sh` is `solve_parser.sh`). The `trial` record's `keys` are 8-hex hashes of the agent config's env and kwarg values (that is how a model call finds its trial): no value is stored, but a short, guessable value (a model name, a flag) can be confirmed by hashing candidates.

## Not built yet, and where this differs from the design

- Bash commands of an agent that runs tools through bash only (no Python hook) have no exit code: getting it without an EXIT trap is not possible, and the trap stops bash from exec'ing the last command, which changes how the command dies and what a kill by pid leaves behind.
- The install exec's facts come as their own `sbkit` record, not as a second `sbx0`: a second `sbx0` with the same `sb` would replace the first one's backend, trial and role in readers that key on `(file, sb)`.
- Stacks on HF Sandboxes use a sampler script of their own (`capture/sandbox_stacks.py`), not a verb of the kit's `rec.sh`, and their own pull exec, so the kit and the stacks stay separate files. The HF path ran on real HF Sandboxes (the CPU demo with Harbor's `hf-sandbox` environment, 2026-12-03) and on a local stand-in box.
- A Python process is found by its executable's name (`python`, `python3.12`, ...); an agent started as a console script still has a Python executable, a Python embedded in another binary is not sampled.
- `ires` (cgroup counters) is read into the model but not drawn.
- The timeline lane counts sandboxes from the table rather than from the `sandbox/*` series, so a capture with no telemetry has it too; the series are still written when there is a telemetry grid.
- Agent on CPU between model calls is the agent process's CPU total over its life, capped by the time left between calls: the poller gives a total, not when it was spent.
- A durations-only sandbox's inside rows are placed so its first inside stamp sits where the sandbox came up; their lengths are true, their positions are not, and the viewer says so.
- The time join pairs a lost result with a trial by window overlap only: the `ext` record of a lost result carries no task name to match on.
