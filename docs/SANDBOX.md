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
agprof view profiles/my-run.agprof      # Rollout worker -> Tools: Overview and One rollout; the timeline's "sandboxes" lane
```

## What the viewer shows

Everything below sits under **Rollout worker → Tools**, plus one lane on the timeline. A capture with no trainer (an env server profiled on its own) opens straight on that tab. Nothing is drawn for data that was not captured: a sandbox without the in-box kit has no command rows, not empty ones, and its note says why.

**One rollout.** The rollout's lanes as before (its model calls are the generation lane), then, per sandbox it used:

- a note: the sandbox number, backend, its level and why not more, how many commands and processes were seen inside, and its clock: "same clock as the host", "sandbox clock aligned to ±6 ms from 14 pulls", or "durations only".
- a sandbox lane: every host call to the sandbox (start, setup execs and uploads, the agent run, download, grade, stop), coloured by phase. Starting is hatched; the time a start waited for a start slot before it began is drawn as waiting (hatched red). A sandbox with no stop recorded has a dashed red outline to the end.
- one row per command run inside, indented under the command that started it: the agent-run bash at the top (named after the agent process it holds, drawn faint), the agent's tool calls under it, and any bash a tool call started under that. A command that exited with a code other than 0 has a red edge and its code in the label. Its hover card gives wall time, exit code, CPU, which hook saw it, and the clock bound.
- under each command, its processes (up to 6 per command): hatched for the time off CPU with the share on CPU solid (the poller knows a process's CPU total, not when it was spent), and a fuzzy end when the poller only knows the process was gone by the next tick. Processes that belong to no command (setup, the grader, the kit's own poller) are listed after the commands.
- the list under the chart gets the commands too, with exit code and CPU.

It answers: what did the agent run, in what order, which call failed, which one took the time, and was it on CPU or waiting.

**Tools → Overview**, after the rollout time bar:

- *Sandboxes*: how many, the levels they reached and, grouped, why not more.
- *Becoming ready*: a histogram of asked → ready for the agent (AGENT_START), cold starts (the first start of an image hash in the run) and warm ones in two colours, with p50, p90 and max. Below it, for the fastest half, the p50-p90 band and the slowest tenth: the mean time per sandbox waiting for a start slot, starting (split into "box process starting" and "bootstrap until it answered" when the box's PID 1 start time is known), setup, and setup done → agent start. Then a table per image: starts, cold, p50, p90, failures. It answers: how long does a rollout wait for its sandbox, and is it the queue, the image, the boot or the agent install.
- *Sandbox time*: the wall time of the rollouts that had a sandbox, split into waiting for a start slot, starting, setup, the agent run (model calls / tool calls / agent on CPU / other), download, grade, teardown, and outside the sandbox. It answers: what share of a rollout is the sandbox, and which part.
- *Commands*: every command run inside, by program: calls, failures, wall p50 and p90, total, and CPU share (on-CPU over wall). It answers: which tools are slow, which fail, which are compute and which wait.
- *Agent between model calls*: inside the agent run, the time with no model call in flight, split into tool calls, the agent process on CPU with no tool running, and the rest. It answers: when the model is not generating, is the agent running tools, thinking on CPU, or idle.
- *Left running*: sandboxes with no stop recorded when the capture ended, their age, rollout and last inside record; else "0 sandboxes alive".

**Timeline.** A "sandboxes" lane: how many sandboxes are alive, stacked by state (busy while a call runs in them, idle while up with none, starting hatched, stopping). Counted exactly from the sandboxes and their calls, so a capture without telemetry has it too. A dashed line at `MAX_CONCURRENT_ENVS`, and the starting band's part spent waiting for a start slot hatched red, appear only when the env server had `MAX_CONCURRENT_ENVS` or `OPENENV_HARBOR_MAX_SANDBOX_STARTS` set; without one the label says "no cap set". It answers: how many sandboxes run at once, are they busy or sitting idle, and do starts pile up against the cap.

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

Every inside stamp is on the sandbox's own clock. Each pull (and the install exec) prints the sandbox clock between the host's send and receive, which bounds the offset: `inside - t1 <= offset <= inside - t0`. The builder intersects every bracket of a sandbox (`clock_bounds`):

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
| `trial` | a trial starts | `trial`, `task` (hashes), `agent`, `keys` (hashes of the agent's env and kwarg strings), `ro` (the TRL rollout when the trial runs in the rollout child) |
| `preq` | a model call through the capture proxy | `cap` (session hash), `t0`, `t1`, `p`, `c`, `st` (HTTP status or error type); one per attempt |
| `ext` | a TRL rollout's `wait_for_completion` | `ro`, `trial`, `cap`, `ok`, `err` (`transport` when the server call failed and no trial is known), `t0`, `t1` |
| `sbsrv` | the env server's log opens | `caps`: `MAX_CONCURRENT_ENVS`, `OPENENV_HARBOR_MAX_SANDBOX_STARTS` when set |

Inside a sandbox (the in-box kit, read back by the puller; every time is on the sandbox's own clock, CPU in seconds, RSS in bytes):

| Record | From | Fields the builder reads |
|---|---|---|
| `sbkit` | the install exec, right after `start` | `sb`, `trial`, `t0`, `t1` (host send and receive), `ok`, `in_state`, and when it worked `in_clk` (the sandbox clock read in between), `in_pid1` (the box's PID 1 start, sandbox clock), `btime`, `pidns`, `cg_own` |
| `sbpull` | each pull exec (every 30 s, `AGPROF_SANDBOX_PULL_S`, and one before `stop`) | `sb`, `t0`, `t1` (host send and receive), `in_clk` (the sandbox clock read in between), `bytes`, `ok`, `final`, `rec` (poller alive), `bad` (lines dropped), `n`, `err` |
| `icmd` | the bash hook (`src: "sh"`) or the agent's Python hook (`src: "py"`) | `sb`, `pid`, `ppid`, `t0`, `t1` (null when no end was logged; then `noend`), `rc`, `u`, `s`, and for bash `cu`, `cs` (its children), `name` |
| `iproc` | the process poller (every 0.5 s) | `sb`, `pid`, `ppid`, `comm`, `t0` (from the kernel's start time), `t1` (last seen alive), `t1_hi` (seen gone), `u`, `s`, `rss`, `open` (still running at the final pull) |
| `ires` | the poller, when the sandbox has its own cgroup (1 Hz) | `sb`, `t`, `cpu`, `thr` (cumulative seconds), `nthr`, `mem`, `peak`, `oom` (read, not drawn yet) |

Phases: `start` and `teardown` are the `start` and `stop` calls; the calls in between take the phase of the trial's last event: `setup` after ENVIRONMENT_START, `agent` after AGENT_START, `download` after AGENT_END, `grade` after VERIFICATION_START. A separate verifier environment is `grade` throughout. `exec <program>` names the first command that is not setup (`set`, `cd`, `export`, an `if [ ... ]` test, an assignment): its base name only.

Privacy: trial, task and image names and session ids are 8-hex hashes; no command text, argument, output, environment or provider id is recorded.

## In the bundle

Times are seconds since the run's start (`meta.t0_unix`), on the host clock. A value that was not captured is `null`, never 0.

- `extra/tools.json`: the host calls join the tool rows; their attributes carry `sb` (run-wide sandbox number) and `x` (the call's place among its sandbox's calls).
- `extra/sandboxes.json`, one row per sandbox: `sb`, `ro`, `trial`, `role`, `backend`, `image` (hash); `t_ask`, `t_up`, `t_ready`, `t_down0`, `t_down1`, `ok`, `err`, `n_exec`; the ready split `start_wait` (start-slot wait), `ask_up`, `ask_box` and `box_healthy` (when the box's PID 1 start falls inside the start), `up_setup`, `setup_agent`; `ready_s` and `ready_at` (asked to `agent` start, else to the `first call` answered, else to `up`); `cold` (first start of its image in the run); `phase_s`; `clk`, `clk_lo`, `clk_hi`, `clk_n`; `level`, `why`; `alive_at_end`; `n_cmd`, `n_cmd_failed`, `n_proc` (null without inside records), `n_pull`, `t_last_pull`.
- `extra/sbcmds.json`, one row per command inside, columns `sb`, `ro`, `x`, `pid`, `ppid`, `parent` (row index of the command that started it), `depth`, `t0`, `t1`, `unc` (clock bound in seconds; 0 same clock; -1 durations only), `rc`, `u`, `s` (CPU; for bash with its children's), `name`, `src`, `open` (no end logged), `run` (the agent-run command that holds the agent process).
- `extra/sbprocs.json`, the 64 longest processes per sandbox: `sb`, `ro`, `cmd` (row index in `sbcmds`, or null), `pid`, `ppid`, `comm`, `t0`, `t1`, `t1_hi`, `unc`, `u`, `s`, `rss`, `open`, `agent`; the rest under `folded`: `sb`, `ro`, `comm`, `count`, `wall`, `cpu`.
- `extra/rollouts.json` gains `sb`, `sb_s` (seconds by phase), `trial`, `join` (`trial`, `same process`, `time`, or null) and `agent_split`: inside the agent-run exec, `window`, `between` (no model call in flight), `calls`, and with inside records `tools`, `agent_cpu`, `other`, `n_tools` (`approx: true` on a durations-only sandbox, where tool time is the sum of the calls' lengths).
- Model calls become the rollout's requests (its generation lane).
- Series `sandbox/{starting,idle,busy,stopping,waiting}` on the telemetry grid when there is one; `sandbox/cap` and `sandbox/start_cap` only when the env server had `MAX_CONCURRENT_ENVS` or `OPENENV_HARBOR_MAX_SANDBOX_STARTS` set. The viewer's lane counts from the table instead, so it needs no telemetry.
- `meta.summary.sandbox`: trials, sandboxes, joins (`rollouts_joined_by_time`, `trials_without_rollout`), model calls, levels, clocks, `commands`, `commands_failed`, `processes`, ready p50/p90/max, `alive_at_end`, caps.

## Hook points

Names checked against Harbor 0.25.0, OpenEnv 0.15.0 (`harbor_env` from its v0.15.0 tag), huggingface_hub 2.5.0, Starlette and httpx as OpenEnv 0.15.0 resolves them. Each is probed in `capture/compat.py` (`SANDBOX_MODULES`) when its module is imported, a missing one turns that one component off with a status line in the `auto` record, and `tests/test_sandbox.py::test_names_exist_in_the_pinned_versions` resolves them all against the installed versions.

| What | Name | Public | If it is missing |
|---|---|---|---|
| reach each environment | `harbor.environments.factory.EnvironmentFactory.create_environment_from_config` | yes (a public classmethod) | the `ENVIRONMENT_START` hook adopts `trial.agent_environment`; a separate verifier environment is then not seen |
| time each call | the environment instance's `start`, `stop`, `exec`, `upload_file`, `upload_dir`, `download_file`, `download_dir` (BaseEnvironment's abstract methods), wrapped on the instance | yes | that method is not timed |
| trial phases | `Trial.run` (wrapped), `Trial.add_hook`, `TrialEvent` | yes | no trial record, no phases: every call is `setup` |
| HF server-side time | `huggingface_hub.Sandbox.run` (patched where it is defined, the module `huggingface_hub._sandbox`) | class public, module path private | no `in_ms` |
| model calls: whose | `starlette.applications.Starlette.__call__` (the ASGI entry of the capture proxy, read: `path`, the bearer token) | yes | no model calls |
| model calls: timing | `httpx.AsyncClient.send` (POSTs made while serving a model route) | yes | no model calls |
| TRL rollout to trial | `harbor_env.harness.HarborSession.wait_for_completion`, reads `result.trial_name`, `session_id`, `ok`, `exception_type` | yes (`harbor_env` is not on PyPI) | trials get rollout rows of their own |

Not used, on purpose: OpenEnv's `SessionRegistry.resolve` and `InferenceClient.completion` (private to the proxy); the bearer token on the incoming request is the same session id, and httpx is what the proxy sends with.

## Inside the sandbox

Right after `start`, one exec (as root, at most 5 s) writes three plain-text files into `/tmp/.agprof-<tag>` (`$HOME/.agprof-<tag>` when `/tmp` is not writable) and starts a background `sh` poller. During the agent-run exec only, and only when the trial's agent runs inside the box (an installed agent, or the oracle), the exec gets `BASH_ENV=$D/hook.sh`, and for mini-swe-agent also `PYTHONPATH=$D/py:<the image's or caller's value>`. Setup and verifier execs get nothing. The kit's own execs (install, pulls) go through the environment class's `exec`, so they are not `tool` records.

- `hook.sh` (bash ≥ 4.0; documented bash only): every non-interactive bash logs one start line and, from its EXIT trap, end, exit code and own and children's CPU. It forks nothing and writes nothing to the command's output: about +0.6 to +1.0 ms per `bash -c`. dash and bash run as `sh` ignore it. A command that sets its own EXIT trap or `exec`s away has no end (`noend`).
- `sitecustomize.py` (Python agent only; public `subprocess.Popen` methods `__init__`, `wait`, `poll`): every subprocess the agent starts, with exact start, end and return code; CPU from `getrusage(RUSAGE_CHILDREN)` when that child was the only one running, else from the poller. It takes itself out of `PYTHONPATH` at once, so tools never load it, and runs the image's own `sitecustomize`. About +0.04 ms per call.
- `rec.sh` (POSIX sh, dash and busybox; documented `/proc` files): every 0.5 s, the processes of its uid (all of them as root): about 1.5 % of a core with 10 processes, 2 % with 55.

Every piece fails closed: an unwritable directory, a missing `/proc`, a failed install or pull changes nothing the agent sees, and shows as the level above.

The same process twice: when a Python agent runs `bash -c`, that bash is in both logs (an `icmd` with `src: py` from the agent's side and one with `src: sh` from the bash's side, same `sb` and `pid`). The builder keeps the `py` row (start and end as the agent saw them, the exit code it got) and takes `cu`/`cs` from the `sh` row, then drops the `sh` row.

Privacy: programs and `comm` only as base names matching `[A-Za-z0-9._+-]{1,32}`; command text (first 120 characters) only with `AGPROF_SANDBOX_ARGS=1` on the host; never environment, output or paths.

## Not built yet, and where this differs from the design

- The install exec's facts come as their own `sbkit` record, not as a second `sbx0`: a second `sbx0` with the same `sb` would replace the first one's backend, trial and role in readers that key on `(file, sb)`.
- Stacks (`istk`, `extra/sbstacks.json`, flames per rollout and per command) come later.
- `ires` (cgroup counters) is read into the model but not drawn.
- The timeline lane counts sandboxes from the table rather than from the `sandbox/*` series, so a capture with no telemetry has it too; the series are still written when there is a telemetry grid.
- Agent on CPU between model calls is the agent process's CPU total over its life, capped by the time left between calls: the poller gives a total, not when it was spent.
- A durations-only sandbox's inside rows are placed so its first inside stamp sits where the sandbox came up; their lengths are true, their positions are not, and the viewer says so.
- The time join pairs a lost result with a trial by window overlap only: the `ext` record of a lost result carries no task name to match on.
