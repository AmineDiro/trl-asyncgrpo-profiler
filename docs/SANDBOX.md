# Sandboxes

What a rollout's sandbox does, seen from the host: when it was asked for, came up, ran each command, was torn down, and the model calls the agent made from inside it. On top of that host floor, a small in-box kit records what happens inside the sandbox while the agent runs: each command, with exit code and CPU, and each process that lives through a 0.5 s tick.

## Use

TRL with OpenEnv's `harbor_env` server (`examples/async_grpo_harbor`): start the server under `agprof exec` with the same directory `profile()` writes to.

```bash
agprof exec --out profiles/my-run -- openenv harbor serve --dataset D --port 8200 --capture-port 8300 --sandbox singularity
```

Harbor used inside the rollout child (an `environment_factory` that builds Harbor trials): nothing to add, the `sandbox` layer is on with `profile()`.

Then `agprof build profiles/my-run` as usual (a directory with only the server's records builds too), and:

```bash
agprof sandbox profiles/my-run          # the trials, then the first one: phases, every command with wall and exit code, model calls
agprof sandbox profiles/my-run 1a2b     # one trial, by hash prefix or number
```

Each sandbox has a level: `full` (kit in, with the sandbox's own cgroup counters), `no-cgroup` (kit in; the box shares its cgroup, as Apptainer and Podman do on Slurm), `partial` (a pull failed: records up to the last good pull are kept), `lost` (no pull ever worked), `host` (host-side phases only: the kit could not be installed, reason given), `open` (no stop recorded: still running when the capture ended, or the server died).

## What is recorded

| Record | Where | Fields |
|---|---|---|
| `tool` | every environment call | `name` (`start`, `stop`, `exec <program>`, `upload_dir`, ...), `tq` (asked), `t0`, `t1`, `ok`, `ro`; `a = {src: "sandbox", phase, sb, rc, in_ms}` |
| `sbx0`, `sbx` | an environment built, stopped | `sb`, `trial`, `role`, `backend`, `image` (hash); `t_ask`, `t_up`, `t_ready`, `t_down0`, `t_down1`, `ok`, `err`, `n_exec`, `in_state` |
| `tev` | every Harbor trial event | `ev`, `t`, `ro` (the trial) |
| `trial` | a trial starts | `trial`, `task` (hashes), `agent`, `keys` (hashes of the agent's env and kwarg strings), `ro` (the TRL rollout when the trial runs in the rollout child) |
| `preq` | a model call through the capture proxy | `cap` (session hash), `t0`, `t1`, `p`, `c`, `st` (HTTP status or error type); one per attempt |
| `sbkit` | the kit's install exec, right after `start` | `sb`, `trial`, `t0`, `t1`, `ok`, `in_state`, and when it worked `pidns`, `in_pid1` (box PID 1 start, box clock), `btime`, `cg_own`, `in_clk` |
| `sbpull` | every pull (every 30 s, `AGPROF_SANDBOX_PULL_S`, and one before `stop`) | `sb`, `t0`, `t1` (host), `in_clk` (box), `bytes`, `ok`, `final`, `rec` (poller alive), `bad` (lines dropped), `n`, `err` |
| `icmd` | a command inside the box | `sb`, `src` (`sh`: a bash the agent ran; `py`: a subprocess the Python agent started), `pid`, `ppid`, `t0`, `t1`, `rc`, `u`, `s` (`cu`, `cs`: children, `sh` only), `name` (program base name); `noend` when it never logged its end |
| `iproc` | a process inside the box seen at a 0.5 s tick | `sb`, `pid`, `ppid`, `comm`, `t0` (exact, from its start time), `t1` (last seen), `t1_hi` (first tick it was gone), `u`, `s`, `rss` (bytes, max seen); `open` when still running at the final pull |
| `ires` | the box's own cgroup, 1 Hz (`full` only) | `sb`, `t`, `cpu`, `thr` (cumulative seconds), `nthr`, `mem`, `peak`, `oom` |
| `ext` | a TRL rollout's `wait_for_completion` | `ro`, `trial`, `cap`, `ok`, `err` (`transport` when the server call failed and no trial is known) |

Phases: `start` and `teardown` are the `start` and `stop` calls; the calls in between take the phase of the trial's last event: `setup` after ENVIRONMENT_START, `agent` after AGENT_START, `download` after AGENT_END, `grade` after VERIFICATION_START. A separate verifier environment is `grade` throughout. `exec <program>` names the first command that is not setup (`set`, `cd`, `export`, an `if [ ... ]` test, an assignment): its base name only.

Privacy: trial, task and image names and session ids are 8-hex hashes; no command text, argument, output, environment or provider id is recorded.

In the bundle: the rows join `extra/tools.json`; `extra/sandboxes.json` has one row per sandbox (`start_wait`, `ask_up`, `up_setup`, `setup_agent`, `phase_s`, `level`, `why`, `alive_at_end`, ...); `extra/rollouts.json` gains `sb`, `sb_s` (seconds by phase), `trial` and `join`; model calls become the rollout's requests; series `sandbox/{starting,idle,busy,stopping}` (and `sandbox/cap` when `MAX_CONCURRENT_ENVS` is set); `meta.summary.sandbox`. A trial that no TRL rollout claims (a server profiled alone, a rollout whose result was lost) gets a rollout row of its own.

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
