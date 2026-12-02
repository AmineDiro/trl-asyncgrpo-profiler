# Sandboxes

What a rollout's sandbox does, seen from the host: when it was asked for, came up, ran each command, was torn down, and the model calls the agent made from inside it. This is the host floor; what runs inside the sandbox (each tool call, each process) comes with the in-box kit, which is not built yet.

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

Each sandbox has a level: `host` (host-side phases only; today's ceiling, the reason printed is "in-box kit not installed"), `open` (no stop recorded: still running when the capture ended, or the server died).

## What is recorded

| Record | Where | Fields |
|---|---|---|
| `tool` | every environment call | `name` (`start`, `stop`, `exec <program>`, `upload_dir`, ...), `tq` (asked), `t0`, `t1`, `ok`, `ro`; `a = {src: "sandbox", phase, sb, rc, in_ms}` |
| `sbx0`, `sbx` | an environment built, stopped | `sb`, `trial`, `role`, `backend`, `image` (hash); `t_ask`, `t_up`, `t_ready`, `t_down0`, `t_down1`, `ok`, `err`, `n_exec`, `in_state` |
| `tev` | every Harbor trial event | `ev`, `t`, `ro` (the trial) |
| `trial` | a trial starts | `trial`, `task` (hashes), `agent`, `keys` (hashes of the agent's env and kwarg strings), `ro` (the TRL rollout when the trial runs in the rollout child) |
| `preq` | a model call through the capture proxy | `cap` (session hash), `t0`, `t1`, `p`, `c`, `st` (HTTP status or error type); one per attempt |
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
