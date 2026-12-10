"""The only place that names TRL internals. hook -> attribute paths on the object it attaches to."""

TRAINER_NAMES = {
    "fetch": ["get_batch_samples"],
    "forward": ["compute_loss"],
    "backward": ["accelerator.backward"],
    "clip": ["_clip_grad_norm"],
    "sync": ["_sync_weight"],
    "sync_stream": ["_streaming_iter"],
    "log": ["log"],
    "queue": ["rollout_queue", "model_version"],
}
WEIGHT_TRANSFER_NAMES = {"sync_pause": "pause", "sync_transfer": "send_weights", "sync_resume": "resume"}
# Methods the loop hooks override. Probed on the user's loop class, before the hooks are mixed in: the mixin defines
# every one of these names itself, so a probe of the mixed class would always say "ok".
LOOP_METHODS = {
    "requests": ["generate_one", "generate_one_turn"],
    "requests_post": ["_post"],
    "tools": ["_execute_tool_calls"],
    "retries": ["_retry"],
    "score": ["_score_group"],
    "backpressure": ["_push_metrics"],
}
# Attributes the loop sets in __init__: probed on the instance.
LOOP_ATTRS = {
    "gauges": ["rollout_buffer", "_concurrency", "_groups_to_score", "_kv_cap", "_rollouts_unqueued",
               "_produced_tokens", "model_version"],  # fmt: skip
    "stop": ["_stop_event"],
}
# The gauges (`q` records): field -> read on the loop instance. Each field is read on its own, so a field whose
# attribute TRL renamed or removed is left out of the record and the others are still written.
LOOP_GAUGES = {
    "depth": lambda loop: loop.rollout_buffer.qsize(),
    "in_flight": lambda loop: loop._concurrency,
    "score_q": lambda loop: loop._groups_to_score.qsize(),
    "kv_cap": lambda loop: loop._kv_cap,
    "unqueued": lambda loop: loop._rollouts_unqueued,
    "produced_tokens": lambda loop: loop._produced_tokens,
    "version": lambda loop: loop.model_version,
}
# The token gauges, by TRL version: the first of these attributes the instance has picks the reads. Before the
# Little's-law lookahead, an `mp.Value` allowance; after it, `_token_limits()` -> (lookahead, max_queued,
# tokens_per_rollout, min_gap_s) and the tokens the trainer consumed, so the allowance is consumed + lookahead. After
# huggingface/trl#8830, the lookahead is `max(max_staleness - 1, 1)` times the trainer's real tokens per step
# (`_step_tokens`), and tokens per rollout is the mean over the last finished groups (`_group_stats`). That entry is
# last: an earlier #8830 draft has `_step_tokens` too, along with `_token_limits`.
LOOP_TOKEN_GAUGES = {
    "_token_allowance": {
        "allowance": lambda loop: loop._token_allowance.value,
        "tokens_per_rollout": lambda loop: loop._tokens_per_rollout,
    },
    "_token_limits": {
        "allowance": lambda loop: loop._consumed_tokens.value + loop._token_limits()[0],
        "tokens_per_rollout": lambda loop: loop._token_limits()[2],
        "consumed_tokens": lambda loop: loop._consumed_tokens.value,
    },
    "_step_tokens": {
        "allowance": lambda loop: loop._consumed_tokens.value + max(loop.config.max_staleness - 1, 1) * loop._step_tokens.value,
        "tokens_per_rollout": lambda loop: (sum(t for t, _ in loop._group_stats) / len(loop._group_stats) / loop.config.num_generations
                                            if loop._group_stats else 0.0),  # fmt: skip
        "consumed_tokens": lambda loop: loop._consumed_tokens.value,
        "step_tokens": lambda loop: loop._step_tokens.value,
        "queued_tokens": lambda loop: loop._produced_tokens - loop._consumed_tokens.value,
    },
}
# The sandbox layer (capture/sandbox.py): module -> {component: attribute paths in that module}. Each module is
# probed when it is imported (a post-import hook); a missing name turns that one component off with a status line.
# Checked against Harbor 0.25.0, OpenEnv 0.15.0 (and `harbor_env` from its v0.15.0 tag), huggingface_hub 2.5.0.
SANDBOX_MODULES = {
    "harbor.environments.factory": {"factory": ["EnvironmentFactory.create_environment_from_config"]},
    "harbor.trial.trial": {"trial": ["Trial.run", "Trial.add_hook"]},
    # which agents run inside the sandbox (the kit's hooks go only to those)
    "harbor.agents.installed.base": {"installed_agent": ["BaseInstalledAgent"]},
    "harbor.trial.hooks": {"trial_events": ["TrialEvent.AGENT_START", "TrialEvent.AGENT_END", "TrialEvent.ENVIRONMENT_START",
                                            "TrialEvent.VERIFICATION_START", "TrialEvent.END"]},  # fmt: skip
    # `hub_direct`: a harness that drives HF Sandboxes itself, with no Harbor (`_kill` is what `kill()` and the
    # context manager's exit call on an instance, in huggingface_hub 1.31 to 2.5)
    "huggingface_hub._sandbox": {"hub": ["Sandbox.run"],
                                 "hub_direct": ["Sandbox.create", "SandboxPool.create", "Sandbox._kill", "Sandbox.image",
                                                *(f"SandboxFiles.{m}" for m in ("read", "download", "write", "upload", "list", "stat", "exists",
                                                                                 "delete", "mkdir"))]},  # fmt: skip
    # model calls: the capture proxy's incoming request (an ASGI app: the bearer token is the capture session id)
    # and its outgoing call to the engine; a harness that drives HF Sandboxes itself calls the engine from its own
    # context. Through httpx, or httpx2 (openai >= 3), async and sync clients.
    "starlette.applications": {"proxy_in": ["Starlette.__call__"]},
    "httpx": {"model_http": ["AsyncClient.send", "Client.send"]},
    "httpx2": {"model_http2": ["AsyncClient.send", "Client.send"]},
    "harbor_env.harness": {"session": ["HarborSession.wait_for_completion"]},
    # a harness's OpenEnv session: where the agent ends and verification runs
    "openenv.core.harness.rollout": {"resource_session": ["ResourceSession.verify", "ResourceSessionFactory.create"]},
}
# The proxy's routes that are model calls (the incoming path ends with one of these)
MODEL_ROUTES = ("/chat/completions", "/completions", "/messages", "/responses")
# Read on objects at run time, never replaced: the environment methods the wrapper times (a missing one is left
# alone), the names the trial and session records are made from.
SANDBOX_ENV_METHODS = ("start", "stop", "exec", "upload_file", "upload_dir", "download_file", "download_dir")
SANDBOX_READS = {
    # scoped_exec_env: Harbor's public overlay of env vars on an environment's execs (AgentConfig.env goes through it
    # and overrides the per-exec env); the kit's vars go through it too when the agent config sets PYTHONPATH
    "environment": ["session_id", "type", "task_env_config.docker_image", "scoped_exec_env"],
    "trial": ["config.trial_name", "config.agent.name", "config.agent.env", "config.agent.kwargs", "task.name", "agent",
              "agent_environment"],  # fmt: skip
}


def resolves(obj, path: str) -> bool:
    for part in path.split("."):
        if not hasattr(obj, part):
            return False
        obj = getattr(obj, part)
    return True


def probe(obj, table) -> dict[str, str]:
    out = {}
    for hook, paths in table.items():
        missing = [p for p in paths if not resolves(obj, p)]
        out[hook] = "ok" if not missing else "missing: " + ", ".join(missing)
    return out
