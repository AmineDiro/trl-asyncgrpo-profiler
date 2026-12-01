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
               "_produced_tokens", "_token_allowance", "_tokens_per_rollout", "model_version"],  # fmt: skip
    "stop": ["_stop_event"],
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
