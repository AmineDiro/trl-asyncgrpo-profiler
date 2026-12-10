"""Profile a TRL AsyncGRPOTrainer run: `with profile(trainer, "profiles/my-run"): trainer.train()`."""

from .capture.tools import actor, capture_active, record_tool, set_tool_limit, tool_span, traced


__version__ = "0.1.0"
__all__ = ["Steps", "profile", "tool_span", "traced", "record_tool", "set_tool_limit", "capture_active", "actor", "track", "teams"]


def __getattr__(name):
    # The capture code imports torch and transformers. Loading it only when asked keeps `agprof ls`, `view`, `push`
    # and the rest usable, and fast, on a machine with no ML stack, and keeps `tool_span` cheap to import from tools.
    if name in ("Steps", "profile"):
        from .capture import context

        return getattr(context, name)
    if name == "track":
        from .capture.sandbox import track

        return track
    if name == "teams":  # the `async_grpo_teams` example's hooks: rounds, board calls, boxes (capture/teams.py)
        from .capture import teams

        return teams
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
