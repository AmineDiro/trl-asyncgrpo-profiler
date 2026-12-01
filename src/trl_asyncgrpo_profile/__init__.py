from .capture.tools import capture_active, record_tool, set_tool_limit, tool_span


__all__ = ["Steps", "profile", "tool_span", "record_tool", "set_tool_limit", "capture_active"]
__version__ = "0.1.0"


def __getattr__(name):
    # `profile` pulls in torch and transformers; tool code that only wants `tool_span` should not pay for that
    if name in ("Steps", "profile"):
        from .capture import context

        return getattr(context, name)
    raise AttributeError(name)
