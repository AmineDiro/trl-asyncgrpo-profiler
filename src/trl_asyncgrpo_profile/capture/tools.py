"""
Tool spans: what the rollout child does between generation requests (tool calls, environment steps, grading).

Call these from any code that runs in the rollout child (a tool, an environment, a custom `generate_one`). They write
`{"k": "tool", ...}` records to the rollout log, tagged with the rollout and group they ran for. When no capture is
active every function here returns immediately, so instrumented code can stay instrumented.

    from trl_asyncgrpo_profile import tool_span

    with tool_span("execute_sql_query", db="bike_share_1") as sp:
        async with pool_slot:          # time spent before `started()` counts as waiting
            sp.started()
            rows = await run_query()   # time after it counts as running
        sp.set(ok=rows is not None)

This module imports nothing heavy: it is safe to import from tool code.
"""

import contextlib
import contextvars
import time


_LOG = None  # the rollout child's SpanLog while a capture is active
rollout_of: contextvars.ContextVar = contextvars.ContextVar("agprof_rollout", default=None)
group_of: contextvars.ContextVar = contextvars.ContextVar("agprof_group", default=None)
turn_reqs: contextvars.ContextVar = contextvars.ContextVar("agprof_turn_reqs", default=None)
# > 0 while a manual tool_span is open in this context: automatic capture skips what the span already covers
manual_depth: contextvars.ContextVar = contextvars.ContextVar("agprof_manual_depth", default=0)
# While TRL runs one tool call, a one-element list counting the records made inside it. A tool that produced records
# of its own (a manual span, a thread-pool call) is described by those; the wrapper around it then records nothing.
cover: contextvars.ContextVar = contextvars.ContextVar("agprof_cover", default=None)
current_tool: contextvars.ContextVar = contextvars.ContextVar("agprof_tool", default=None)


def _covered():
    c = cover.get()
    if c is not None:
        c[0] += 1


def _activate(log):
    global _LOG
    _LOG = log


def capture_active() -> bool:
    return _LOG is not None


def record_tool(name, t_queued, t_start, t_end, ok=True, **attrs):
    """One tool call: asked for at `t_queued`, started running at `t_start`, finished at `t_end` (`time.time()`)."""
    log = _LOG
    if log is None:
        return
    try:
        reqs = turn_reqs.get()
        _covered()
        if current_tool.get() is not None:
            attrs.setdefault("tool", current_tool.get())
        log.rec("tool", name=str(name), tq=t_queued, t0=t_start, t1=t_end, ok=bool(ok), ro=rollout_of.get(),
                g=group_of.get(), turn=len(reqs) if reqs is not None else None, a=attrs or None)  # fmt: skip
    except Exception:
        log.errors += 1


def set_tool_limit(n, pool="tools"):
    """Tell the profile how many tool calls can run at once (the size of the pool they share), for the viewer."""
    if _LOG is not None:
        _LOG.rec("tool_limit", pool=pool, n=int(n), t=time.time())


class ToolSpan:
    __slots__ = ("name", "t_queued", "t_start", "ok", "attrs")

    def __init__(self, name, attrs):
        self.name, self.attrs = name, attrs
        self.t_queued = time.time()
        self.t_start = None
        self.ok = True

    def started(self):
        """The call got its slot and starts running now. Without this call the whole span counts as running."""
        self.t_start = time.time()

    def set(self, ok=None, **attrs):
        if ok is not None:
            self.ok = bool(ok)
        self.attrs.update(attrs)


class _Noop:
    def started(self):
        pass

    def set(self, ok=None, **attrs):
        pass


_NOOP = _Noop()


@contextlib.contextmanager
def tool_span(name, **attrs):
    """Time one tool call. Works in sync and async code, and across `asyncio.to_thread` (the context is copied)."""
    if _LOG is None:
        yield _NOOP
        return
    sp = ToolSpan(name, attrs)
    token = manual_depth.set(manual_depth.get() + 1)
    try:
        yield sp
    except BaseException as e:
        sp.ok = False
        sp.attrs.setdefault("error", type(e).__name__)
        raise
    finally:
        manual_depth.reset(token)
        t1 = time.time()
        record_tool(sp.name, sp.t_queued, sp.t_start if sp.t_start is not None else sp.t_queued, t1, sp.ok, **sp.attrs)


def traced(name=None, **attrs):
    """Decorator form of `tool_span`: one span per call of the function, named after it unless `name` is given.

        @traced(resource="inventory")
        def get_stock(item): ...
    """
    import functools
    import inspect

    def deco(fn):
        label = name or fn.__name__
        if inspect.iscoroutinefunction(fn):

            @functools.wraps(fn)
            async def wrapper(*a, **kw):
                if _LOG is None:
                    return await fn(*a, **kw)
                with tool_span(label, **attrs):
                    return await fn(*a, **kw)

        else:

            @functools.wraps(fn)
            def wrapper(*a, **kw):
                if _LOG is None:
                    return fn(*a, **kw)
                with tool_span(label, **attrs):
                    return fn(*a, **kw)

        return wrapper

    return deco
