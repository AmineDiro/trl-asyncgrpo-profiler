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
# The tasks of the current rollout that made a record, in order of their first one: {task: index}. A rollout that
# runs several things at once (a team of agents, each in its own task) gets one index per task, so its requests and
# calls can be told apart. A single-task rollout only ever has index 0.
subs: contextvars.ContextVar = contextvars.ContextVar("agprof_subs", default=None)
# Names of those tasks, when the user gave them one: {index: name}. asyncio's own API is the whole interface
# (`create_task(coro, name="agent 1")`, `task.set_name(...)`); a default name (`Task-12`) counts as no name.
sub_names: contextvars.ContextVar = contextvars.ContextVar("agprof_sub_names", default=None)
# The agent the code running here acts for, inside `actor(name)`: its records go to that agent's index of the rollout,
# whichever task or worker thread makes them (an agent whose turns span several tasks, or whose tools run in threads).
actor_of: contextvars.ContextVar = contextvars.ContextVar("agprof_actor", default=None)
# True while the task is inside a generation request (set by the loop hook on generate_one_turn)
in_turn: contextvars.ContextVar = contextvars.ContextVar("agprof_in_turn", default=False)
# The innermost manual tool_span entered in this context. Automatic capture skips what an open span already covers.
# The span object is kept, not a depth: a task created inside a span copies the context, and must stop being
# "under the span" when the span closes.
manual: contextvars.ContextVar = contextvars.ContextVar("agprof_manual", default=None)
# While a wrapped call runs (a TRL tool call, a wrapped async reward function), a marker
# [automatic records made inside, their waiting seconds, the call's name, manual records made inside].
# The wrapper always writes its own record; the marker says how the records inside relate to it (see cover_note).
cover: contextvars.ContextVar = contextvars.ContextVar("agprof_cover", default=None)


def sub_index():
    """Index of the current task among the tasks of its rollout that made a record (inside `actor(name)`: of that
    agent, in any task or thread); None outside a rollout or a task."""
    seen = subs.get()
    if seen is None:
        return None
    name = actor_of.get()
    if name is not None:
        i = seen.get(("actor", name))
        if i is None:
            i = seen.setdefault(("actor", name), len(seen))
            _note_name(name, i, sub_names.get(), rollout_of.get())
        return i
    try:
        import asyncio

        task = asyncio.current_task()
    except RuntimeError:  # a worker thread: the context was copied, but no task runs here
        return None
    if task is None:
        return None
    i = seen.get(task)
    if i is None:
        i = seen[task] = len(seen)
    note_task_name(task, i, sub_names.get(), rollout_of.get())
    return i


TASK_NAME_MAX = 60


def user_task_name(task):
    """The name the user gave the task, cut to TASK_NAME_MAX characters, or None for asyncio's default (`Task-12`)."""
    try:
        name = task.get_name()
    except Exception:
        return None
    if not name or (name.startswith("Task-") and name[5:].isdigit()):
        return None
    return name[:TASK_NAME_MAX]


def note_task_name(task, i, names, ro):
    """Write the task's name once per (rollout, task index), and again only if it changes (`set_name` called after the
    task's first record)."""
    _note_name(user_task_name(task), i, names, ro)


def _note_name(name, i, names, ro):
    if names is None or _LOG is None:
        return
    if name is not None and names.get(i) != name:
        names[i] = name
        try:
            _LOG.rec("tname", ro=ro, sub=i, name=name)
        except Exception:
            _LOG.errors += 1


def new_cover(name):
    return [0, 0.0, name, 0]


def cover_note(cov, attrs, t_queued, t_start, manual_record=False):
    """Tie a record made inside a wrapped call to that call. An automatic record is marked `nested`: it is a detail
    of the wrapper's record, which already covers its time. A manual span is the user's own description of the
    call, so it is the one that counts and the wrapper's record gets marked instead (`outer`, in cover_attrs)."""
    if cov is None:
        return
    attrs.setdefault("tool", cov[2])
    if manual_record:
        cov[3] += 1
    else:
        cov[0] += 1
        cov[1] += max(0.0, t_start - t_queued)
        attrs["nested"] = 1


def cover_attrs(cov, attrs):
    """Attributes of a wrapper's own record, from what was recorded inside the call."""
    if cov[3]:
        attrs["outer"] = 1  # a manual span inside describes the call: this record does not add to any total
    elif cov[0]:
        attrs["inner"] = cov[0]
        if cov[1] >= 0.001:
            attrs["inner_wait_s"] = round(cov[1], 4)  # time the records inside spent waiting, part of this call's time
    return attrs


def manual_open() -> bool:
    """Whether a manual tool_span entered in this context (or the one it was copied from) is still open."""
    sp = manual.get()
    while sp is not None:
        if sp.open:
            return True
        sp = sp.parent
    return False


@contextlib.contextmanager
def actor(name):
    """Name the agent the code inside acts for, in a rollout that runs several (a team of agents). Its model calls,
    tool calls and sandboxes (`track`) go to that agent's lane of the rollout, in whichever task or worker thread
    they run, and the lane is named `name`. Without it, each asyncio task of a rollout is a lane of its own. Works in
    sync and async code; with no capture active it does nothing.

        with actor(agent.name):
            await run_turns(agent)
    """
    tok = actor_of.set(str(name)[:TASK_NAME_MAX])
    try:
        yield
    finally:
        actor_of.reset(tok)


def _activate(log):
    global _LOG
    _LOG = log


def capture_active() -> bool:
    return _LOG is not None


def record_tool(name, t_queued, t_start, t_end, ok=True, **attrs):
    """One tool call: asked for at `t_queued`, started running at `t_start`, finished at `t_end` (`time.time()`)."""
    _write(name, t_queued, t_start, t_end, ok, attrs, True)


def _write(name, t_queued, t_start, t_end, ok, attrs, manual_record):
    log = _LOG
    if log is None:
        return
    try:
        reqs = turn_reqs.get()
        if manual_record:
            cover_note(cover.get(), attrs, t_queued, t_start, manual_record=True)
        log.rec("tool", name=str(name), tq=t_queued, t0=t_start, t1=t_end, ok=bool(ok), ro=rollout_of.get(),
                g=group_of.get(), turn=len(reqs) if reqs is not None else None, sub=sub_index(), a=attrs or None)  # fmt: skip
    except Exception:
        log.errors += 1


def _write_wait(name, t0, t1, ok, attrs):
    """A task parked on something that is not a call (a teammate's message, an event, a future): a `twait` record,
    kept apart from tool calls by the builder and the viewer."""
    log = _LOG
    if log is None:
        return
    try:
        log.rec("twait", site=str(name), t0=t0, t1=t1, ok=bool(ok), ro=rollout_of.get(), g=group_of.get(),
                sub=sub_index(), src="span", a=attrs or None)  # fmt: skip
    except Exception:
        log.errors += 1


def set_tool_limit(n, pool="tools"):
    """Tell the profile how many tool calls can run at once (the size of the pool they share), for the viewer."""
    if _LOG is not None:
        _LOG.rec("tool_limit", pool=pool, n=int(n), t=time.time())


class ToolSpan:
    __slots__ = ("name", "t_queued", "t_start", "ok", "attrs", "parent", "open")

    def __init__(self, name, attrs, parent=None):
        self.name, self.attrs = name, attrs
        self.parent, self.open = parent, True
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


KINDS = ("call", "wait")


@contextlib.contextmanager
def tool_span(name, kind="call", **attrs):
    """Time one tool call. Works in sync and async code, and across `asyncio.to_thread` (the context is copied).

    `kind="wait"`: the span is not a call. The task is parked until something else happens (a teammate's message, an
    event, the result of another task). It is recorded as a task wait: it holds no slot, counts in no tool total, and
    the profile shows it as a share of task time under the name given. `started()` has no meaning for it."""
    if kind not in KINDS:
        raise ValueError(f"tool_span(kind={kind!r}): kind is 'call' or 'wait'")
    if _LOG is None:
        yield _NOOP
        return
    if kind == "wait":
        # not pushed on the manual stack: a wait covers no automatic record, and nests under nothing
        sp = ToolSpan(name, attrs)
        try:
            yield sp
        except BaseException as e:
            sp.ok = False
            sp.attrs.setdefault("error", type(e).__name__)
            raise
        finally:
            sp.open = False
            _write_wait(sp.name, sp.t_queued, time.time(), sp.ok, sp.attrs)
        return
    sp = ToolSpan(name, attrs, manual.get())
    manual.set(sp)
    try:
        yield sp
    except BaseException as e:
        sp.ok = False
        sp.attrs.setdefault("error", type(e).__name__)
        raise
    finally:
        sp.open = False
        if manual.get() is sp:  # not the case when the span is left in another context than it was entered in
            manual.set(sp.parent)
        t1 = time.time()
        if sp.parent is not None and sp.parent.open:
            sp.attrs["nested"] = 1  # a span inside another span: the outer one already covers this time
        record_tool(sp.name, sp.t_queued, sp.t_start if sp.t_start is not None else sp.t_queued, t1, sp.ok, **sp.attrs)


def traced(name=None, **attrs):
    """Decorator form of `tool_span`: one span per call of the function, named after it unless `name` is given.
    Works with and without parentheses.

        @traced
        def get_price(item): ...

        @traced(db="inventory")
        def get_stock(item): ...
    """
    import functools
    import inspect

    if callable(name):  # used as a bare `@traced`
        return traced()(name)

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
