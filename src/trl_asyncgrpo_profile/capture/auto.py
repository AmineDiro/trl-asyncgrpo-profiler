"""
Automatic capture in the rollout child: what a rollout does between generation requests, recorded without any call
to `tool_span` in the user's code.

While a capture is active these are patched in the rollout child (and only there), one group per layer:

- `threads`: `BaseEventLoop.run_in_executor` (so also `asyncio.to_thread`). One tool record per call, named after the
  function (`module.qualname`), with the time queued for a worker thread and the time running. An executor that is
  not a thread pool gets the function unchanged and one record from submit to done.
- `waits`: `asyncio.Semaphore.__init__/acquire/release`, `asyncio.Lock.__init__/acquire`, `asyncio.Condition.wait`,
  `asyncio.Queue.get/put`. Waits longer than a threshold inside a rollout become `wait` records; semaphores remember
  where they were created and how many permits they started with; each task's held permits are tracked, so a thread
  call started while holding permits is attributed to that semaphore as its pool (`pool`, `slots`), and the wait for
  those permits counts as the call's waiting time.
- `lag`: a heartbeat task writes a `lag` record each time the event loop wakes it late (in an OpenEnv server also an
  `lcpu` record a second: the CPU time of the loop's thread), and its watchdog thread a `stall` record with the loop
  thread's stacks, the running task and the thread's CPU / run delay during the stall (capture/stalls.py).
- `http` (opt-in): `aiohttp.ClientSession._request` and `httpx.AsyncClient.send`, one record per request to a host
  other than the vLLM server.
- `subprocess` (opt-in): `asyncio.create_subprocess_exec/shell`, one record per subprocess, until it exits.
- `wrap` (opt-in): the reward functions and the environments' `reset` / `get_reward` handed to the trainer.
- `sandbox`: Harbor sandboxes and trials, OpenEnv sessions (capture/sandbox.py), once those are imported.

Rules every hook follows: the wrapped call runs exactly once, with its own arguments, return value and exceptions;
the bookkeeping around it sits in `try/except` and can only add to an error counter; with no capture active the
wrappers pass straight through. Records made while a manual `tool_span` is open in the same context are skipped (and
counted). `restore()` puts back every attribute that is still the one installed here.
"""

import asyncio
import concurrent.futures
import contextvars
import functools
import inspect
import os
import re
import sys
import threading
import time
import weakref
from urllib.parse import urlparse

from . import tools as T


LAYERS = ("threads", "waits", "lag", "http", "subprocess", "wrap", "tasks", "sandbox")
# what `auto=True` turns on: the layers that have run under TRL, and `sandbox`, which does nothing unless Harbor,
# OpenEnv or harbor_env is imported (capture/sandbox.py)
DEFAULT_LAYERS = ("threads", "waits", "lag", "sandbox")
WAIT_THRESHOLD_S = 0.005
LAG_THRESHOLD_S = 0.05
MAX_RECORDS_PER_S = 500  # per record name (function, wait site, host): one hot name cannot crowd out the others
MAX_RECORDS_PER_S_TOTAL = 2000  # over all automatic records
MAX_NAMES = 4096  # rate-cap buckets kept; beyond this the table is emptied
TASK_SAMPLE_PERIOD_S = 1.0
ENV_METHODS = ("reset", "get_reward")  # the environment methods TRL calls by name; the others are tools

_STATE = None
_HERE = os.path.dirname(os.path.abspath(__file__))
# .covered: the call running in this thread is already being recorded by the thread layer
# .call: name of the thread call running in this thread (a record made inside it is a detail of that call)
_TL = threading.local()


def resolve_layers(auto):
    """`profile(auto=...)` to a tuple of layer names. True: the default layers. False or None: none. Or a list of
    layer names. Unknown names raise."""
    if auto is True:
        return DEFAULT_LAYERS
    if auto is False or auto is None:
        return ()
    if isinstance(auto, (str, dict)):
        raise ValueError(f"auto={auto!r}: pass True, False or a list of layer names. Layers: {', '.join(LAYERS)}")
    names = list(auto)
    unknown = [k for k in names if k not in LAYERS]
    if unknown:
        raise ValueError(f"unknown automatic capture layer(s) {unknown}. Layers: {', '.join(LAYERS)}")
    return tuple(k for k in LAYERS if k in names)


class _State:
    def __init__(self, layers, vllm_url):
        self.layers = set(layers)
        self.vllm = _host_key(vllm_url) if vllm_url else None
        self.undo = []  # (object, attribute, original, ours)
        self.tasks = weakref.WeakKeyDictionary()  # task -> {id(sem): [sem, permits held, t asked, waited, used]}
        self.cost_s = 0.0  # time spent in the hooks' own bookkeeping
        self.counts = {"thread_calls": 0, "acquires": 0, "waits": 0, "http": 0, "subprocess": 0, "wrapped_calls": 0,
                       "records": 0, "dropped_rate_cap": 0, "dropped_global_cap": 0, "skipped_under_manual_span": 0,
                       "skipped_trl_tool": 0, "hook_errors": 0, "not_restored": 0, "task_samples": 0}  # fmt: skip
        self.buckets = {}  # record name -> [second, count]
        self.total = [0.0, 0]  # [second, count] over all names
        self.pools = {}  # pool label -> size already written as a tool_limit record
        self.lag_max = 0.0
        self.hb_loops = weakref.WeakSet()  # event loops that run `heartbeat`
        self.status = {}


def state():
    return _STATE


def _err(st):
    try:
        st.counts["hook_errors"] += 1
        log = T._LOG
        if log is not None:
            log.errors += 1
    except Exception:
        pass


def _allow(st, name):
    """Rate caps: MAX_RECORDS_PER_S records per name and MAX_RECORDS_PER_S_TOTAL over all names in any one second;
    the rest are counted and dropped, so a tight loop of tiny calls cannot flood the log."""
    now = time.time()
    tot = st.total
    if now - tot[0] >= 1.0:
        tot[0], tot[1] = now, 0
    b = st.buckets.get(name)
    if b is None or now - b[0] >= 1.0:
        if b is None and len(st.buckets) >= MAX_NAMES:
            st.buckets.clear()
        b = st.buckets[name] = [now, 0]
    b[1] += 1
    if b[1] > MAX_RECORDS_PER_S:
        st.counts["dropped_rate_cap"] += 1
        return False
    tot[1] += 1
    if tot[1] > MAX_RECORDS_PER_S_TOTAL:
        st.counts["dropped_global_cap"] += 1
        return False
    st.counts["records"] += 1
    return True


def _site(depth):
    """file:line of the first frame outside asyncio and this package, starting `depth` frames up."""
    try:
        f = sys._getframe(depth)
        while f is not None:
            fn = f.f_code.co_filename
            if "asyncio" not in fn.replace("\\", "/").split("/")[-2:][0] and not fn.startswith(_HERE):
                return f"{os.path.basename(fn)}:{f.f_lineno}"
            f = f.f_back
    except Exception:
        pass
    return "?"


def _unwrap(func):
    """What a callable really runs: looks through functools.partial and Context.run."""
    f = func
    for _ in range(8):
        if isinstance(f, functools.partial):
            inner = f.func
            if getattr(inner, "__name__", "") == "run" and isinstance(getattr(inner, "__self__", None), contextvars.Context) and f.args:
                f = f.args[0]
            else:
                f = inner
        else:
            break
    return f


def name_of(func):
    """`module.qualname` of what a callable really runs."""
    f = _unwrap(func)
    mod = getattr(f, "__module__", None) or ""
    qn = getattr(f, "__qualname__", None) or getattr(f, "__name__", None) or type(f).__name__
    return f"{mod}.{qn}" if mod and mod != "builtins" else qn


def is_async_callable(fn):
    """Whether calling `fn` returns a coroutine: a coroutine function, a partial of one, or an instance whose
    `__call__` is one (the forms TRL accepts for reward functions)."""
    f = _unwrap(fn)
    return inspect.iscoroutinefunction(f) or inspect.iscoroutinefunction(getattr(f, "__call__", None))


def _cur_task():
    try:
        return asyncio.current_task()
    except RuntimeError:
        return None


def _ctx():
    reqs = T.turn_reqs.get()
    return T.rollout_of.get(), T.group_of.get(), (len(reqs) if reqs is not None else None), T.sub_index()


def _sem_label(sem):
    n = getattr(sem, "_ag_n", None)
    return f"Semaphore({n if n is not None else '?'}) created at {getattr(sem, '_ag_site', '?')}"


def _sem_pool(st, attrs):
    """If the current task holds semaphore permits, make the semaphore it holds most permits of the call's pool.
    Returns the time the task asked for those permits when it had to wait for them and no call has used that wait
    yet, else None."""
    task = _cur_task()
    held = st.tasks.get(task) if task is not None else None
    if not held:
        return None
    e = max(held.values(), key=lambda e: e[1])
    sem = e[0]
    label = _sem_label(sem)
    n = getattr(sem, "_ag_n", None)
    if n and st.pools.get(label) != n:
        st.pools[label] = n
        T._LOG.rec("tool_limit", pool=label, n=int(n), t=time.time(), auto=True)
    attrs["pool"], attrs["slots"] = label, e[1]
    first, e[4] = not e[4], True
    return e[2] if first and e[3] else None


def _executor_pool(st, ex, attrs):
    """A thread-pool call that went through no semaphore is limited by its executor: the pool is the executor, its
    size is `max_workers`. A call made while holding semaphore permits keeps the semaphore as its pool."""
    if "pool" in attrs or ex is None:
        return
    n = getattr(ex, "_max_workers", None)
    if not n:
        return
    label = f"thread pool {getattr(ex, '_thread_name_prefix', '') or 'unnamed'} ({n} threads)"
    if st.pools.get(label) != n:
        st.pools[label] = n
        T._LOG.rec("tool_limit", pool=label, n=int(n), t=time.time(), auto=True)
    attrs["pool"] = label


def _emit(st, name, tq, t0, t1, ok, ctx, attrs, cov):
    """One automatic record. `cov`: the cover marker of the call it was made under, read when the call started."""
    log = T._LOG
    if log is None:
        return
    T.cover_note(cov, attrs, tq, t0)
    if not _allow(st, name):
        return
    log.rec("tool", name=name, tq=tq, t0=t0, t1=t1, ok=bool(ok), ro=ctx[0], g=ctx[1], turn=ctx[2], sub=ctx[3], a=attrs)


def _active():
    return _STATE is not None and T._LOG is not None


def _patch(obj, attr, new):
    old = getattr(obj, attr)
    setattr(obj, attr, new)
    _STATE.undo.append((obj, attr, old, new))
    return old


# ------------------------------------------------------------------------------------------------- threads
SKIP_THREAD_NAMES = ("socket.getaddrinfo", "socket.getnameinfo")
_NO_SPLIT = [None, None]  # executors that are not thread pools: no start time, the whole call counts as running


def _thread_plan(st, func):
    """None when the call is not recorded here, else what the done callback needs."""
    c0 = time.perf_counter()
    inner = _unwrap(func)
    if getattr(inner, "_ag_tool", False):
        # TRL handing a tool to its thread pool: that call is recorded by the wrapper around the tool
        st.counts["skipped_trl_tool"] += 1
        return None
    name = name_of(inner)
    if name in SKIP_THREAD_NAMES:
        return None
    if T.manual_open():
        st.counts["skipped_under_manual_span"] += 1
        return None
    st.counts["thread_calls"] += 1
    attrs = {"src": "thread"}
    wrapped = getattr(inner, "_ag_wrapped", None)  # a reward function or environment method wrapped by the wrap layer
    if wrapped is not None:
        name, attrs["src"] = wrapped
    tq = time.time()
    asked = _sem_pool(st, attrs)
    if asked is not None:
        tq = min(tq, asked)  # the wait for the permits is this call's waiting time
    st.cost_s += time.perf_counter() - c0
    return name, attrs, tq, _ctx(), T.cover.get(), wrapped is not None


def _thread_done(st, plan, box, fut):
    try:
        c0 = time.perf_counter()
        name, attrs, tq, ctx, cov, _ = plan
        t1 = box[1] if box[1] is not None else time.time()  # stamped in the worker: no event-loop delay in it
        t0 = box[0] if box[0] is not None else (tq if box is _NO_SPLIT else t1)
        cancelled = fut.cancelled()
        err = None if cancelled else fut.exception()
        if cancelled:
            attrs["error"] = "cancelled"
        elif err is not None:
            attrs["error"] = type(err).__name__  # the type only: a message can carry a URL, a key, a host name
        _emit(st, name, tq, t0, t1, err is None and not cancelled, ctx, attrs, cov)
        st.cost_s += time.perf_counter() - c0
    except Exception:
        _err(st)


def _install_threads():
    from asyncio import base_events

    orig = base_events.BaseEventLoop.run_in_executor
    TPE = concurrent.futures.ThreadPoolExecutor

    def run_in_executor(self, executor, func, *args):
        st = _STATE
        if st is None or T._LOG is None:
            return orig(self, executor, func, *args)
        plan = None
        try:
            plan = _thread_plan(st, func)
        except Exception:
            _err(st)
        if plan is None:
            return orig(self, executor, func, *args)
        if executor is None or isinstance(executor, TPE):
            box = [None, None]
            covered = plan[5]
            ctx = contextvars.copy_context()  # the caller's context, so code in the thread sees its rollout

            def timed(*a):
                box[0] = time.time()
                if covered:
                    _TL.covered = True
                _TL.call = plan[0]
                try:
                    return ctx.run(func, *a)
                finally:
                    _TL.call = None
                    if covered:
                        _TL.covered = False
                    box[1] = time.time()

            fut = orig(self, executor, timed, *args)
            try:
                _executor_pool(st, executor if executor is not None else getattr(self, "_default_executor", None), plan[1])
            except Exception:
                _err(st)
        else:
            # a process pool or any other executor: the function must reach it untouched (it may be pickled)
            box = _NO_SPLIT
            fut = orig(self, executor, func, *args)
        try:
            fut.add_done_callback(functools.partial(_thread_done, st, plan, box))
        except Exception:
            _err(st)
        return fut

    _patch(base_events.BaseEventLoop, "run_in_executor", run_in_executor)


# --------------------------------------------------------------------------------------------------- waits
def _wait_record(st, what, obj, t0, waiters, by_caller=False):
    try:
        t1 = time.time()
        if t1 - t0 < WAIT_THRESHOLD_S or T.rollout_of.get() is None:
            return
        log = T._LOG
        if log is None:
            return
        st.counts["waits"] += 1
        site = _site(3) if by_caller else getattr(obj, "_ag_site", None) or "?"
        if not _allow(st, what + site):
            return
        ctx = _ctx()
        log.rec("wait", what=what, site=site, n=getattr(obj, "_ag_n", None), t0=t0, t1=t1, waiters=waiters,
                ro=ctx[0], g=ctx[1], turn=ctx[2], sub=ctx[3])  # fmt: skip
    except Exception:
        _err(st)


def _sem_before(st, sem):
    st.counts["acquires"] += 1
    return time.time(), sem.locked(), len(getattr(sem, "_waiters", None) or ())


def _sem_after(st, sem, pre):
    c0 = time.perf_counter()
    t_asked, waited, waiters = pre
    task = _cur_task()
    if task is not None:
        held = st.tasks.get(task)
        if held is None:
            held = st.tasks[task] = {}
        e = held.get(id(sem))
        if e is None:
            # the time asked is kept per semaphore, and only for the permits held now: a wait on something else, or
            # an earlier one, never becomes the waiting time of a call made under this semaphore
            held[id(sem)] = [sem, 1, t_asked, waited, False]
        else:
            e[1] += 1
            e[3] = e[3] or waited
    if waited:
        _wait_record(st, "Semaphore", sem, t_asked, waiters)
    st.cost_s += time.perf_counter() - c0


def _sem_release(st, sem):
    task = _cur_task()
    held = st.tasks.get(task) if task is not None else None
    if held:
        e = held.get(id(sem))
        if e is not None:
            e[1] -= 1
            if e[1] <= 0:
                del held[id(sem)]


def _install_waits():
    Sem, Lock, Cond, Queue = asyncio.Semaphore, asyncio.Lock, asyncio.Condition, asyncio.Queue
    sem_init, sem_acquire, sem_release = Sem.__init__, Sem.acquire, Sem.release

    def init(self, value=1, *a, **kw):
        sem_init(self, value, *a, **kw)
        try:
            self._ag_n = value
            self._ag_site = _site(2)
        except Exception:
            pass

    async def acquire(self):
        st = _STATE
        if st is None or T._LOG is None:
            return await sem_acquire(self)
        pre = None
        try:
            pre = _sem_before(st, self)
        except Exception:
            _err(st)
        out = await sem_acquire(self)
        if pre is not None:
            try:
                _sem_after(st, self, pre)
            except Exception:
                _err(st)
        return out

    def release(self):
        st = _STATE
        if st is not None:
            try:
                _sem_release(st, self)
            except Exception:
                _err(st)
        return sem_release(self)

    _patch(Sem, "__init__", init)
    _patch(Sem, "acquire", acquire)
    _patch(Sem, "release", release)

    lock_init, lock_acquire = Lock.__init__, Lock.acquire

    def linit(self, *a, **kw):
        lock_init(self, *a, **kw)
        try:
            self._ag_site = _site(2)
        except Exception:
            pass

    async def lacquire(self):
        st = _STATE
        if st is None or T._LOG is None or not self.locked():
            return await lock_acquire(self)
        t0 = time.time()
        waiters = len(getattr(self, "_waiters", None) or ())
        out = await lock_acquire(self)
        _wait_record(st, "Lock", self, t0, waiters)
        return out

    _patch(Lock, "__init__", linit)
    _patch(Lock, "acquire", lacquire)

    cond_wait = Cond.wait

    async def cwait(self):
        st = _STATE
        if st is None or T._LOG is None:
            return await cond_wait(self)
        t0 = time.time()
        out = await cond_wait(self)
        _wait_record(st, "Condition", self, t0, len(getattr(self, "_waiters", None) or ()), by_caller=True)
        return out

    _patch(Cond, "wait", cwait)

    q_get, q_put = Queue.get, Queue.put

    async def get(self):
        st = _STATE
        if st is None or T._LOG is None or not self.empty():
            return await q_get(self)
        t0 = time.time()
        out = await q_get(self)
        _wait_record(st, "Queue.get", self, t0, len(getattr(self, "_getters", None) or ()), by_caller=True)
        return out

    async def put(self, item):
        st = _STATE
        if st is None or T._LOG is None or not self.full():
            return await q_put(self, item)
        t0 = time.time()
        out = await q_put(self, item)
        _wait_record(st, "Queue.put", self, t0, len(getattr(self, "_putters", None) or ()), by_caller=True)
        return out

    _patch(Queue, "get", get)
    _patch(Queue, "put", put)


# ---------------------------------------------------------------------------------------------------- http
_ID_SEGMENT = re.compile(r"^(\d+|[0-9a-fA-F]{8,}|[0-9a-fA-F]{8}-[0-9a-fA-F-]{27}|.{40,})$")


def _host_key(url):
    """`host:port` of a URL, with the names of this machine folded into one."""
    u = urlparse(str(url))
    host = (u.hostname or "").lower()
    if host in ("127.0.0.1", "0.0.0.0", "::1"):
        host = "localhost"
    return f"{host}:{u.port}" if u.port else host


def _http_plan(st, method, url):
    key = _host_key(url)
    if key == st.vllm:
        return None
    if T.manual_open():
        st.counts["skipped_under_manual_span"] += 1
        return None
    st.counts["http"] += 1
    path = "/".join("{id}" if _ID_SEGMENT.match(s) else s for s in urlparse(str(url)).path.split("/")[:6])
    # the name has no path: ids in paths would make one name per id, which no rate cap can bound
    return f"http {str(method).upper()} {key}", {"src": "http", "path": path[:200]}, time.time(), _ctx(), T.cover.get()


def _http_done(st, plan, status, exc):
    try:
        name, attrs, t0, ctx, cov = plan
        if exc is not None:
            attrs["error"] = type(exc).__name__
        if status is not None:
            attrs["status"] = status
        _emit(st, name, t0, t0, time.time(), exc is None and status is not None and status < 400, ctx, attrs, cov)
    except Exception:
        _err(st)


def _http_wrapper(orig, method_of, url_of, status_attr):
    async def send(self, *args, **kw):
        st = _STATE
        plan = None
        if st is not None and T._LOG is not None:
            try:
                plan = _http_plan(st, method_of(args, kw), url_of(args, kw))
            except Exception:
                _err(st)
        if plan is None:
            return await orig(self, *args, **kw)
        try:
            resp = await orig(self, *args, **kw)
        except BaseException as e:
            _http_done(st, plan, None, e)
            raise
        _http_done(st, plan, getattr(resp, status_attr, None), None)
        return resp

    return send


def _install_http():
    ok = False
    try:
        import aiohttp

        # the record ends when the response headers arrive: the caller reads the body afterwards
        new = _http_wrapper(aiohttp.ClientSession._request, lambda a, kw: a[0] if a else kw.get("method"),
                            lambda a, kw: a[1] if len(a) > 1 else kw.get("str_or_url"), "status")  # fmt: skip
        _patch(aiohttp.ClientSession, "_request", new)
        _STATE.status["http_aiohttp"] = "ok"
        ok = True
    except Exception as e:  # noqa: BLE001
        _STATE.status["http_aiohttp"] = f"off: {e!r}"
    if "httpx" not in sys.modules:
        _STATE.status["http_httpx"] = "off: httpx was not imported when the rollout loop was built"
    else:
        try:
            import httpx

            req = lambda a, kw: a[0] if a else kw.get("request")  # noqa: E731
            new = _http_wrapper(httpx.AsyncClient.send, lambda a, kw: req(a, kw).method, lambda a, kw: req(a, kw).url, "status_code")
            _patch(httpx.AsyncClient, "send", new)
            _STATE.status["http_httpx"] = "ok"
            ok = True
        except Exception as e:  # noqa: BLE001
            _STATE.status["http_httpx"] = f"off: {e!r}"
    _STATE.status["http"] = "ok" if ok else "off: no client patched"


# ---------------------------------------------------------------------------------------------- subprocess
def _subprocess_plan(st, args, kw):
    if T.manual_open():
        st.counts["skipped_under_manual_span"] += 1
        return None
    st.counts["subprocess"] += 1
    prog = args[0] if args else kw.get("program", kw.get("cmd", "?"))
    words = os.fsdecode(prog).split() if isinstance(prog, (str, bytes, os.PathLike)) else []
    return "subprocess " + (os.path.basename(words[0]) if words else "?"), {"src": "subprocess"}, time.time(), _ctx(), T.cover.get()


async def _subprocess_watch(st, plan, proc):
    try:
        rc = await proc.wait()
        name, attrs, t0, ctx, cov = plan
        attrs["returncode"] = rc
        _emit(st, name, t0, t0, time.time(), rc == 0, ctx, attrs, cov)
    except Exception:
        _err(st)


def _install_subprocess():
    def wrap(orig):
        async def create(*args, **kw):
            st = _STATE
            plan = None
            if st is not None and T._LOG is not None:
                try:
                    plan = _subprocess_plan(st, args, kw)
                except Exception:
                    _err(st)
            proc = await orig(*args, **kw)
            if plan is not None:
                try:
                    asyncio.ensure_future(_subprocess_watch(st, plan, proc))  # the record ends when the process exits
                except Exception:
                    _err(st)
            return proc

        return create

    _patch(asyncio, "create_subprocess_exec", wrap(asyncio.create_subprocess_exec))
    _patch(asyncio, "create_subprocess_shell", wrap(asyncio.create_subprocess_shell))


# -------------------------------------------------------------------------------------------- wrap callables
def timed_callable(fn, name, src="wrap"):
    """`fn` with one tool record per call. Keeps `fn`'s name and whether calling it returns a coroutine. A sync
    callable that the thread layer is already recording (TRL runs sync reward functions and environment methods in
    threads) is recorded there, under `name`, and not a second time here."""
    if is_async_callable(fn):

        @functools.wraps(fn)
        async def wrapper(*a, **kw):
            st = _STATE
            if st is None or T._LOG is None or T.manual_open():
                return await fn(*a, **kw)
            marker, t0, ctx, cov = None, time.time(), None, None
            try:
                st.counts["wrapped_calls"] += 1
                ctx, cov = _ctx(), T.cover.get()
                marker = T.new_cover(name)
                T.cover.set(marker)  # records made inside (thread calls, tool spans) are tied to this call
            except Exception:
                _err(st)
            ok = False
            try:
                out = await fn(*a, **kw)
                ok = True
                return out
            finally:
                try:
                    if marker is not None:
                        T.cover.set(cov)
                        _emit(st, name, t0, t0, time.time(), ok, ctx, T.cover_attrs(marker, {"src": src}), cov)
                except Exception:
                    _err(st)

    else:

        @functools.wraps(fn)
        def wrapper(*a, **kw):
            st = _STATE
            if st is None or T._LOG is None or getattr(_TL, "covered", False) or T.manual_open():
                return fn(*a, **kw)
            t0, ctx, cov = time.time(), None, None
            try:
                st.counts["wrapped_calls"] += 1
                ctx, cov = _ctx(), T.cover.get()
            except Exception:
                _err(st)
            ok = False
            try:
                out = fn(*a, **kw)
                ok = True
                return out
            finally:
                try:
                    if ctx is not None:
                        _emit(st, name, t0, t0, time.time(), ok, ctx, {"src": src}, cov)
                except Exception:
                    _err(st)

        wrapper._ag_wrapped = (name, src)
    return wrapper


def _wrap_env(env):
    for meth in ENV_METHODS:
        fn = getattr(env, meth, None)
        if callable(fn) and not hasattr(fn, "_ag_env"):
            try:
                new = timed_callable(fn, f"env {type(env).__name__}.{meth}", "env")
                new._ag_env = True
                setattr(env, meth, new)
            except Exception:
                pass
    return env


def wrap_loop_objects(loop):
    """Reward functions and environments the user handed to the trainer. Tool callables are timed where TRL calls
    them (`_execute_tool_calls`)."""
    out = {}
    try:
        funcs = getattr(loop, "reward_funcs", None)
        if funcs:
            for i, f in enumerate(list(funcs)):
                funcs[i] = timed_callable(f, "reward " + name_of(f), "reward")
            out["reward_funcs"] = f"ok: {len(funcs)}"
        else:
            out["reward_funcs"] = "off: none passed"
    except Exception as e:  # noqa: BLE001
        out["reward_funcs"] = f"off: {e!r}"
    try:
        facs = getattr(loop, "environment_factories", None)
        if facs:
            for key, factory in list(facs.items()):
                facs[key] = functools.partial(lambda factory, *a, **kw: _wrap_env(factory(*a, **kw)), factory)
            # the instances TRL built while it probed the environments, before this ran
            for envs in (getattr(loop, "_environment_pool", None) or {}).values():
                for env in envs:
                    _wrap_env(env)
            out["environments"] = f"ok: {len(facs)}"
        else:
            out["environments"] = "off: no environment_factory"
    except Exception as e:  # noqa: BLE001
        out["environments"] = f"off: {e!r}"
    return out


# ------------------------------------------------------------------------------------------------ loop lag
async def heartbeat(period=0.1, cpu_every=None):
    """How late the event loop wakes a sleeping task: time the loop was blocked by code that did not yield. Each late
    wake-up is written as a `lag` record covering the time the loop was blocked. `cpu_every` (seconds): also an `lcpu`
    record that often, the CPU time the loop's thread used (`cpu`) between `t0` and `t1`. A watchdog thread writes one
    `stall` record per late wake-up with the loop thread's stacks and CPU split during it (capture/stalls.py)."""
    from . import stalls

    st = _STATE
    c0, w0 = time.thread_time(), time.time()

    def write(rec):
        log = T._LOG
        if log is not None and _STATE is st:
            log.rec("stall", **rec)

    log = T._LOG
    watch = stalls.Watch(asyncio.get_running_loop(), period, LAG_THRESHOLD_S, write, (log.out, log.lane) if log is not None else None)
    if st is not None:
        st.status.setdefault("stall_dumps", watch.status)
    try:
        while _STATE is st and st is not None:
            t = time.perf_counter()
            watch.arm(t + period)
            await asyncio.sleep(period)
            try:
                now = time.perf_counter()
                lag = now - t - period
                if lag > st.lag_max:
                    st.lag_max = lag
                log = T._LOG
                if lag >= LAG_THRESHOLD_S and log is not None:
                    wall = time.time()
                    log.rec("lag", t0=wall - lag, t1=wall)
                    watch.woke(wall - lag, wall)
                if cpu_every is not None and log is not None and time.time() - w0 >= cpu_every:
                    c1, w1 = time.thread_time(), time.time()
                    log.rec("lcpu", t0=w0, t1=w1, cpu=round(c1 - c0, 4))
                    c0, w0 = c1, w1
            except Exception:
                _err(st)
    finally:
        watch.stop()


def _start_heartbeat():
    """`heartbeat` on the running event loop, once per loop.

    Only hooks the process's main-thread loop by default (set AGPROF_ALL_LOOPS=1 to hook background loops too):
    libraries like OpenEnv's SyncEnvClient spawn one private event-loop thread per concurrent session, which would
    otherwise create N redundant watchdog threads with no py-spy companion and multiply every GIL stall by N."""
    st, loop = _STATE, asyncio.get_running_loop()
    if st is None or loop in st.hb_loops:
        return
    if os.environ.get("AGPROF_ALL_LOOPS") != "1" and threading.current_thread() is not threading.main_thread():
        return
    st.hb_loops.add(loop)
    # in an empty context: it belongs to no rollout
    contextvars.Context().run(asyncio.ensure_future, heartbeat())


def _install_lag():
    """`heartbeat` on every event loop the rollout process runs, whoever starts it: asyncio.run and run_until_complete
    go through run_forever, on the stdlib loop and on uvloop's."""
    classes = [asyncio.BaseEventLoop]
    try:
        import uvloop

        classes.append(uvloop.Loop)
    except ImportError:
        pass
    for cls in classes:

        def run_forever(self, _orig=cls.run_forever):
            self.call_soon(_start_heartbeat)
            return _orig(self)

        _patch(cls, "run_forever", functools.update_wrapper(run_forever, cls.run_forever))


# ------------------------------------------------------------------------------------------- task sampler
_LIB_DIRS = (os.path.dirname(os.path.abspath(os.__file__)), _HERE)
_IS_LIB = {}  # file name -> whether it is the standard library, an installed package or this package


def _is_lib(fn):
    v = _IS_LIB.get(fn)
    if v is None:
        v = _IS_LIB[fn] = "site-packages" in fn or "dist-packages" in fn or fn.startswith(_LIB_DIRS) or fn.startswith("<")
    return v


def task_site(task):
    """Where a suspended task waits, as the innermost frame of its coroutine chain that is not library code (the
    standard library, an installed package, this package): `Board.idle (team.py:207)`. '?' when every frame is."""
    c, best = task.get_coro(), None
    for _ in range(64):
        f = getattr(c, "cr_frame", None) or getattr(c, "gi_frame", None) or getattr(c, "ag_frame", None)
        if f is None:
            break
        if not _is_lib(f.f_code.co_filename):
            best = f
        c = getattr(c, "cr_await", None) or getattr(c, "gi_yieldfrom", None) or getattr(c, "ag_await", None)
        if c is None:
            break
    if best is None:
        return "?"
    code = best.f_code
    return f"{getattr(code, 'co_qualname', code.co_name)} ({os.path.basename(code.co_filename)}:{best.f_lineno})"


def _task_states():
    """[(task, rollout, group, where, subs, names)] for the tasks that belong to a rollout right now."""
    out = []
    me = asyncio.current_task()
    for task in asyncio.all_tasks():
        if task is me or task.done():
            continue
        ctx = task.get_context()
        ro = ctx.get(T.rollout_of)
        if ro is None:
            continue
        out.append((task, ro, ctx.get(T.group_of), "generating" if ctx.get(T.in_turn) else task_site(task), ctx.get(T.subs), ctx.get(T.sub_names)))
    return out


def _end_wait(log, e, period):
    """One sampled wait: a task seen at the same place in `n` samples in a row. The times are widened by half a
    period on each side, so the length is about n periods: right on average, never exact."""
    task, ro, g, site, subs, t_first, t_last, n, names = e
    sub = subs.get(task) if subs is not None else None
    extra = {}
    if sub is not None:
        T.note_task_name(task, sub, names, ro)  # a name set after the task's last request or span is still picked up
    else:
        # a task that made no request and no span has no index: its name, if it has one, goes on the wait itself
        name = T.user_task_name(task)
        if name is not None:
            extra["tn"] = name
    log.rec("twait", site=site, t0=t_first - period / 2, t1=t_last + period / 2, ok=True, ro=ro, g=g, sub=sub, src="sampled", n=n, **extra)


async def task_sampler(period=TASK_SAMPLE_PERIOD_S):
    """What the tasks of the running rollouts are doing, once per `period`: one `tasks` record with a count per place,
    and one `twait` record per stretch a task stayed parked at one place outside a generation request. This is what
    shows a wait no patch can see: a future, an event, a sleep, a result another task computes."""
    st = _STATE
    open_waits = {}  # task -> [task, rollout, group, site, subs, first sample, last sample, samples, names]
    try:
        while _STATE is st and st is not None:
            await asyncio.sleep(period)
            try:
                c0 = time.perf_counter()
                log = T._LOG
                if log is not None:
                    now = time.time()
                    by, seen = {}, set()
                    for task, ro, g, where, subs, names in _task_states():
                        by[where] = by.get(where, 0) + 1
                        if where == "generating":
                            continue
                        seen.add(task)
                        e = open_waits.get(task)
                        if e is not None and e[3] == where:
                            e[6], e[7] = now, e[7] + 1
                        else:
                            if e is not None:
                                _end_wait(log, e, period)
                            open_waits[task] = [task, ro, g, where, subs, now, now, 1, names]
                    for task in [t for t in open_waits if t not in seen]:
                        _end_wait(log, open_waits.pop(task), period)
                    if by:
                        log.rec("tasks", t=now, by=by)
                st.cost_s += time.perf_counter() - c0
                st.counts["task_samples"] += 1
            except Exception:
                _err(st)
    finally:
        try:
            log = T._LOG
            for e in open_waits.values():  # the sampler is stopped while tasks are still parked
                if log is not None:
                    _end_wait(log, e, period)
        except Exception:
            _err(st)


# ----------------------------------------------------------------------------------------- install/restore
def install(layers, vllm_url=None):
    """Patch the layers named in `layers`. Safe to call before the capture's log exists: wrappers pass straight
    through until `tools._activate()` has been called, but semaphores created meanwhile remember where."""
    global _STATE
    if _STATE is not None:
        return _STATE
    _STATE = _State(layers, vllm_url)
    for layer, fn in (("threads", _install_threads), ("waits", _install_waits), ("lag", _install_lag), ("http", _install_http),
                      ("subprocess", _install_subprocess)):  # fmt: skip
        if layer not in _STATE.layers:
            _STATE.status[layer] = "off"
            continue
        try:
            fn()
            _STATE.status.setdefault(layer, "ok")
        except Exception as e:  # noqa: BLE001
            _STATE.status[layer] = f"off: {e!r}"
    _STATE.status["wrap"] = "ok" if "wrap" in _STATE.layers else "off"
    if "sandbox" in _STATE.layers:
        try:
            from . import sandbox

            sandbox.install()
            _STATE.status["sandbox"] = "ok"
        except Exception as e:  # noqa: BLE001
            _STATE.status["sandbox"] = f"off: {e!r}"
    else:
        _STATE.status["sandbox"] = "off"
    # the sampler reads each task's context, which asyncio exposes from Python 3.12
    has_ctx = hasattr(asyncio.Task, "get_context")
    _STATE.status["tasks"] = "off" if "tasks" not in _STATE.layers else "ok" if has_ctx else "off: needs Python 3.12 (Task.get_context)"
    return _STATE


def summary():
    st = _STATE
    if st is None:
        return None
    from . import sandbox

    return {"layers": dict(st.status), "counts": dict(st.counts), "cost_s": round(st.cost_s, 4), "lag_max_s": round(st.lag_max, 4),
            "sandbox": sandbox.summary(),
            "wait_threshold_s": WAIT_THRESHOLD_S, "max_records_per_s": MAX_RECORDS_PER_S,
            "max_records_per_s_total": MAX_RECORDS_PER_S_TOTAL, "t": time.time()}  # fmt: skip


def restore():
    """Put back every attribute that is still the one installed here. One that something else replaced since is left
    alone and counted: our wrapper under it passes straight through from now on. Returns the state it ended."""
    global _STATE
    st = _STATE
    if st is None:
        return None
    _STATE = None
    from . import sandbox

    sandbox.restore()
    for obj, attr, old, new in reversed(st.undo):
        try:
            if vars(obj).get(attr) is new:
                setattr(obj, attr, old)
            else:
                st.counts["not_restored"] += 1
        except Exception:
            pass
    return st
