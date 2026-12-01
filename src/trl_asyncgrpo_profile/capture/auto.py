"""
Automatic capture in the rollout child: what a rollout does between generation requests, recorded without any call
to `tool_span` in the user's code.

While a capture is active these are patched in the rollout child (and only there):

- `BaseEventLoop.run_in_executor` (so also `asyncio.to_thread`): one tool record per call, named after the function
  (`module.qualname`), with the time queued for a worker thread and the time running.
- `asyncio.Semaphore.__init__/acquire/release`, `asyncio.Lock.acquire`, `asyncio.Condition.wait`,
  `asyncio.Queue.get/put`: waits longer than a threshold inside a rollout become `wait` records; semaphores remember
  where they were created and how many permits they started with; each task's held permits are tracked, so a thread
  call started while holding permits is attributed to that semaphore as its pool (`pool`, `slots`), and the wait for
  the permits counts as the call's waiting time.
- `aiohttp.ClientSession._request` and `httpx.AsyncClient.send`: one record per request to a host other than the vLLM
  server.
- `asyncio.create_subprocess_exec/shell`: one record per subprocess, until it exits.
- a heartbeat task measures how late the event loop wakes it up (loop lag).

Records made while a manual `tool_span` is open in the same context are skipped (and counted), so a hand-instrumented
call is not counted twice. Everything is restored by `restore()`.
"""

import asyncio
import contextvars
import functools
import os
import sys
import time
import weakref
from urllib.parse import urlparse

from . import tools as T


LAYERS = ("threads", "waits", "http", "subprocess", "wrap", "lag")
WAIT_THRESHOLD_S = 0.005
MAX_RECORDS_PER_S = 500  # per record name (function, wait site, host): one hot name cannot crowd out the others

_STATE = None
_HERE = os.path.dirname(os.path.abspath(__file__))


class _State:
    def __init__(self, layers, vllm_url):
        self.layers = set(layers)
        self.vllm = urlparse(vllm_url).netloc if vllm_url else None
        self.undo = []
        self.tasks = weakref.WeakKeyDictionary()  # task -> {"held": {id(sem): count}, "sem": {id: sem}, "wait_t0": t}
        self.cost_s = 0.0  # time spent in the wrappers' own bookkeeping
        self.counts = {"thread_calls": 0, "acquires": 0, "waits": 0, "http": 0, "subprocess": 0, "wrapped_calls": 0,
                       "records": 0, "dropped_rate_cap": 0, "skipped_under_manual_span": 0}  # fmt: skip
        self.buckets = {}  # record name -> [second, count]
        self.pools = {}  # id(sem) -> label already announced with tool_limit
        self.lag_max = 0.0
        self.lag_sum = 0.0
        self.lag_n = 0
        self.status = {}


def state():
    return _STATE


def _allow(name):
    """Rate cap: at most MAX_RECORDS_PER_S automatic records per name in any one second; the rest are counted and
    dropped, so a tight loop of tiny calls cannot flood the log."""
    st = _STATE
    now = time.time()
    b = st.buckets.get(name)
    if b is None or now - b[0] >= 1.0:
        b = st.buckets[name] = [now, 0]
    b[1] += 1
    if b[1] > MAX_RECORDS_PER_S:
        st.counts["dropped_rate_cap"] += 1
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


def name_of(func):
    """`module.qualname` of what a callable really runs: looks through functools.partial and Context.run."""
    f = func
    for _ in range(8):
        if isinstance(f, functools.partial):
            inner = f.func
            if getattr(inner, "__name__", "") == "run" and isinstance(getattr(inner, "__self__", None), contextvars.Context) and f.args:
                f = f.args[0]
            else:
                f = inner
        elif hasattr(f, "__wrapped__") and not hasattr(f, "__qualname__"):
            f = f.__wrapped__
        else:
            break
    mod = getattr(f, "__module__", None) or ""
    qn = getattr(f, "__qualname__", None) or getattr(f, "__name__", None) or type(f).__name__
    return f"{mod}.{qn}" if mod and mod != "builtins" else qn


def _task_state():
    try:
        task = asyncio.current_task()
    except RuntimeError:
        return None
    if task is None:
        return None
    st = _STATE.tasks.get(task)
    if st is None:
        st = _STATE.tasks[task] = {"held": {}, "sem": {}, "wait_t0": None}
    return st


def _sem_label(sem):
    n = getattr(sem, "_ag_n", None)
    return f"Semaphore({n if n is not None else '?'}) created at {getattr(sem, '_ag_site', '?')}"


def _pool_of(ts):
    """The semaphore this task holds most permits of, as (label, permits held, initial permits), or None."""
    if not ts or not ts["held"]:
        return None
    key = max(ts["held"], key=ts["held"].get)
    sem = ts["sem"].get(key)
    if sem is None:
        return None
    label = _sem_label(sem)
    st = _STATE
    if key not in st.pools and getattr(sem, "_ag_n", None):
        st.pools[key] = label
        T._LOG.rec("tool_limit", pool=label, n=int(sem._ag_n), t=time.time(), auto=True)
    return label, ts["held"][key], getattr(sem, "_ag_n", None)


def _ctx():
    reqs = T.turn_reqs.get()
    return T.rollout_of.get(), T.group_of.get(), (len(reqs) if reqs is not None else None)


def _emit_tool(name, tq, t0, t1, ok, ctx, attrs):
    T._covered()
    if not _allow(name):
        return
    T._LOG.rec("tool", name=name, tq=tq, t0=t0, t1=t1, ok=bool(ok), ro=ctx[0], g=ctx[1], turn=ctx[2], a=attrs)


def _active():
    return _STATE is not None and T._LOG is not None


def _patch(obj, attr, new):
    old = getattr(obj, attr)
    setattr(obj, attr, new)
    _STATE.undo.append((obj, attr, old))
    return old


# ------------------------------------------------------------------------------------------------- threads
SKIP_THREAD_NAMES = ("socket.getaddrinfo", "socket.getnameinfo")


def _install_threads():
    from asyncio import base_events

    orig = base_events.BaseEventLoop.run_in_executor

    def run_in_executor(self, executor, func, *args):
        if not _active():
            return orig(self, executor, func, *args)
        st = _STATE
        c0 = time.perf_counter()
        name = name_of(func)
        if name in SKIP_THREAD_NAMES:
            return orig(self, executor, func, *args)
        if T.manual_depth.get() > 0 or getattr(getattr(func, "func", func), "_ag_tool", False):
            # under a manual span, or TRL handing a tool to its thread pool: that call is recorded where it is wrapped
            st.counts["skipped_under_manual_span"] += 1
            return orig(self, executor, func, *args)
        st.counts["thread_calls"] += 1
        ts = _task_state()
        pool = _pool_of(ts)
        tq = time.time()
        attrs = {"src": "thread"}
        if T.current_tool.get() is not None:
            attrs["tool"] = T.current_tool.get()
        if pool is not None:
            attrs["pool"], attrs["slots"] = pool[0], pool[1]
            if ts["wait_t0"] is not None:
                tq = min(tq, ts["wait_t0"])  # the wait for the permits is this call's waiting time
        if ts is not None:
            ts["wait_t0"] = None
        ctx = _ctx()
        box = [None]

        def timed(*a):
            box[0] = time.time()
            return func(*a)

        fut = orig(self, executor, timed, *args)

        def done(f):
            try:
                t1 = time.time()
                err = None if f.cancelled() else f.exception()
                if err is not None:
                    attrs["error"] = f"{type(err).__name__}: {err}"[:200]
                if f.cancelled():
                    attrs["error"] = "cancelled"
                _emit_tool(name, tq, box[0] if box[0] is not None else t1, t1, err is None and not f.cancelled(), ctx, attrs)
            except Exception:
                T._LOG.errors += 1

        fut.add_done_callback(done)
        st.cost_s += time.perf_counter() - c0
        return fut

    _patch(base_events.BaseEventLoop, "run_in_executor", run_in_executor)


# --------------------------------------------------------------------------------------------------- waits
def _wait_record(what, obj, t0, waiters, site=None):
    st = _STATE
    t1 = time.time()
    if t1 - t0 < WAIT_THRESHOLD_S or T.rollout_of.get() is None:
        return
    st.counts["waits"] += 1
    site = site or getattr(obj, "_ag_site", None) or "?"
    if not _allow(what + site):
        return
    ctx = _ctx()
    T._LOG.rec("wait", what=what, site=site, n=getattr(obj, "_ag_n", None),
               t0=t0, t1=t1, waiters=waiters, ro=ctx[0], g=ctx[1], turn=ctx[2])  # fmt: skip


def _install_waits():
    Sem, Lock, Cond, Queue = asyncio.Semaphore, asyncio.Lock, asyncio.Condition, asyncio.Queue
    sem_init, sem_acquire, sem_release = Sem.__init__, Sem.acquire, Sem.release

    def init(self, value=1, *a, **kw):
        sem_init(self, value, *a, **kw)
        self._ag_n = value
        self._ag_site = _site(2)

    async def acquire(self):
        if not _active():
            return await sem_acquire(self)
        st = _STATE
        c0 = time.perf_counter()
        st.counts["acquires"] += 1
        ts = _task_state()
        t0 = time.time()
        if ts is not None and ts["wait_t0"] is None:
            ts["wait_t0"] = t0
        would_wait = self.locked()
        waiters = len(getattr(self, "_waiters", None) or ())
        st.cost_s += time.perf_counter() - c0
        out = await sem_acquire(self)
        c0 = time.perf_counter()
        if ts is not None:
            key = id(self)
            ts["held"][key] = ts["held"].get(key, 0) + 1
            ts["sem"][key] = self
        if would_wait:
            _wait_record("Semaphore", self, t0, waiters)
        st.cost_s += time.perf_counter() - c0
        return out

    def release(self):
        if _active():
            ts = _task_state()
            if ts is not None:
                key = id(self)
                n = ts["held"].get(key, 0)
                if n <= 1:
                    ts["held"].pop(key, None)
                    ts["sem"].pop(key, None)
                else:
                    ts["held"][key] = n - 1
                if not ts["held"]:
                    ts["wait_t0"] = None
        return sem_release(self)

    _patch(Sem, "__init__", init)
    _patch(Sem, "acquire", acquire)
    _patch(Sem, "release", release)

    lock_init, lock_acquire = Lock.__init__, Lock.acquire

    def linit(self, *a, **kw):
        lock_init(self, *a, **kw)
        self._ag_site = _site(2)

    async def lacquire(self):
        if not _active() or not self.locked():
            return await lock_acquire(self)
        ts = _task_state()
        t0 = time.time()
        if ts is not None and ts["wait_t0"] is None:
            ts["wait_t0"] = t0
        waiters = len(getattr(self, "_waiters", None) or ())
        out = await lock_acquire(self)
        _wait_record("Lock", self, t0, waiters)
        return out

    _patch(Lock, "__init__", linit)
    _patch(Lock, "acquire", lacquire)

    cond_wait = Cond.wait

    async def cwait(self):
        if not _active():
            return await cond_wait(self)
        t0 = time.time()
        out = await cond_wait(self)
        _wait_record("Condition", self, t0, len(getattr(self, "_waiters", None) or ()), site=_site(2))
        return out

    _patch(Cond, "wait", cwait)

    q_get, q_put = Queue.get, Queue.put

    async def get(self):
        if not _active() or not self.empty():
            return await q_get(self)
        t0 = time.time()
        out = await q_get(self)
        _wait_record("Queue.get", self, t0, len(getattr(self, "_getters", None) or ()), site=_site(2))
        return out

    async def put(self, item):
        if not _active() or not self.full():
            return await q_put(self, item)
        t0 = time.time()
        out = await q_put(self, item)
        _wait_record("Queue.put", self, t0, len(getattr(self, "_putters", None) or ()), site=_site(2))
        return out

    _patch(Queue, "get", get)
    _patch(Queue, "put", put)


# ---------------------------------------------------------------------------------------------------- http
def _http_name(method, url):
    u = urlparse(str(url))
    seg = [s for s in u.path.split("/") if s][:2]
    return f"http {method} {u.netloc}/{'/'.join(seg)}", u.netloc


def _install_http():
    try:
        import aiohttp

        orig = aiohttp.ClientSession._request

        async def _request(self, method, str_or_url, **kw):
            if not _active():
                return await orig(self, method, str_or_url, **kw)
            name, host = _http_name(method, str_or_url)
            if host == _STATE.vllm or T.manual_depth.get() > 0:
                return await orig(self, method, str_or_url, **kw)
            _STATE.counts["http"] += 1
            t0, ctx, ok, attrs = time.time(), _ctx(), False, {"src": "http"}
            try:
                resp = await orig(self, method, str_or_url, **kw)
                attrs["status"] = resp.status
                ok = resp.status < 400
                return resp
            except BaseException as e:
                attrs["error"] = type(e).__name__
                raise
            finally:
                _emit_tool(name, t0, t0, time.time(), ok, ctx, attrs)

        _patch(aiohttp.ClientSession, "_request", _request)
        _STATE.status["http_aiohttp"] = "ok"
    except Exception as e:  # noqa: BLE001
        _STATE.status["http_aiohttp"] = f"off: {e!r}"
    if "httpx" not in sys.modules:
        _STATE.status["http_httpx"] = "off: httpx not imported"
        return
    try:
        import httpx

        osend = httpx.AsyncClient.send

        async def send(self, request, **kw):
            if not _active():
                return await osend(self, request, **kw)
            name, host = _http_name(request.method, request.url)
            if host == _STATE.vllm or T.manual_depth.get() > 0:
                return await osend(self, request, **kw)
            _STATE.counts["http"] += 1
            t0, ctx, ok, attrs = time.time(), _ctx(), False, {"src": "http"}
            try:
                resp = await osend(self, request, **kw)
                attrs["status"] = resp.status_code
                ok = resp.status_code < 400
                return resp
            except BaseException as e:
                attrs["error"] = type(e).__name__
                raise
            finally:
                _emit_tool(name, t0, t0, time.time(), ok, ctx, attrs)

        _patch(httpx.AsyncClient, "send", send)
        _STATE.status["http_httpx"] = "ok"
    except Exception as e:  # noqa: BLE001
        _STATE.status["http_httpx"] = f"off: {e!r}"


# ---------------------------------------------------------------------------------------------- subprocess
def _install_subprocess():
    def wrap(orig, name_from):
        async def create(*args, **kw):
            proc = await orig(*args, **kw)
            if _active() and T.manual_depth.get() == 0:
                _STATE.counts["subprocess"] += 1
                t0, ctx = time.time(), _ctx()
                name = "subprocess " + os.path.basename(str(name_from(args)).split()[0] if args else "?")

                async def watch():
                    try:
                        rc = await proc.wait()
                        _emit_tool(name, t0, t0, time.time(), rc == 0, ctx, {"src": "subprocess", "returncode": rc})
                    except Exception:
                        pass

                asyncio.ensure_future(watch())
            return proc

        return create

    _patch(asyncio, "create_subprocess_exec", wrap(asyncio.create_subprocess_exec, lambda a: a[0]))
    _patch(asyncio, "create_subprocess_shell", wrap(asyncio.create_subprocess_shell, lambda a: a[0]))


# -------------------------------------------------------------------------------------------- wrap callables
def timed_callable(fn, name, src="wrap"):
    """`fn` with one tool record per call. Keeps `fn`'s name and whether it is a coroutine function."""
    import inspect

    if inspect.iscoroutinefunction(fn):

        @functools.wraps(fn)
        async def wrapper(*a, **kw):
            if not _active() or T.manual_depth.get() > 0:
                return await fn(*a, **kw)
            _STATE.counts["wrapped_calls"] += 1
            t0, ctx, ok = time.time(), _ctx(), False
            try:
                out = await fn(*a, **kw)
                ok = True
                return out
            finally:
                _emit_tool(name, t0, t0, time.time(), ok, ctx, {"src": src})

    else:

        @functools.wraps(fn)
        def wrapper(*a, **kw):
            if not _active() or T.manual_depth.get() > 0:
                return fn(*a, **kw)
            _STATE.counts["wrapped_calls"] += 1
            t0, ctx, ok = time.time(), _ctx(), False
            try:
                out = fn(*a, **kw)
                ok = True
                return out
            finally:
                _emit_tool(name, t0, t0, time.time(), ok, ctx, {"src": src})

    return wrapper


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

                def make(factory=factory, key=key):
                    env = factory()
                    for meth in ("reset", "step", "get_reward", "close"):
                        fn = getattr(env, meth, None)
                        if callable(fn):
                            try:
                                setattr(env, meth, timed_callable(fn, f"env {type(env).__name__}.{meth}", "env"))
                            except Exception:
                                pass
                    return env

                facs[key] = make
            out["environments"] = f"ok: {len(facs)}"
        else:
            out["environments"] = "off: no environment_factory"
    except Exception as e:  # noqa: BLE001
        out["environments"] = f"off: {e!r}"
    return out


# ------------------------------------------------------------------------------------------------ loop lag
async def heartbeat(period=0.1):
    """How late the event loop wakes a sleeping task: time the loop was blocked by code that did not yield."""
    st = _STATE
    while _STATE is st and st is not None:
        t = time.perf_counter()
        await asyncio.sleep(period)
        lag = max(0.0, time.perf_counter() - t - period)
        st.lag_max = max(st.lag_max, lag)
        st.lag_sum += lag
        st.lag_n += 1


def take_lag():
    """(max, mean) loop lag in seconds since the last call, or (None, None) when the heartbeat has not run."""
    st = _STATE
    if st is None or not st.lag_n:
        return None, None
    out = (st.lag_max, st.lag_sum / st.lag_n)
    st.lag_max, st.lag_sum, st.lag_n = 0.0, 0.0, 0
    return out


# ----------------------------------------------------------------------------------------- install/restore
def install(layers, vllm_url=None):
    """Patch the layers named in `layers`. Safe to call before the capture's log exists: wrappers pass straight
    through until `tools._activate()` has been called, but semaphores created meanwhile remember where."""
    global _STATE
    if _STATE is not None:
        return _STATE
    _STATE = _State(layers, vllm_url)
    for layer, fn in (("threads", _install_threads), ("waits", _install_waits), ("http", _install_http),
                      ("subprocess", _install_subprocess)):  # fmt: skip
        if layer not in _STATE.layers:
            _STATE.status[layer] = "off"
            continue
        try:
            fn()
            _STATE.status.setdefault(layer, "ok")
        except Exception as e:  # noqa: BLE001
            _STATE.status[layer] = f"off: {e!r}"
    return _STATE


def summary():
    st = _STATE
    if st is None:
        return None
    return {"layers": st.status, "counts": dict(st.counts), "cost_s": round(st.cost_s, 4), "wait_threshold_s": WAIT_THRESHOLD_S,
            "max_records_per_s": MAX_RECORDS_PER_S}  # fmt: skip


def restore():
    global _STATE
    st = _STATE
    if st is None:
        return
    for obj, attr, old in reversed(st.undo):
        try:
            setattr(obj, attr, old)
        except Exception:
            pass
    _STATE = None
