"""
Automatic capture and the tool-span API, without TRL, a GPU or a server: real asyncio, real thread and process pools,
a real SpanLog in a temporary directory, and every assertion made on the JSONL records read back from disk.

    uv run --no-project --with pytest --with aiohttp pytest -q tests/test_auto.py      (or: sbatch tests/unit.sbatch)

What this cannot cover is in the last test's docstring.
"""

import asyncio
import concurrent.futures
import contextvars
import functools
import inspect
import json
import os
import sys
import time

import pytest

from trl_asyncgrpo_profile import tool_span, traced
from trl_asyncgrpo_profile.build.tools import build_tools
from trl_asyncgrpo_profile.capture import auto, tools
from trl_asyncgrpo_profile.capture.loop_hooks import LoopHooks
from trl_asyncgrpo_profile.capture.spanlog import SpanLog


def patched_attributes():
    from asyncio import base_events

    out = {}
    for obj, names in ((base_events.BaseEventLoop, ["run_in_executor"]), (asyncio.Semaphore, ["__init__", "acquire", "release"]),
                       (asyncio.Lock, ["__init__", "acquire"]), (asyncio.Condition, ["wait"]), (asyncio.Queue, ["get", "put"]),
                       (asyncio, ["create_subprocess_exec", "create_subprocess_shell"])):  # fmt: skip
        for name in names:
            out[(obj, name)] = vars(obj)[name]
    return out


class Capture:
    def __init__(self, path):
        self.path, self.log, self.state = str(path), None, None

    def start(self, layers=auto.DEFAULT_LAYERS, vllm_url=None):
        self.state = auto.install(layers, vllm_url)
        self.log = SpanLog(self.path, "rollout")
        tools._activate(self.log)
        return self

    def stop(self):
        auto.restore()
        if self.log is not None and not self.log._closed:
            self.log.close()
        tools._activate(None)

    def records(self, kind=None):
        with self.log._lock:
            if not self.log._closed:
                self.log._f.flush()
        recs = [json.loads(line) for line in open(os.path.join(self.path, "rollout.jsonl"))]
        return [r for r in recs if kind is None or r["k"] == kind]

    def tools(self):
        return self.records("tool")


@pytest.fixture
def cap(tmp_path):
    before = patched_attributes()
    c = Capture(tmp_path / "capture")
    yield c
    c.stop()
    after = patched_attributes()
    assert all(after[k] is before[k] for k in before), "an attribute was not restored"


def in_rollout(ro=0):
    """Mark the current task as running rollout `ro`, the way the loop hooks do around generate_one."""
    tools.rollout_of.set(ro)
    tools.group_of.set(0)
    tools.turn_reqs.set([])


def work(d=0.01):
    time.sleep(d)
    return d


def sync_reward(**kwargs):
    time.sleep(0.02)
    return [1.0]


class AsyncReward:
    async def __call__(self, **kwargs):
        await asyncio.sleep(0.01)
        return [1.0]


class Env:
    def reset(self, seed=0):
        time.sleep(0.02)
        return f"obs {seed}"

    def get_reward(self):
        return 0.5

    def step(self, x):
        return x


# ------------------------------------------------------------------------------------------------ finding 1
def test_process_pool_gets_the_function_untouched(cap):
    cap.start()

    async def main():
        in_rollout()
        loop = asyncio.get_running_loop()
        with concurrent.futures.ProcessPoolExecutor(1) as pool:
            return await loop.run_in_executor(pool, abs, -3)

    assert asyncio.run(main()) == 3
    (r,) = cap.tools()
    assert r["name"] == "abs" and r["ok"] and r["ro"] == 0
    assert r["t0"] == r["tq"] and r["t1"] >= r["t0"]  # no queued/running split outside thread pools


def test_thread_pools_split_queued_and_running(cap):
    cap.start()

    async def main():
        in_rollout(7)
        loop = asyncio.get_running_loop()
        with concurrent.futures.ThreadPoolExecutor(1) as pool:  # one worker: the second call queues behind the first
            return await asyncio.gather(loop.run_in_executor(pool, work, 0.1), loop.run_in_executor(pool, work, 0.1),
                                        asyncio.to_thread(work, 0.02))  # fmt: skip

    assert asyncio.run(main()) == [0.1, 0.1, 0.02]
    recs = sorted(cap.tools(), key=lambda r: r["t0"])
    assert [r["name"] for r in recs] == [f"{__name__}.work"] * 3 and all(r["ro"] == 7 for r in recs)
    waits = sorted(r["t0"] - r["tq"] for r in recs)
    assert waits[0] < 0.05 and waits[1] < 0.05 and 0.08 < waits[2] < 0.3
    assert all(0.015 < r["t1"] - r["t0"] < 0.25 for r in recs)


def test_thread_error_and_exception_pass_through(cap):
    cap.start()

    def boom():
        raise KeyError("x")

    async def main():
        in_rollout()
        with pytest.raises(KeyError):
            await asyncio.to_thread(boom)

    asyncio.run(main())
    (r,) = cap.tools()
    assert not r["ok"] and r["a"]["error"].startswith("KeyError")


# ------------------------------------------------------------------------------------------ findings 2 and 4
def test_async_callable_class_reward_stays_async(cap):
    cap.start(("threads", "wrap"))
    wrapped = auto.timed_callable(AsyncReward(), "reward AsyncReward", "reward")
    assert auto.is_async_callable(wrapped) and inspect.iscoroutinefunction(wrapped)
    assert auto.is_async_callable(functools.partial(AsyncReward())) and not auto.is_async_callable(sync_reward)

    async def main():
        return await wrapped(completions=[])

    assert asyncio.run(main()) == [1.0]
    (r,) = cap.tools()
    assert r["name"] == "reward AsyncReward" and r["a"]["src"] == "reward" and r["t1"] - r["t0"] > 0.005


@pytest.mark.parametrize("layers", [("threads", "wrap"), ("wrap",)], ids=["threads-on", "threads-off"])
def test_sync_reward_and_env_methods_one_record_each(cap, layers):
    cap.start(layers)
    reward = auto.timed_callable(sync_reward, "reward " + auto.name_of(sync_reward), "reward")
    env = auto._wrap_env(Env())
    assert "step" not in vars(env)  # only the methods TRL calls by name; the others are tools

    async def main():
        loop = asyncio.get_running_loop()
        with concurrent.futures.ThreadPoolExecutor(2) as pool:
            # the three ways TRL calls them: to_thread for rewards, run_in_executor for reset and get_reward
            out = await asyncio.to_thread(reward, completions=[])
            obs = await loop.run_in_executor(pool, functools.partial(env.reset, seed=3))
            return out, obs, await loop.run_in_executor(pool, env.get_reward)

    assert asyncio.run(main()) == ([1.0], "obs 3", 0.5)
    recs = cap.tools()
    assert sorted(r["name"] for r in recs) == ["env Env.get_reward", "env Env.reset", f"reward {__name__}.sync_reward"]
    assert sorted(r["a"]["src"] for r in recs) == ["env", "env", "reward"]


# ------------------------------------------------------------------------------------------------ finding 3
def test_restore_while_a_task_waits_on_a_semaphore(cap):
    cap.start()

    async def main():
        in_rollout()
        sem = asyncio.Semaphore(1)
        await sem.acquire()

        async def waiter():
            async with sem:
                return "got it"

        task = asyncio.ensure_future(waiter())
        await asyncio.sleep(0.02)
        auto.restore()  # what the close thread does while rollouts are still in flight
        sem.release()
        out = await task
        return out, sem._value

    assert asyncio.run(main()) == ("got it", 1)


def test_install_restore_install(cap):
    cap.start()
    patched = patched_attributes()
    auto.restore()
    restored = patched_attributes()
    assert all(restored[k] is not patched[k] for k in restored if k[0] is not asyncio)  # subprocess is off by default
    cap.state = auto.install(auto.DEFAULT_LAYERS)

    async def main():
        in_rollout()
        return await asyncio.to_thread(work)

    assert asyncio.run(main()) == 0.01
    assert len(cap.tools()) == 1


def test_restore_leaves_a_patch_made_by_someone_else(cap):
    cap.start()
    ours = asyncio.Queue.get

    async def theirs(self):
        return await ours(self)

    asyncio.Queue.get = theirs
    try:
        st = auto.restore()
        assert asyncio.Queue.get is theirs and st.counts["not_restored"] == 1

        async def main():
            q = asyncio.Queue()
            q.put_nowait(5)
            return await q.get()

        assert asyncio.run(main()) == 5  # our wrapper under theirs passes straight through
    finally:
        asyncio.Queue.get = [old for obj, attr, old, new in st.undo if new is ours][0]


def test_a_log_that_cannot_write_never_reaches_user_code(cap):
    cap.start()
    cap.log._f = open("/dev/full", "w", buffering=1)  # every write fails with ENOSPC, like a full disk

    async def main():
        in_rollout()
        sem, q = asyncio.Semaphore(1), asyncio.Queue()

        async def holder():
            async with sem:
                await asyncio.to_thread(work, 0.03)

        async def waiter():
            async with sem:  # contended: a wait record and a pool announcement are attempted
                return await asyncio.to_thread(work, 0.01)

        asyncio.get_running_loop().call_later(0.02, q.put_nowait, "item")
        a, b, item = await asyncio.gather(holder(), waiter(), q.get())
        with tool_span("manual"):
            pass
        return b, item, sem._value

    assert asyncio.run(main()) == (0.01, "item", 1)
    assert cap.log.errors > 0 and cap.log._closed
    cap.log.rec("tool", name="after")  # still silent
    try:
        cap.log._f.close()
    except OSError:
        pass


def test_span_log_swallows_what_json_cannot_write(tmp_path):
    log = SpanLog(str(tmp_path), "x")
    loop = {}
    loop["self"] = loop
    log.rec("bad", v=loop)  # circular: json.dumps raises ValueError
    log.rec("good", v=1)
    log.close()
    kinds = [json.loads(line)["k"] for line in open(tmp_path / "x.jsonl")]
    assert kinds == ["pid", "good", "overhead"] and log.errors == 1


# ------------------------------------------------------------------------------------------------ finding 6
def test_only_the_wait_for_the_held_permits_is_the_calls_waiting_time(cap):
    cap.start()

    async def main():
        in_rollout()
        lock = asyncio.Lock()
        await lock.acquire()
        asyncio.get_running_loop().call_later(0.03, lock.release)
        await lock.acquire()  # a 30 ms wait on something else, long before the call
        lock.release()
        await asyncio.sleep(0.3)
        sem = asyncio.Semaphore(2)
        async with sem:  # not contended
            await asyncio.sleep(0.2)  # other work under the permit
            await asyncio.to_thread(work, 0.01)

    asyncio.run(main())
    (r,) = cap.tools()
    assert r["t0"] - r["tq"] < 0.05, "an old lock wait or the work before the call was counted as waiting for a slot"
    assert r["a"]["pool"].startswith("Semaphore(2) created at test_auto.py:") and r["a"]["slots"] == 1
    (w,) = cap.records("wait")
    assert w["what"] == "Lock" and 0.02 < w["t1"] - w["t0"] < 0.2


def test_contended_semaphore_is_the_pool_and_its_wait_counts_once(cap):
    cap.start()

    async def main():
        in_rollout()
        sem = asyncio.Semaphore(1)

        async def one(d):
            async with sem:
                await asyncio.to_thread(work, d)
                await asyncio.to_thread(work, 0.01)  # second call under the same permit: it did not wait again

        await asyncio.gather(one(0.1), one(0.02))

    asyncio.run(main())
    recs = sorted(cap.tools(), key=lambda r: r["tq"])
    waits = sorted(round(r["t0"] - r["tq"], 3) for r in recs)
    assert len(recs) == 4 and waits[2] < 0.05 and 0.08 < waits[3] < 0.4, waits
    assert all(r["a"]["slots"] == 1 and r["a"]["pool"].startswith("Semaphore(1) created at") for r in recs)
    (lim,) = cap.records("tool_limit")
    assert lim["n"] == 1 and lim["pool"] == recs[0]["a"]["pool"]
    (w,) = cap.records("wait")
    assert w["what"] == "Semaphore" and w["n"] == 1


def test_semaphore_created_before_the_capture(cap):
    sem = asyncio.Semaphore(4)  # like a module-level semaphore in a tool module: made before anything is patched
    cap.start()

    async def main():
        in_rollout()
        async with sem:
            return await asyncio.to_thread(work)

    assert asyncio.run(main()) == 0.01
    (r,) = cap.tools()
    assert r["a"]["pool"] == "Semaphore(?) created at ?" and cap.records("tool_limit") == []  # known limit, see HOOKS.md


def test_released_and_cancelled_acquires_leave_nothing_behind(cap):
    cap.start()

    async def main():
        in_rollout()
        sem = asyncio.Semaphore(1)
        await sem.acquire()
        t = asyncio.ensure_future(sem.acquire())
        await asyncio.sleep(0.02)
        t.cancel()
        with pytest.raises(asyncio.CancelledError):
            await t
        sem.release()
        await asyncio.to_thread(work)  # holds nothing now: no pool

    asyncio.run(main())
    (r,) = cap.tools()
    assert "pool" not in r["a"] and r["t0"] - r["tq"] < 0.05


# ----------------------------------------------------------------------------------------------- finding 10
def test_running_time_ends_in_the_worker_not_when_the_loop_gets_to_it(cap):
    cap.start()

    async def main():
        in_rollout()
        fut = asyncio.get_running_loop().run_in_executor(None, work, 0.02)
        await asyncio.sleep(0)
        time.sleep(0.4)  # the loop is blocked while the thread finishes
        await fut

    asyncio.run(main())
    (r,) = cap.tools()
    assert r["t1"] - r["t0"] < 0.15


# ----------------------------------------------------------------------------------------------- finding 11
def test_traced_with_and_without_parentheses(cap):
    @traced
    def bare(x):
        return x + 1

    @traced(db="inventory")
    def with_attrs(x):
        return x + 2

    @traced("renamed")
    async def a_bare(x):
        return x + 3

    assert bare(1) == 2 and with_attrs(1) == 3 and asyncio.run(a_bare(1)) == 4  # no capture: plain calls
    cap.start()
    assert bare(1) == 2 and with_attrs(1) == 3 and asyncio.run(a_bare(1)) == 4
    assert bare.__name__ == "bare" and inspect.iscoroutinefunction(a_bare)
    recs = cap.tools()
    assert [r["name"] for r in recs] == ["bare", "with_attrs", "renamed"]
    assert recs[1]["a"] == {"db": "inventory"}


# ----------------------------------------------------------------------------------------------- finding 12
def test_a_task_created_inside_a_span_is_recorded_after_the_span_closes(cap):
    cap.start()

    async def main():
        in_rollout()
        gate = asyncio.Event()

        async def background():
            await gate.wait()
            return await asyncio.to_thread(work)

        with tool_span("start"):
            task = asyncio.ensure_future(background())  # copies the context while the span is open
            await asyncio.to_thread(work)  # covered by the span: skipped
        gate.set()
        return await task

    assert asyncio.run(main()) == 0.01
    assert [r["name"] for r in cap.tools()] == ["start", f"{__name__}.work"]
    assert cap.state.counts["skipped_under_manual_span"] == 1


def test_a_span_left_in_another_context_does_not_raise(cap):
    cap.start()
    cm = tool_span("moved")
    contextvars.copy_context().run(cm.__enter__)
    cm.__exit__(None, None, None)
    assert not tools.manual_open()
    with tool_span("outer"):
        with tool_span("inner"):
            assert tools.manual_open()
        assert tools.manual_open()
    assert not tools.manual_open()
    recs = {r["name"]: r for r in cap.tools()}
    assert set(recs) == {"moved", "inner", "outer"} and recs["inner"]["a"] == {"nested": 1} and recs["outer"]["a"] is None


# ------------------------------------------------------------------------------------- findings 4 and 13
class TrlDispatch:
    """The dispatch of `AsyncRolloutLoop._execute_tool_calls` at TRL 39a92dee8, copied: async tools are awaited, sync
    ones go to the loop's own thread pool through `run_in_executor(pool, functools.partial(tool, **arguments))`.
    The real method needs a model and a vLLM server; the hook under test is the mixin in front of it."""

    async def _execute_tool_calls(self, tool_calls, tool_dict):
        loop = asyncio.get_running_loop()
        out = []
        for call in tool_calls:
            tool, arguments = tool_dict[call["name"]], call["arguments"]
            try:
                if inspect.iscoroutinefunction(tool):
                    out.append(await tool(**arguments))
                else:
                    out.append(await loop.run_in_executor(self._tool_pool, functools.partial(tool, **arguments)))
            except Exception as error:
                out.append({"error": str(error)})
        return out


class HookedDispatch(LoopHooks, TrlDispatch):
    def __init__(self, log):  # LoopHooks.__init__ builds a whole rollout loop; only the tool hook is under test
        self._ag = log
        self._tool_pool = concurrent.futures.ThreadPoolExecutor(2)


def plain_tool(x):
    time.sleep(0.05)
    return x


def failing_tool(x):
    raise ValueError("no")


async def tool_with_thread_call(x):
    await asyncio.sleep(0.1)  # the tool's own time, around a short call it hands to a thread
    return await asyncio.to_thread(work, 0.02)


async def tool_with_span(x):
    with tool_span("tool_with_span", db="warehouse") as sp:
        await asyncio.sleep(0.03)
        sp.started()
        return await asyncio.to_thread(work, 0.02)


def test_stock_tool_calls_one_counted_record_per_call(cap):
    cap.start()
    loop_obj = HookedDispatch(cap.log)
    tool_dict = {f.__name__: f for f in (plain_tool, failing_tool, tool_with_thread_call, tool_with_span)}

    async def main():
        in_rollout(3)
        t0 = time.time()
        out = await loop_obj._execute_tool_calls([{"name": n, "arguments": {"x": 1}} for n in tool_dict], tool_dict)
        return out, t0, time.time()

    out, t0, t1 = asyncio.run(main())
    assert out == [1, {"error": "no"}, 0.02, 0.02]
    recs = cap.tools()
    assert all(r["ro"] == 3 for r in recs), "a record lost its rollout"
    by = {}
    for r in recs:
        by.setdefault(r["name"], []).append(r)
    # a sync tool: one record, not a second one from the thread layer
    (r,) = by["plain_tool"]
    assert r["a"] == {"src": "tool"} and 0.04 < r["t1"] - r["t0"] < 0.2
    (r,) = by["failing_tool"]
    assert not r["ok"]
    # an async tool with a thread call inside: the wrapper keeps the whole call, the thread call is a detail of it
    (r,) = by["tool_with_thread_call"]
    assert r["a"] == {"src": "tool", "inner": 1} and r["t1"] - r["t0"] > 0.11
    (r,) = by[f"{__name__}.work"]
    assert r["a"]["nested"] == 1 and r["a"]["tool"] == "tool_with_thread_call"
    # an async tool that opens a span: the span is the record that counts, the wrapper is marked
    span, wrapper = sorted(by["tool_with_span"], key=lambda r: "outer" in (r["a"] or {}))
    assert span["a"] == {"db": "warehouse", "tool": "tool_with_span"} and 0.02 < span["t0"] - span["tq"] < 0.1
    assert wrapper["a"] == {"src": "tool", "outer": 1}
    assert cap.state.counts["skipped_trl_tool"] == 2 and cap.state.counts["skipped_under_manual_span"] == 1

    # the builder's totals: four calls, and no second of the rollout counted twice
    rollout = [*recs, {"k": "rollout", "id": 3, "g": 0, "t0": t0, "t1": t1, "reqs": [], "ok": True}]
    table, rollouts, _, summ = build_tools(rollout, {}, t0, t1, [])
    assert len(table["tq"]) == 6 and summ["calls"] == 4 and rollouts["n_tools"] == [4]
    assert rollouts["wait_s"][0] + rollouts["run_s"][0] <= (t1 - t0) + 0.01
    assert summ["by_tool"]["tool_with_thread_call"]["run_total_s"] >= 0.1 and f"{__name__}.work" not in summ["by_tool"]


# ------------------------------------------------------------------------------------------ findings 8, 14, 15
def test_rate_caps_drop_and_count(cap):
    cap.start()

    async def main():
        in_rollout()
        loop = asyncio.get_running_loop()
        for _ in range(2000):
            await loop.run_in_executor(None, int)

    asyncio.run(main())
    c = cap.state.counts
    written = len(cap.tools())
    assert c["thread_calls"] == 2000 and written + c["dropped_rate_cap"] == 2000
    assert written <= 2 * auto.MAX_RECORDS_PER_S and c["dropped_rate_cap"] >= 1000  # at most one second boundary in the loop
    before = c["records"]
    kept = sum(auto._allow(cap.state, f"name-{i % 50}") for i in range(5000))  # many names, each under its own cap
    assert kept <= 2 * auto.MAX_RECORDS_PER_S_TOTAL and c["dropped_global_cap"] >= 1000 and c["records"] == before + kept
    summ = auto.summary()
    assert summ["counts"]["dropped_rate_cap"] == c["dropped_rate_cap"] and summ["layers"]["threads"] == "ok"


def test_loop_lag_is_a_record_over_the_blocked_interval(cap):
    cap.start()

    async def main():
        hb = asyncio.ensure_future(auto.heartbeat())
        await asyncio.sleep(0.25)
        t0 = time.time()
        time.sleep(0.4)  # blocks the event loop
        t1 = time.time()
        await asyncio.sleep(0.25)
        hb.cancel()
        return t0, t1

    t0, t1 = asyncio.run(main())
    lags = [r for r in cap.records("lag") if r["t1"] - r["t0"] > 0.2]
    assert len(lags) == 1
    assert abs(lags[0]["t0"] - t0) < 0.15 and abs(lags[0]["t1"] - t1) < 0.15


def test_http_names_have_no_ids_and_vllm_is_skipped(cap):
    aiohttp = pytest.importorskip("aiohttp")
    from aiohttp import web

    async def main(skip_server):
        async def handler(request):
            return web.json_response({"id": request.match_info["id"]})

        app = web.Application()
        app.router.add_get("/items/{id}", handler)
        runner = web.AppRunner(app)
        await runner.setup()
        site = web.TCPSite(runner, "127.0.0.1", 0)
        await site.start()
        port = site._server.sockets[0].getsockname()[1]
        if skip_server:
            cap.state.vllm = auto._host_key(f"http://localhost:{port}/v1")  # the same server under another name
        in_rollout()
        async with aiohttp.ClientSession() as session:
            out = []
            for i in (123, 456, "0a1b2c3d4e5f"):
                async with session.get(f"http://127.0.0.1:{port}/items/{i}") as resp:
                    out.append((resp.status, (await resp.json())["id"]))
        await runner.cleanup()
        return port, out

    cap.start(("http",), "http://localhost:1")
    port, out = asyncio.run(main(False))
    assert out == [(200, "123"), (200, "456"), (200, "0a1b2c3d4e5f")]
    recs = cap.tools()
    assert [r["name"] for r in recs] == [f"http GET localhost:{port}"] * 3
    assert all(r["a"] == {"src": "http", "path": "/items/{id}", "status": 200} and r["ok"] and r["ro"] == 0 for r in recs)
    asyncio.run(main(True))
    assert len(cap.tools()) == 3  # nothing added: requests to the vLLM host are generation, not tool calls


# ----------------------------------------------------------------------------------------------- finding 16
def test_subprocess_records_and_odd_commands(cap):
    async def run():
        in_rollout()
        a = await asyncio.create_subprocess_exec("sleep", "0.1")
        b = await asyncio.create_subprocess_shell("")  # nothing to name it after
        c = await asyncio.create_subprocess_exec(b"true")
        out = [await p.wait() for p in (a, b, c)]
        await asyncio.sleep(0.05)
        return out

    plain = asyncio.run(run())
    cap.start(("subprocess",))
    assert asyncio.run(run()) == plain == [0, 0, 0]
    recs = {r["name"]: r for r in cap.tools()}
    assert set(recs) == {"subprocess sleep", "subprocess ?", "subprocess true"}
    r = recs["subprocess sleep"]
    assert r["a"] == {"src": "subprocess", "returncode": 0} and 0.08 < r["t1"] - r["t0"] < 0.5


# ------------------------------------------------------------------------------------------------ finding 19
def test_auto_argument():
    assert auto.resolve_layers(True) == ("threads", "waits", "lag") == auto.DEFAULT_LAYERS
    assert auto.resolve_layers(False) == auto.resolve_layers(None) == auto.resolve_layers([]) == ()
    assert auto.resolve_layers(["http", "threads"]) == ("threads", "http")
    assert auto.resolve_layers({"http": True, "lag": False}) == ("threads", "waits", "http")
    for bad in ("threads", ["thread"], {"nope": True}):
        with pytest.raises(ValueError):
            auto.resolve_layers(bad)


def test_overhead_per_call(cap, capsys):
    """Prints the cost of the two hottest wrappers; asserts only that recording stays within 50 µs per acquire.

    Not covered by this file, because it needs TRL with a model and a vLLM server: the loop hooks around a real
    `AsyncRolloutLoop` (requests, rollouts, scoring, gauges), `wrap_loop_objects` on a real loop, the http layer with
    httpx, and every layer's behaviour under uvloop."""

    def bench(n=20000):
        async def main():
            in_rollout()
            sem, loop = asyncio.Semaphore(4), asyncio.get_running_loop()
            t = time.perf_counter()
            for _ in range(n):
                async with sem:
                    pass
            a = (time.perf_counter() - t) / n
            t = time.perf_counter()
            for _ in range(1000):
                await loop.run_in_executor(None, int)
            return a * 1e6, (time.perf_counter() - t) / 1000 * 1e6

        return asyncio.run(main())

    base = bench()
    auto.install(auto.DEFAULT_LAYERS)
    idle = bench()  # patched, no capture active: wrappers pass through
    cap.start()
    active = bench()
    with capsys.disabled():
        print("\nper call, microseconds (uncontended `async with semaphore`, run_in_executor round trip), python %s: "
              "unpatched %.2f / %.1f, patched with no capture %.2f / %.1f, recording %.2f / %.1f"
              % (sys.version.split()[0], *base, *idle, *active))  # fmt: skip
    assert active[0] < 50
