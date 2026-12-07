"""
Automatic capture and the tool-span API, without TRL, a GPU or a server: real asyncio, real thread and process pools,
a real SpanLog in a temporary directory, and every assertion made on the JSONL records read back from disk.

    uv run --no-project --with pytest --with aiohttp pytest -q tests/test_auto.py      (or: sbatch tests/unit.sbatch)

What this cannot cover is in the last test's docstring.
"""

import asyncio
import concurrent.futures
import contextlib
import contextvars
import functools
import inspect
import io
import json
import os
import sys
import threading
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
        self.log.flush()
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
    tools.subs.set({})
    tools.sub_names.set({})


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
        raise KeyError("https://example.com/v1?key=SECRET")

    async def main():
        in_rollout()
        with pytest.raises(KeyError):
            await asyncio.to_thread(boom)

    asyncio.run(main())
    (r,) = cap.tools()
    assert not r["ok"] and r["a"]["error"] == "KeyError"  # the type only: a message can carry anything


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
    cap.log.flush()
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


class SlowNetworkFile(io.TextIOWrapper):
    """A real file whose every write takes 0.5 s, like a write to /fsx in the Atlanta zone: the slow filesystem cannot
    run here."""

    def write(self, text):
        time.sleep(0.5)
        return super().write(text)


def _slow_log(path):
    log = SpanLog(str(path), "x")
    real, log._f = log._f, SlowNetworkFile(open(os.path.join(path, "x.jsonl"), "ab"))
    real.close()
    return log


def test_span_log_callers_never_wait_on_a_slow_file(tmp_path):
    log = _slow_log(tmp_path)
    took = []

    def caller(i):
        t0 = time.perf_counter()
        log.rec("x", i=i)
        took.append(time.perf_counter() - t0)

    threads = [threading.Thread(target=caller, args=(i,)) for i in range(50)]
    for th in threads:
        th.start()
    for th in threads:
        th.join()
    assert len(took) == 50 and max(took) < 0.05
    log.close()
    recs = [json.loads(line) for line in open(tmp_path / "x.jsonl")]
    assert sorted(r["i"] for r in recs if r["k"] == "x") == list(range(50))
    assert recs[0]["k"] == "pid" and recs[-1]["k"] == "overhead" and recs[-1]["dropped"] == 0


def test_span_log_drops_and_counts_records_past_its_backlog(tmp_path):
    log = _slow_log(tmp_path)
    log.MAX_BACKLOG = 3  # the `pid` record and two more
    for i in range(10):
        log.rec("x", i=i)
    log.close()
    recs = [json.loads(line) for line in open(tmp_path / "x.jsonl")]
    assert [r["k"] for r in recs] == ["pid", "x", "x", "overhead"]
    assert log.dropped == 8 and recs[-1]["dropped"] == 8 and recs[-1]["records"] == 3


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
        await asyncio.to_thread(work)  # holds no permit now: its pool is the thread pool it ran in, not the semaphore

    asyncio.run(main())
    (r,) = cap.tools()
    assert r["a"]["pool"].startswith("thread pool asyncio") and r["t0"] - r["tq"] < 0.05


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
    assert len(summ["worst_waits"]) == 4 and {w["name"] for w in summ["slowest_runs"]} == set(tool_dict)  # counted records only
    assert len(table["tq"]) == 6 and summ["calls"] == 4 and rollouts["n_tools"] == [4]
    assert rollouts["wait_s"][0] + rollouts["run_s"][0] <= (t1 - t0) + 0.01
    assert summ["by_tool"]["tool_with_thread_call"]["run_total_s"] >= 0.1 and f"{__name__}.work" not in summ["by_tool"]


def test_a_rollout_with_requests_in_flight_at_once_counts_each_second_once():
    # a team of agents in one rollout: three requests overlap, a fourth comes after a gap in which one agent's call
    # waits (it idles until a message arrives); a short call runs while requests are in flight
    reqs = {0: (0, 10, 0), 1: (0, 8, 1), 2: (2, 12, 2), 3: (20, 25, 1)}
    done = {i: {"t0": a, "t1": b, "sub": s} for i, (a, b, s) in reqs.items()}
    rollout = [
        {"k": "rollout", "id": 0, "g": 0, "t0": -1, "t1": 30, "reqs": [0, 1, 2, 3], "ok": True},
        {"k": "tool", "name": "idle", "tq": 12, "t0": 20, "t1": 20, "ok": True, "ro": 0, "g": 0, "turn": 3, "sub": 1, "a": None},
        {"k": "tool", "name": "message", "tq": 5, "t0": 5, "t1": 6, "ok": True, "ro": 0, "g": 0, "turn": 0, "sub": 0, "a": None},
    ]
    table, ro, _, summ = build_tools(rollout, done, -1, 30, [])
    assert ro["gen_s"] == [17.0] and ro["req_s"] == [33.0]  # 0-12 and 20-25 covered; 10 + 8 + 10 + 5 request seconds
    assert (ro["pre_s"], ro["between_s"], ro["post_s"]) == ([1.0], [8.0], [5.0])
    assert ro["wait_s"] == [8.0] and ro["run_s"] == [0.0]  # the call that ran did so under a request: generating
    assert ro["gen_sub"] == [[0, 1, 2, 1]] and table["sub"] == [0, 1]  # sorted by the time the call was asked for
    share = summ["rollout_time_share"]
    assert abs(share["generate"] + share["tool_wait"] + share["tool_run"] + share["other"] - 1.0) < 1e-3
    assert round(share["generate"], 3) == round(17 / 31, 3) and summ["requests_in_flight"] == round(33 / 17, 2)
    assert summ["tasks_per_rollout"] == 3.0
    # per tool, the seconds are still those of the calls
    assert summ["by_tool"]["idle"]["wait_total_s"] == 8.0 and summ["by_tool"]["message"]["run_total_s"] == 1.0


def test_one_request_at_a_time_gives_the_sums():
    done = {0: {"t0": 0, "t1": 4}, 1: {"t0": 6, "t1": 9}}  # records written before `sub` existed
    rollout = [
        {"k": "rollout", "id": 0, "g": 0, "t0": 0, "t1": 10, "reqs": [0, 1], "ok": True},
        {"k": "tool", "name": "sql", "tq": 4, "t0": 5, "t1": 6, "ok": True, "ro": 0, "g": 0, "turn": 1, "a": None},
    ]
    table, ro, _, summ = build_tools(rollout, done, 0, 10, [])
    assert (ro["gen_s"], ro["req_s"], ro["wait_s"], ro["run_s"], ro["between_s"]) == ([7.0], [7.0], [1.0], [1.0], [2.0])
    assert ro["gen_sub"] == [[0, 0]] and table["sub"] == [-1] and summ["requests_in_flight"] == 1.0


def test_tasks_of_one_rollout_get_an_index_each(cap):
    cap.start()

    async def agent(name):
        with tool_span("turn", agent=name):
            await asyncio.sleep(0.01)
        with tool_span("turn", agent=name):
            await asyncio.to_thread(work, 0.01)

    async def main():
        in_rollout(5)
        await asyncio.gather(*(agent(n) for n in "abc"))
        with tool_span("after"):
            pass

    asyncio.run(main())
    recs = cap.tools()
    by_agent = {}
    for r in recs:
        if r["name"] == "turn":
            by_agent.setdefault(r["a"]["agent"], set()).add(r["sub"])
    assert sorted(map(sorted, by_agent.values())) == [[0], [1], [2]], "each task keeps one index"
    assert [r["sub"] for r in recs if r["name"] == "after"] == [3]  # the task that started them, first seen last


def test_task_sampler_says_where_rollout_tasks_wait(cap):
    cap.start(layers=(*auto.DEFAULT_LAYERS, "tasks"))
    if not hasattr(asyncio.Task, "get_context"):
        assert cap.state.status["tasks"].startswith("off: needs Python 3.12")
        return
    assert cap.state.status["tasks"] == "ok"

    async def wait_for_a_message(fut):
        return await fut

    async def agent(fut):
        return await wait_for_a_message(fut)

    async def generating(fut):
        tools.in_turn.set(True)
        await fut

    async def not_a_rollout(fut):
        await fut

    async def main():
        loop = asyncio.get_running_loop()
        fut = loop.create_future()
        outside = asyncio.ensure_future(not_a_rollout(fut))  # started before the rollout: no rollout in its context
        in_rollout(7)
        tasks = [asyncio.ensure_future(agent(fut)) for _ in range(3)] + [asyncio.ensure_future(generating(fut))]
        sampler = asyncio.ensure_future(auto.task_sampler(period=0.02))
        await asyncio.sleep(0.1)
        fut.set_result(None)
        await asyncio.gather(outside, *tasks)
        sampler.cancel()

    asyncio.run(main())
    samples = cap.records("tasks")
    assert len(samples) >= 2 and cap.state.counts["task_samples"] >= 2
    by = samples[0]["by"]
    (site,) = [k for k in by if "wait_for_a_message" in k]
    assert by[site] == 3 and "(test_auto.py:" in site
    assert by["generating"] == 1
    # the three agents, the request, and main, which entered the rollout here; not the sampler itself, nor the task
    # from outside the rollout
    assert sum(by.values()) == 5 and any(".main (test_auto.py:" in k for k in by)
    # one sampled wait per parked task, as long as the samples that saw it; nothing for the task inside a request
    waits = [w for w in cap.records("twait") if w["site"] == site]
    assert len(waits) == 3 and all(w["src"] == "sampled" and w["ro"] == 7 and w["n"] >= 2 for w in waits)
    assert all(-1e-6 <= (w["t1"] - w["t0"]) - w["n"] * 0.02 < 0.05 for w in waits)  # n periods, plus how late the samples ran
    assert not [w for w in cap.records("twait") if w["site"] == "generating"]
    from trl_asyncgrpo_profile.build.tools import build_task_samples

    table = build_task_samples(samples, 0, time.time() + 1)
    assert table["rows"][0]["where"] == site and table["rows"][0]["share"] == 0.6 and table["rows"][0]["mean_tasks"] == 3.0


def test_a_wait_span_is_a_task_wait_not_a_tool_call(cap):
    cap.start()

    async def agent():
        with tool_span("message"):  # an inline tool: a plain function call on the event loop
            pass
        with tool_span("idle", kind="wait", agent="a") as sp:
            await asyncio.to_thread(work, 0.03)  # what it waits for; an automatic record inside is still written
            sp.set(outcome="woken")

    async def main():
        in_rollout(2)
        await asyncio.gather(agent(), agent())

    asyncio.run(main())
    assert sorted(r["name"] for r in cap.tools()) == sorted(["message", "message", f"{__name__}.work", f"{__name__}.work"])
    waits = cap.records("twait")
    assert [(w["site"], w["src"], w["ro"], w["a"]) for w in waits] == [("idle", "span", 2, {"agent": "a", "outcome": "woken"})] * 2
    assert sorted(w["sub"] for w in waits) == [0, 1] and all(0.03 <= w["t1"] - w["t0"] < 0.5 for w in waits)
    with pytest.raises(ValueError):
        with tool_span("x", kind="pool"):
            pass


def test_limits_come_from_what_calls_went_through_never_from_how_many_ran(cap):
    cap.start()

    async def main():
        in_rollout(1)
        for _ in range(3):  # inline calls, one after the other: this is not a pool of one
            with tool_span("inline"):
                time.sleep(0.002)
        await asyncio.to_thread(work, 0.01)  # the loop's default thread pool
        with concurrent.futures.ThreadPoolExecutor(max_workers=3, thread_name_prefix="sql") as ex:
            await asyncio.gather(*(asyncio.get_running_loop().run_in_executor(ex, work, 0.01) for _ in range(5)))
        sem = asyncio.Semaphore(2)
        async with sem:
            await asyncio.to_thread(work, 0.01)

    asyncio.run(main())
    limits = {r["pool"]: r["n"] for r in cap.records("tool_limit")}
    assert all(r["auto"] for r in cap.records("tool_limit"))
    sem_pool = next(k for k in limits if k.startswith("Semaphore(2)"))
    default_pool = next(k for k in limits if k.startswith("thread pool asyncio"))
    assert limits["thread pool sql (3 threads)"] == 3 and limits[sem_pool] == 2 and len(limits) == 3
    pools = [(r["name"], (r["a"] or {}).get("pool")) for r in cap.tools()]
    assert pools[:3] == [("inline", None)] * 3
    assert [p for _, p in pools[3:]] == [default_pool] + ["thread pool sql (3 threads)"] * 5 + [sem_pool]
    # the builder passes the limits through and says which ones the capture found by itself
    recs = cap.records()
    t0, t1 = min(r["tq"] for r in cap.tools()), time.time()
    table, _, _, summ = build_tools(recs, {}, t0, t1, [])
    assert table["limits"] == limits and sorted(table["limits_auto"]) == sorted(limits)
    # and a run whose calls are all inline has no limit at all
    only_inline = [r for r in recs if r["k"] == "tool" and r["name"] == "inline"]
    assert build_tools(only_inline, {}, t0, t1, [])[0]["limits"] == {}


def test_task_waits_are_a_share_of_task_time():
    from trl_asyncgrpo_profile.build.tools import build_task_waits

    # one rollout of 100 s with two agents (tasks 0 and 1) and its own task, which only waits for them
    done = {0: {"t0": 0, "t1": 40, "sub": 0}, 1: {"t0": 0, "t1": 30, "sub": 1}, 2: {"t0": 60, "t1": 100, "sub": 1}, 3: {"t0": 50, "t1": 60, "sub": 0}}
    rollout = [
        {"k": "rollout", "id": 0, "g": 0, "t0": 0, "t1": 100, "reqs": [0, 1, 2, 3], "ok": True},
        # agent 0: generates 0-40, idles 40-50 (span), generates 50-60, then is done
        {"k": "twait", "site": "idle", "t0": 40, "t1": 50, "ok": True, "ro": 0, "g": 0, "sub": 0, "src": "span", "a": None},
        # agent 1: generates 0-30, runs a tool 30-32 after queueing 2 s for it, is parked 34-60 (seen by the sampler)
        {"k": "tool", "name": "sql", "tq": 30, "t0": 32, "t1": 34, "ok": True, "ro": 0, "g": 0, "turn": 1, "sub": 1, "a": None},
        {"k": "twait", "site": "Board.idle (team.py:216)", "t0": 34, "t1": 60, "ok": True, "ro": 0, "g": 0, "sub": 1, "src": "sampled", "n": 26},
        # the sampler also saw agent 0 parked where the span already says so, and the rollout's own task
        {"k": "twait", "site": "Board.idle (team.py:216)", "t0": 40.5, "t1": 49.5, "ok": True, "ro": 0, "g": 0, "sub": 0, "src": "sampled", "n": 9},
        {"k": "twait", "site": "run_team (team.py:476)", "t0": 0.5, "t1": 99.5, "ok": True, "ro": 0, "g": 0, "sub": None, "src": "sampled", "n": 99},
    ]
    table, series, summ = build_task_waits(rollout, done, 0, 100, [45.0, 70.0])
    assert table["tasks"] == 2 and table["task_s"] == 200.0 and table["covered_sampled"] == 1
    assert table["time"] == {"generate": 0.6, "parked": 0.18, "call_wait": 0.01, "call_run": 0.01, "done": 0.2, "other": 0.0}
    rows = {(r["site"], r["src"]): r for r in table["rows"]}
    assert rows[("idle", "span")]["share"] == 0.05 and rows[("idle", "span")]["count"] == 1
    assert rows[("Board.idle (team.py:216)", "sampled")]["share"] == 0.13 and rows[("Board.idle (team.py:216)", "sampled")]["max_s"] == 26
    own = rows[("run_team (team.py:476)", "sampled")]
    assert own["own_task"] and own["share"] is None
    assert series == [2, None]  # both agents parked at 45 s; nothing known after the last wait; the own task is not counted
    assert summ["time"] == table["time"]
    # the tool tables know nothing of the waits
    tools, ro, _, tsumm = build_tools(rollout, done, 0, 100, [])
    assert tools["names"] == ["sql"] and tsumm["calls"] == 1 and tsumm["by_tool"]["sql"]["wait_total_s"] == 2.0
    assert ro["wait_s"] == [0.0]  # of the rollout's wall time: the other agent had a request in flight meanwhile


def test_tasks_are_named_by_their_asyncio_task_name(cap):
    cap.start()

    async def agent(rename=None):
        with tool_span("turn"):
            pass
        if rename:
            asyncio.current_task().set_name(rename)  # after the task's first record
        with tool_span("turn"):
            pass

    async def main():
        in_rollout(4)
        async with asyncio.TaskGroup() if hasattr(asyncio, "TaskGroup") else contextlib.nullcontext() as tg:
            make = tg.create_task if tg is not None else asyncio.create_task
            tasks = [make(agent(), name="agent 1"), make(agent(), name="x" * 200), make(agent("agent 3")), make(agent())]
        if tg is None:
            await asyncio.gather(*tasks)

    asyncio.run(main())
    names = [(r["sub"], r["name"]) for r in cap.records("tname")]
    # once per task; the default name (Task-N) is no name; a long one is cut; a rename is picked up at the next record
    assert names == [(0, "agent 1"), (1, "x" * tools.TASK_NAME_MAX), (2, "agent 3")]
    assert all(r["ro"] == 4 for r in cap.records("tname")) and len(cap.tools()) == 8
    # the builder hands them to the rollout, by task index; a rollout with no named task has none
    recs = cap.records() + [{"k": "rollout", "id": 4, "g": 0, "t0": 0, "t1": time.time(), "reqs": [], "ok": True},
                            {"k": "rollout", "id": 5, "g": 0, "t0": 0, "t1": time.time(), "reqs": [], "ok": True}]  # fmt: skip
    _, ro, _, _ = build_tools(recs, {}, 0, time.time(), [])
    assert ro["names"] == [{"0": "agent 1", "1": "x" * tools.TASK_NAME_MAX, "2": "agent 3"}, None]


def test_the_sampler_names_tasks_that_never_make_a_record(cap):
    cap.start(layers=(*auto.DEFAULT_LAYERS, "tasks"))
    if not hasattr(asyncio.Task, "get_context"):
        return

    async def parked(fut, rename=None, record=False):
        if record:
            with tool_span("turn"):
                pass
        if rename:
            asyncio.current_task().set_name(rename)
        await fut

    async def main():
        fut = asyncio.get_running_loop().create_future()
        in_rollout(9)
        tasks = [asyncio.create_task(parked(fut), name="watcher"), asyncio.create_task(parked(fut, "agent 1", record=True)),
                 asyncio.create_task(parked(fut))]  # fmt: skip
        sampler = asyncio.ensure_future(auto.task_sampler(period=0.02))
        await asyncio.sleep(0.1)
        fut.set_result(None)
        await asyncio.gather(*tasks)
        await asyncio.sleep(0.05)
        sampler.cancel()

    asyncio.run(main())
    waits = [w for w in cap.records("twait") if "parked" in w["site"]]
    assert len(waits) == 3
    # no request, no span: no index, so the name rides on the wait; an unnamed one carries nothing
    assert [w.get("tn") for w in waits if w["sub"] is None].count("watcher") == 1 and {w.get("tn") for w in waits if w["sub"] is None} == {None, "watcher"}
    # the task that made a record and was renamed afterwards gets its name when its wait is written
    assert [(r["sub"], r["name"]) for r in cap.records("tname")] == [(0, "agent 1")]


def test_task_time_per_task_name():
    from trl_asyncgrpo_profile.build.tools import build_task_waits

    def team(rid, t0):  # two agents: "agent 1" generates 60 of 100 s and is parked 40; "agent 2" generates all of it
        return [
            {"k": "rollout", "id": rid, "g": 0, "t0": t0, "t1": t0 + 100, "reqs": [rid * 10, rid * 10 + 1], "ok": True},
            {"k": "tname", "ro": rid, "sub": 0, "name": "agent 1"}, {"k": "tname", "ro": rid, "sub": 1, "name": "agent 2"},
            {"k": "twait", "site": "idle", "t0": t0 + 60, "t1": t0 + 100, "ok": True, "ro": rid, "g": 0, "sub": 0, "src": "span", "a": None},
            {"k": "twait", "site": "run_team", "t0": t0, "t1": t0 + 100, "ok": True, "ro": rid, "g": 0, "sub": None, "src": "sampled", "n": 100, "tn": "team"},
        ]  # fmt: skip

    done = {10: {"t0": 0, "t1": 60, "sub": 0}, 11: {"t0": 0, "t1": 100, "sub": 1}, 20: {"t0": 200, "t1": 260, "sub": 0}, 21: {"t0": 200, "t1": 300, "sub": 1}}
    unnamed = [{"k": "rollout", "id": 3, "g": 0, "t0": 400, "t1": 500, "reqs": [30], "ok": True}]
    done[30] = {"t0": 400, "t1": 500}  # a record from before task indexes existed
    table, _, _ = build_task_waits(team(1, 0) + team(2, 200) + unnamed, done, 0, 500, [])
    assert table["tasks"] == 5 and table["time"]["generate"] == 0.84 and table["time"]["parked"] == 0.16
    by = {r["name"]: r for r in table["by_name"]}
    assert by["agent 1"] == {"name": "agent 1", "tasks": 2, "generate": 0.6, "parked": 0.4, "call_wait": 0.0, "call_run": 0.0, "done": 0.0, "other": 0.0}
    assert by["agent 2"]["generate"] == 1.0 and by["agent 2"]["tasks"] == 2 and len(by) == 2
    own = next(r for r in table["rows"] if r["own_task"])
    assert own["task_name"] == "team" and own["share"] is None
    # no names at all: the table says so by leaving the split out
    assert build_task_waits(unnamed, done, 0, 500, [])[0]["by_name"] is None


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

    async def main():  # the `lag` layer starts the loop's heartbeat
        await asyncio.sleep(0.25)
        t0 = time.time()
        time.sleep(0.4)  # blocks the event loop
        t1 = time.time()
        await asyncio.sleep(0.25)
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


def test_auto_argument():
    assert auto.resolve_layers(True) == ("threads", "waits", "lag", "sandbox") == auto.DEFAULT_LAYERS
    assert auto.resolve_layers(False) == auto.resolve_layers(None) == auto.resolve_layers([]) == ()
    assert auto.resolve_layers(["http", "threads"]) == ("threads", "http")
    for bad in ("threads", ["thread"], {"http": True}, ["threads", "nope"]):
        with pytest.raises(ValueError):
            auto.resolve_layers(bad)


def test_overhead_per_call(cap, capsys):
    """Prints the cost of the two hottest wrappers (docs/HOOKS.md quotes these lines). No bound is asserted: the
    numbers depend on the machine.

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
