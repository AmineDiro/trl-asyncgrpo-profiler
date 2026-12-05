"""
Event-loop stall records (capture/stalls.py) on real loops: the stdlib asyncio loop and uvloop (skipped where uvloop
is not installed), each blocked on purpose by a callback that sleeps, one that spins on the CPU, one that spins on a
CPU shared with another process, a thread that holds the GIL, and a long garbage collection. Every assertion is on the
records and the py-spy dumps read back from disk, turned into the viewer's data by build_stalls. The dumps need py-spy
(the `--with py-spy` below, or AGPROF_PYSPY).

    uv run --no-project --with pytest --with uvloop --with py-spy env PYTHONPATH=src pytest -q -s tests/test_stalls.py
"""

import asyncio
import dataclasses
import gc
import json
import os
import re
import subprocess
import sys
import threading
import time

import pytest

from trl_asyncgrpo_profile.build.stalls import build_stalls
from trl_asyncgrpo_profile.capture import auto, tools
from trl_asyncgrpo_profile.capture.spanlog import SpanLog


def _uvloop():
    uvloop = pytest.importorskip("uvloop")
    return uvloop.new_event_loop()


LOOPS = [pytest.param(asyncio.new_event_loop, id="asyncio"), pytest.param(_uvloop, id="uvloop")]


@pytest.fixture
def log(tmp_path):
    auto.install(())  # the tests start `heartbeat` themselves
    lg = SpanLog(str(tmp_path), "rollout")
    tools._activate(lg)
    yield lg
    auto.restore()
    tools._activate(None)
    if not lg._closed:
        lg.close()


def records(lg, kind):
    lg._f.flush()
    return [r for r in map(json.loads, open(os.path.join(lg.out, "rollout.jsonl"))) if r["k"] == kind]


def run(factory, block):
    """Heartbeat on a fresh loop of `factory`; `block` (a coroutine function) runs once the heartbeat has settled."""

    async def main():
        hb = asyncio.ensure_future(auto.heartbeat())
        await asyncio.sleep(0.6)  # past SPY_GAP_S: a stall at the start does not take the stall's py-spy dump
        t0 = time.time()
        await block()
        t1 = time.time()
        await asyncio.sleep(0.35)
        hb.cancel()
        await asyncio.gather(hb, return_exceptions=True)
        await asyncio.sleep(0.15)  # the watchdog writes its record after the heartbeat's late wake-up
        return t0, t1

    loop = factory()
    try:
        return loop.run_until_complete(main())
    finally:
        loop.close()


def the_stall(lg, t0, t1):
    """The one long stall of the run, built as the viewer gets it, and its stacks' blocking frames by samples."""
    recs = records(lg, "stall")
    out = build_stalls(recs, t0 - 1, t1 + 1, lg.out)
    assert out is not None, recs
    long = [s for s in out["stalls"] if s["d"] > 0.25]
    assert len(long) == 1, out["stalls"]
    s = long[0]
    by = {}
    for k, n in s["st"]:
        ids, b, f = out["stacks"][k]
        by[out["frames"][ids[f]] if f >= 0 else None] = by.get(out["frames"][ids[f]] if f >= 0 else None, 0) + n
    return s, by, out


def dump_stack(out, s, thread):
    """The labels of `thread`'s stack in the stall's py-spy dump, root to leaf (None: not in it)."""
    k = next((k for name, _, k in s["dump"] if name == thread), None)
    return None if k is None else [out["frames"][i] for i in out["stacks"][k][0]]


def blocking_sleep(s):
    time.sleep(s)


def blocking_spin(s):
    end = time.perf_counter() + s
    while time.perf_counter() < end:
        pass


@pytest.mark.parametrize("factory", LOOPS)
def test_a_sleeping_callback_is_off_cpu_and_named(log, factory, capsys):
    async def block():
        blocking_sleep(0.5)

    t0, t1 = run(factory, block)
    s, by, out = the_stall(log, t0, t1)
    assert abs(s["d"] - 0.5) < 0.1
    assert s["off"] > 0.85 and s["cpu"] < 0.1, s
    top = max(by, key=by.get)
    assert top.startswith("blocking_sleep (test_stalls.py:"), by
    # the task and its coroutine chain, outermost first
    # (qualified names from Python 3.11)
    assert re.fullmatch(r"Task-\d+: (run\.<locals>\.)?main > (test_a_sleeping_callback_is_off_cpu_and_named\.<locals>\.)?block", s["task"]), s["task"]
    assert s["n"] >= 10
    assert out["loop"] == ("uvloop" if "uvloop" in factory.__name__ else "asyncio")
    # the py-spy dump: the loop thread first, in the sleeping callback, nobody holding the GIL but py-spy's own reads
    assert s["dump"][0][0] == "loop: MainThread", s["dump"]
    assert dump_stack(out, s, "loop: MainThread")[-1].startswith("blocking_sleep (test_stalls.py:"), dump_stack(out, s, "loop: MainThread")
    assert s["gil"] is None, s["dump"]
    assert 0 <= s["pd"][0] < 0.3 and s["pd"][1] < 1.0, s["pd"]  # py-spy started within the stall's first 0.3 s
    with capsys.disabled():
        print(f"\npy-spy dump, python {sys.version.split()[0]}, {factory.__name__}: started {s['pd'][0] * 1e3:.0f} ms after the stall began, took {s['pd'][1] * 1e3:.0f} ms")


@pytest.mark.parametrize("factory", LOOPS)
def test_a_spinning_callback_is_on_cpu_and_named(log, factory):
    async def block():
        blocking_spin(0.5)

    t0, t1 = run(factory, block)
    s, by, _ = the_stall(log, t0, t1)
    assert s["cpu"] > 0.85 and s["off"] < 0.1, s
    assert max(by, key=by.get).startswith("blocking_spin (test_stalls.py:"), by


@pytest.mark.parametrize("factory", LOOPS)
def test_a_callback_sharing_its_core_waits_for_it(log, factory):
    """The loop thread and another process spinning on one core: a good part of the stall is run delay."""
    before = os.sched_getaffinity(0)
    core = min(before)
    os.sched_setaffinity(0, {core})  # this thread (the loop's) and the child below
    hog = subprocess.Popen([sys.executable, "-c", "while True: pass"])
    try:
        time.sleep(0.3)

        async def block():
            blocking_spin(0.8)

        t0, t1 = run(factory, block)
    finally:
        hog.kill()
        hog.wait()
        os.sched_setaffinity(0, before)
    s, by, _ = the_stall(log, t0, t1)
    assert s["rq"] > 0.25 and s["cpu"] > 0.05 and s["off"] < 0.15, s
    assert max(by, key=by.get).startswith("blocking_spin"), by


@pytest.mark.parametrize("factory", LOOPS)
def test_a_thread_holding_the_gil_is_named_with_its_stack(log, factory):
    """`sum(range(n))` runs in C without letting go of the GIL: the loop thread, waiting for it, is off CPU, and the
    process's other threads are on CPU for the stall. The watchdog gets no sample (it needs the GIL), but the py-spy
    dump, taken from outside the process, has every thread's stack and marks the thread that holds the GIL."""
    n = 2_000_000
    c = time.perf_counter()
    sum(range(n))
    n = int(n * 0.6 / (time.perf_counter() - c))  # about 0.6 s
    done, leave = threading.Event(), threading.Event()  # the thread lives on after the stall, as a real one would

    async def block():
        th = threading.Thread(target=gil_hog, args=(n, done, leave), name="gil-hog")
        await asyncio.sleep(0.01)
        th.start()
        while not done.is_set():
            await asyncio.sleep(0.01)

    try:
        t0, t1 = run(factory, block)
    finally:
        leave.set()
    s, _, out = the_stall(log, t0, t1)
    assert s["off"] is not None, records(log, "stall")
    assert s["off"] > 0.6 and s["cpu"] < 0.3, s
    assert s["oth"] > 0.5, s  # in cores, over the window
    assert s["gil"] == "gil-hog", s["dump"]
    holder = [out["frames"][i] for i in out["stacks"][s["gst"]][0]]
    assert holder[-1].startswith("gil_hog (test_stalls.py:"), holder
    assert dump_stack(out, s, "gil-hog") == holder
    assert s["dump"][0][0] == "loop: MainThread", s["dump"]


def gil_hog(n, done, leave):
    sum(range(n))
    done.set()
    leave.wait()


@pytest.mark.parametrize("factory", LOOPS)
def test_a_long_garbage_collection_is_listed(log, factory):
    """A full collection over a few million live containers, on the loop thread: the stall counts it, generation 2."""
    keep = [[i] for i in range(4_000_000)]
    c = time.perf_counter()
    gc.collect()
    if time.perf_counter() - c < 0.3:
        keep *= int(0.3 / (time.perf_counter() - c)) + 1

    async def block():
        gc.collect()

    t0, t1 = run(factory, block)
    s, _, out = the_stall(log, t0, t1)
    del keep
    assert s["gc"][2] >= 1, s["gc"]
    # in the collection, holding the GIL; py-spy names the coroutine by its qualified name from Python 3.11
    assert re.search(r"(^|\.)block \(test_stalls\.py:", dump_stack(out, s, "loop: MainThread")[-1]), dump_stack(out, s, "loop: MainThread")
    assert s["dump"][0][1] == "active+gil" and s["gil"] is None, s["dump"]


def churn(stop):
    def rec(n):
        return 0 if n == 0 else 1 + rec(n - 1)

    while not stop.is_set():
        rec(30)


def test_dumps_under_thread_churn_are_rate_limited(log):
    """Threads pushing and popping frames while the loop stalls every 0.15 s for 0.2 s: py-spy reads them from outside,
    at most one dump per SPY_GAP_S, and every dump is attached to its stall."""
    from trl_asyncgrpo_profile.capture.stalls import SPY_GAP_S

    stop = threading.Event()
    ths = [threading.Thread(target=churn, args=(stop,), daemon=True) for _ in range(4)]
    for th in ths:
        th.start()

    async def block():
        end = time.time() + 4.0
        while time.time() < end:
            await asyncio.sleep(0.15)
            time.sleep(0.2)

    try:
        t0, t1 = run(asyncio.new_event_loop, block)
    finally:
        stop.set()
    time.sleep(0.5)  # the watchdog writes the records it was behind on
    out = build_stalls(records(log, "stall"), t0 - 1, t1 + 1, log.out)
    dumped = [s for s in out["stalls"] if s["dump"]] if out else []
    # the companion's file: no two dumps closer than SPY_GAP_S (a stall every 0.35 s would give one each)
    from trl_asyncgrpo_profile.build.stalls import parse_pyspy

    spy = parse_pyspy(open(os.path.join(log.out, next(f for f in os.listdir(log.out) if f.endswith(".pyspy")))).read())
    starts = sorted(t0 for t0, _, _ in spy.values())
    assert len(starts) >= 4 and min(b - a for a, b in zip(starts, starts[1:])) >= SPY_GAP_S - 0.01, starts
    # every late wake-up has its stall record, even those the watchdog, short of the GIL, never saw while they lasted
    assert len(out["stalls"]) == len([r for r in records(log, "lag") if r["t0"] >= t0 - 1]), (len(out["stalls"]), len(records(log, "lag")))
    assert dumped and all(s["dump"][0][0] == "loop: MainThread" and len(s["dump"]) >= 5 for s in dumped), out["stalls"]


def test_overhead_with_no_stall(log, capsys):
    """Prints what the watchdog costs when nothing stalls: its thread's CPU and the py-spy companion's per second on
    an idle loop, and the throughput of a loop running short CPU-bound callbacks with and without the heartbeat
    (docs/HOOKS.md quotes it)."""

    def cpu_of(name):
        t = next(t for t in threading.enumerate() if t.name == name)
        with open(f"/proc/self/task/{t.native_id}/schedstat") as fh:
            return int(fh.read().split()[0]) / 1e9

    async def idle():
        hb = asyncio.ensure_future(auto.heartbeat())
        await asyncio.sleep(0.2)
        c0, l0, s0 = cpu_of("agprof-loopwatch"), time.thread_time(), spy_cpu()
        await asyncio.sleep(3.0)
        c1, l1, s1 = cpu_of("agprof-loopwatch"), time.thread_time(), spy_cpu()
        hb.cancel()
        await asyncio.gather(hb, return_exceptions=True)
        return (c1 - c0) / 3.0, (l1 - l0) / 3.0, (s1 - s0) / 3.0

    def spy_cpu():
        from trl_asyncgrpo_profile.capture import stalls

        with open(f"/proc/{stalls._SPY.spy.pid}/stat") as fh:  # utime + stime, in clock ticks
            v = fh.read().rsplit(")", 1)[1].split()
        return (int(v[11]) + int(v[12])) / os.sysconf("SC_CLK_TCK")

    async def work(with_hb, secs=3.0):
        hb = asyncio.ensure_future(auto.heartbeat()) if with_hb else None
        await asyncio.sleep(0.2)
        n, end = 0, time.perf_counter() + secs
        while time.perf_counter() < end:
            x = 0
            for i in range(2000):  # about 40 us of Python, then yield
                x += i
            n += 1
            await asyncio.sleep(0)
        if hb is not None:
            hb.cancel()
            await asyncio.gather(hb, return_exceptions=True)
        return n / secs

    watch_cpu, loop_cpu, spy = asyncio.run(idle())
    rates = {k: [] for k in ("off", "on")}
    for _ in range(3):
        for k in rates:
            rates[k].append(asyncio.run(work(k == "on")))
    off, on = max(rates["off"]), max(rates["on"])
    with capsys.disabled():
        print(f"\nloop watchdog, python {sys.version.split()[0]}: idle loop, watchdog thread {watch_cpu * 1e3:.3f} ms CPU/s, loop thread "
              f"{loop_cpu * 1e3:.3f} ms CPU/s (heartbeat included), py-spy companion {spy * 1e3:.1f} ms CPU/s; busy loop {off:,.0f} "
              f"callbacks/s without the heartbeat, {on:,.0f} with it and its watchdog ({(on - off) / off:+.2%})")


@dataclasses.dataclass(frozen=True)
class LoopCfg:
    """The fields of capture.context.CaptureConfig the rollout child's hooks read (that module imports torch)."""

    out: str
    auto: tuple = ()
    vllm_url: str | None = None


@dataclasses.dataclass
class Rollout:
    completion_ids: list


class RolloutLoop:
    """Stands in for TRL's AsyncRolloutLoop (which needs a GPU and a vLLM server): the methods the rollout child calls
    around the hooks, `setup` and `close`, and a rollout that scores on the event loop."""

    def __init__(self, **kwargs):
        self.kwargs = kwargs

    async def setup(self):
        pass

    async def close(self):
        pass

    async def generate_one(self, prompt, group_id=0):
        await asyncio.sleep(0.01)
        score_rewards(0.5)
        return Rollout(completion_ids=[4, 5])


def score_rewards(s):
    end = time.perf_counter() + s
    while time.perf_counter() < end:
        pass
    return 1.0


@pytest.mark.parametrize("factory", LOOPS)
def test_the_rollout_worker_loop_records_its_stalls(tmp_path, factory):
    """The rollout child's path: `build_profiled_loop` (what the spawned child calls in place of `loop_cls`) puts the
    hooks in front of the user's loop class, the loop starts the heartbeat and its watchdog, a rollout blocks the loop
    in a reward function. Then the builder's `loop_stalls` (the rollout worker's Event loop tab)."""
    from trl_asyncgrpo_profile.build.legacy import build_run
    from trl_asyncgrpo_profile.capture.loop_hooks import build_profiled_loop

    out = str(tmp_path / "cap")
    loop_obj = build_profiled_loop(RolloutLoop, LoopCfg(out=out, auto=("lag",)), n=1)

    async def main():
        await loop_obj.setup()
        await asyncio.sleep(0.35)
        t0 = time.time()
        await loop_obj.generate_one([1, 2, 3])
        t1 = time.time()
        await asyncio.sleep(0.35)
        await loop_obj.close()
        await asyncio.sleep(0.15)
        return t0, t1

    loop = factory()
    try:
        t0, t1 = loop.run_until_complete(main())
    finally:
        loop.close()
        auto.restore()
        tools._activate(None)
        loop_obj._ag.close()
    recs = [json.loads(line) for line in open(os.path.join(out, "rollout.jsonl"))]
    stalls = [r for r in recs if r["k"] == "stall" and r["t1"] - r["t0"] > 0.3]
    assert len(stalls) == 1 and stalls[0]["cpu"] / stalls[0]["win"] > 0.85, stalls
    (rec,) = stalls
    # the rollout's task, through the hook's generate_one into the user's
    assert re.search(r"main > (LoopHooks\.)?generate_one > (RolloutLoop\.)?generate_one$", rec["tasks"][0][0]), rec["tasks"]
    s, b, f, _ = max(rec["stacks"], key=lambda x: x[3])
    assert s.split(";")[f].startswith("score_rewards (test_stalls.py:"), s

    # the bundle's rollout worker stalls: the capture above, moved onto a trainer's steps so the builder keeps it
    from test_build import T, write_capture

    shift = T + 12 - rec["t0"]
    moved = [dict(r, t0=r["t0"] + shift, t1=r["t1"] + shift) for r in recs if r["k"] == "stall"]
    run, _ = build_run(write_capture(tmp_path / "run", extra_rollout=moved), "run")
    L = run["loop_stalls"]
    (big,) = [x for x in L["stalls"] if x["d"] > 0.3]
    ids, b, f = L["stacks"][max(big["st"], key=lambda v: v[1])[0]]
    assert L["frames"][ids[f]].startswith("score_rewards (test_stalls.py:") and big["cpu"] > 0.85
