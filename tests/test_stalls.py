"""
Event-loop stall records (capture/stalls.py) on real loops: the stdlib asyncio loop and uvloop (skipped where uvloop
is not installed), each blocked on purpose by a callback that sleeps, one that spins on the CPU, one that spins on a
CPU shared with another process, and a thread that holds the GIL. Every assertion is on the records read back from
disk, turned into the viewer's data by build_stalls.

    uv run --no-project --with pytest --with uvloop env PYTHONPATH=src pytest -q -s tests/test_stalls.py
"""

import asyncio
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
    auto.install(("lag",))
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
        await asyncio.sleep(0.35)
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
    out = build_stalls(recs, t0 - 1, t1 + 1)
    assert out is not None, recs
    long = [s for s in out["stalls"] if s["d"] > 0.25]
    assert len(long) == 1, out["stalls"]
    s = long[0]
    by = {}
    for k, n in s["st"]:
        ids, b, f = out["stacks"][k]
        by[out["frames"][ids[f]] if f >= 0 else None] = by.get(out["frames"][ids[f]] if f >= 0 else None, 0) + n
    return s, by, out


def blocking_sleep(s):
    time.sleep(s)


def blocking_spin(s):
    end = time.perf_counter() + s
    while time.perf_counter() < end:
        pass


@pytest.mark.parametrize("factory", LOOPS)
def test_a_sleeping_callback_is_off_cpu_and_named(log, factory):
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
def test_a_thread_holding_the_gil_shows_as_off_cpu_and_other_threads_cpu(log, factory):
    """`sum(range(n))` runs in C without letting go of the GIL: the loop thread, waiting for it, is off CPU, and the
    process's other threads are on CPU for the stall."""
    n = 2_000_000
    c = time.perf_counter()
    sum(range(n))
    n = int(n * 0.6 / (time.perf_counter() - c))  # about 0.6 s

    async def block():
        th = threading.Thread(target=lambda: sum(range(n)), name="gil-hog")
        await asyncio.sleep(0.01)
        th.start()
        while th.is_alive():
            await asyncio.sleep(0.01)

    t0, t1 = run(factory, block)
    s, _, _ = the_stall(log, t0, t1)
    assert s["off"] > 0.6 and s["cpu"] < 0.3, s
    assert s["oth"] > 0.5, s  # in cores, over the window


def test_overhead_with_no_stall(log, capsys):
    """Prints what the watchdog costs when nothing stalls: its thread's CPU per second on an idle loop, and the
    throughput of a loop running short CPU-bound callbacks with and without the heartbeat (docs/HOOKS.md quotes it)."""

    def cpu_of(name):
        t = next(t for t in threading.enumerate() if t.name == name)
        with open(f"/proc/self/task/{t.native_id}/schedstat") as fh:
            return int(fh.read().split()[0]) / 1e9

    async def idle():
        hb = asyncio.ensure_future(auto.heartbeat())
        await asyncio.sleep(0.2)
        c0, l0 = cpu_of("agprof-loopwatch"), time.thread_time()
        await asyncio.sleep(3.0)
        c1, l1 = cpu_of("agprof-loopwatch"), time.thread_time()
        hb.cancel()
        await asyncio.gather(hb, return_exceptions=True)
        return (c1 - c0) / 3.0, (l1 - l0) / 3.0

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

    watch_cpu, loop_cpu = asyncio.run(idle())
    rates = {k: [] for k in ("off", "on")}
    for _ in range(3):
        for k in rates:
            rates[k].append(asyncio.run(work(k == "on")))
    off, on = max(rates["off"]), max(rates["on"])
    with capsys.disabled():
        print(f"\nloop watchdog, python {sys.version.split()[0]}: idle loop, watchdog thread {watch_cpu * 1e3:.3f} ms CPU/s, loop thread "
              f"{loop_cpu * 1e3:.3f} ms CPU/s (heartbeat included); busy loop {off:,.0f} callbacks/s without the heartbeat, "
              f"{on:,.0f} with it and its watchdog ({(on - off) / off:+.2%})")
