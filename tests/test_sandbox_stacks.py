"""
Stacks inside sandboxes (capture/sandbox_stacks.py) on real boxes: a box in its own user, pid and mount namespaces
(`unshare -Urpmf`, like a rootless container) sampled from the host, and the same box standing in for an HF Sandbox,
where py-spy is uploaded and runs inside. The agent is a Python process that starts a Python tool with
`subprocess.Popen(..., shell=True)`, as mini-swe-agent does. Needs py-spy (`AGPROF_PYSPY` or next to this Python),
`unshare` and `nsenter`.

    sbatch -p <cpu partition> tests/sandbox.sbatch
"""

import asyncio
import json
import os
import subprocess
import threading
import time

import pytest

from trl_asyncgrpo_profile.capture import sandbox_stacks as stk
from trl_asyncgrpo_profile.capture import tools
from trl_asyncgrpo_profile.capture.sandbox import Box
from trl_asyncgrpo_profile.capture.spanlog import SpanLog

sbx_stacks_box = pytest.importorskip("sbx_stacks_box")
if stk.pyspy_binary() is None or not sbx_stacks_box.unshare_works():
    pytest.skip("needs py-spy and unprivileged user namespaces", allow_module_level=True)


@pytest.fixture
def log(tmp_path, monkeypatch):
    monkeypatch.setenv("AGPROF_SANDBOX_STACKS", "1")
    monkeypatch.setenv("AGPROF_SANDBOX_STACKS_CHUNK_S", "2")
    log = SpanLog(str(tmp_path / "cap" / "ext"), "envsrv-1")
    tools._activate(log)
    yield log
    log.close()
    tools._activate(None)


def records(log):
    log._f.flush()
    with open(os.path.join(log.out, f"{log.lane}.jsonl")) as f:
        return [json.loads(line) for line in f if line.strip()]


def stacks_of(log, r):
    with open(os.path.join(log.out, r["file"])) as f:
        return f.read()


async def agent_run(cls, tmp_path, wait_for_thread):
    """Start a box, start stacks on it, run the agent (one long exec), stop. Returns the box's facts."""
    (tmp_path / "agent.py").write_text(sbx_stacks_box.AGENT)
    (tmp_path / "tool.py").write_text(sbx_stacks_box.TOOL)
    env = sbx_stacks_box.make(cls, tmp_path)
    box = Box(0, "a0000001", "env")
    assert stk.stacks_wanted(box)
    await env.start(force_build=False)
    try:
        facts = (await env.exec("readlink /proc/self/ns/pid; id -u")).stdout.split()
        kit = tmp_path / "kit"
        kit.mkdir()
        info = {"pidns": facts[0], "uid": int(facts[1]), "d": str(kit)}
        await stk.start(env, box, info)
        stk.agent(env, box, True)
        r = await env.exec(f"python3 {tmp_path}/agent.py {tmp_path}/tool.py; echo pid1=$(cat /proc/1/comm)")
        stk.agent(env, box, False)
        assert r.return_code == 0 and "pid1=sleep" in r.stdout  # the agent ran inside the box, untouched
        await stk.stop(env, box)
        if wait_for_thread:  # the host sampler writes its last chunks from its thread
            for _ in range(100):
                if [x for x in records(tools._LOG) if x["k"] == "sbstk" and "chunks" in x]:
                    break
                await asyncio.sleep(0.1)
    finally:
        await env.stop(delete=True)
    return info


def check_chunks(log, clk):
    recs = records(log)
    on = [r for r in recs if r["k"] == "sbstk" and "on" in r]
    assert on and on[0]["on"] and on[0]["rate"] == 10 and on[0]["chunk_s"] == 2, on
    end = [r for r in recs if r["k"] == "sbstk" and "chunks" in r]
    assert end and end[0]["why"] is None and end[0]["samples"] > 0, end
    chunks = [r for r in recs if r["k"] == "istk"]
    assert chunks and all(r["clk"] == clk and r["sb"] == 0 and r["t1"] >= r["t0"] and r["n"] > 0 for r in chunks)
    agent = [r for r in chunks if "agent_loop" in stacks_of(log, r)]
    tool = [r for r in chunks if "tool_work" in stacks_of(log, r)]
    assert agent and tool, [(r["pid"], r["anc"]) for r in chunks]
    a_pid = agent[0]["pid"]
    assert {r["pid"] for r in agent} == {a_pid} and len(agent) >= 2  # back-to-back windows of the same process
    for r0, r1 in zip(agent, agent[1:]):  # windows of at most 2 s, in order, never overlapping
        assert r1["t0"] >= r0["t1"] - 1e-6 and r0["t1"] - r0["t0"] <= 2.0 + 1e-6
    # a chunk's samples are its time on the process at 10 Hz (the agent thinks 2.5 s, waits on its tool, thinks 1.5 s)
    assert 0.7 * 10 * (agent[-1]["t1"] - agent[0]["t0"]) <= sum(r["n"] for r in agent) <= 1.2 * 10 * (agent[-1]["t1"] - agent[0]["t0"])
    # the tool's ancestry, in box pids, goes through the agent: that is how a chunk finds its command
    assert all(a_pid in r["anc"] for r in tool) and all(r["pid"] != a_pid for r in tool)
    assert all(r["pid"] < 1000 for r in chunks)  # box pids, not host pids
    # frames are function names and base names (py-spy's default), never the box's paths
    text = "".join(stacks_of(log, r) for r in chunks)
    assert "agent_think (agent.py:" in text and "tool_work (tool.py:" in text and str(log.out) not in text
    return chunks


def test_host_py_spy_on_a_box_in_its_own_pid_namespace(log, tmp_path):
    asyncio.run(agent_run(sbx_stacks_box.NsBox, tmp_path, True))
    chunks = check_chunks(log, "host")
    on = [r for r in records(log) if r["k"] == "sbstk" and "on" in r][0]
    assert on["how"] == "host"  # rootless-container rules: the user owns the box's user namespace
    end = [r for r in records(log) if r["k"] == "sbstk" and "chunks" in r][0]
    assert end["runs"] == 2 and end["capped"] == 0  # one long-lived py-spy each for the agent and its tool


DAEMON = "import time\ndef serve():\n    time.sleep(60)\nserve()\n"
LATE = "import time\ndef grade():\n    t = time.time()\n    while time.time() - t < 2.5:\n        pass\ngrade()\n"


async def agent_among_others(cls, tmp_path, kill_box=False):
    """A box with a long-lived Python daemon started before the agent (like Harbor's in-box exec server), the agent
    run, then a Python process from a later exec (like the verifier). With `kill_box`, the box dies 3 s into the
    agent run. Returns the box pids of the daemon and the late process (or None)."""
    (tmp_path / "agent.py").write_text(sbx_stacks_box.AGENT)
    (tmp_path / "tool.py").write_text(sbx_stacks_box.TOOL)
    (tmp_path / "daemon.py").write_text(DAEMON)
    (tmp_path / "late.py").write_text(LATE)
    env = sbx_stacks_box.make(cls, tmp_path)
    box = Box(0, "a0000001", "env")
    await env.start(force_build=False)
    late = None
    try:
        facts = (await env.exec("readlink /proc/self/ns/pid; id -u")).stdout.split()
        kit = tmp_path / "kit"
        kit.mkdir()
        await stk.start(env, box, {"pidns": facts[0], "uid": int(facts[1]), "d": str(kit)})
        daemon = int((await env.exec(f"setsid python3 {tmp_path}/daemon.py </dev/null >/dev/null 2>&1 & echo $!")).stdout.split()[-1])
        await asyncio.sleep(3.5)  # the daemon is old enough to be picked, were it eligible (and older than the inside slack)
        stk.agent(env, box, True)
        run = asyncio.ensure_future(env.exec(f"python3 {tmp_path}/agent.py {tmp_path}/tool.py"))
        if kill_box:
            await asyncio.sleep(3.0)
            os.kill(env.pid1, 9)  # the box's PID 1: every process of the box dies with it
        await run
        stk.agent(env, box, False)
        if not kill_box:
            await asyncio.sleep(3.0)  # past the scan's tail after the agent window
            late = int((await env.exec(f"python3 {tmp_path}/late.py & echo $!; wait")).stdout.split()[0])
        await stk.stop(env, box)
        for _ in range(100):
            if [x for x in records(tools._LOG) if x["k"] == "sbstk" and "chunks" in x]:
                break
            await asyncio.sleep(0.1)
    finally:
        await env.stop(delete=True)
    return daemon, late


@pytest.mark.parametrize("cls", [sbx_stacks_box.NsBox, sbx_stacks_box.HFStandIn], ids=["host", "inside"])
def test_only_the_agents_processes_are_sampled(log, tmp_path, monkeypatch, cls):
    monkeypatch.setenv("AGPROF_SANDBOX_PULL_S", "3")
    daemon, late = asyncio.run(agent_among_others(cls, tmp_path))
    chunks = [r for r in records(log) if r["k"] == "istk"]
    pids = {r["pid"] for r in chunks}
    text = "".join(stacks_of(log, r) for r in chunks)
    assert daemon not in pids and late not in pids and "serve (" not in text and "grade (" not in text, pids
    assert "agent_think (agent.py:" in text and "tool_work (tool.py:" in text


def test_long_runs_restart_and_keep_their_windows(log, tmp_path, monkeypatch):
    """A py-spy run ends after AGPROF_SANDBOX_PULL_S; a process that outlives it gets another, and the windows of both
    runs cover the process with no gap longer than the restart."""
    monkeypatch.setenv("AGPROF_SANDBOX_PULL_S", "2")
    asyncio.run(agent_run(sbx_stacks_box.NsBox, tmp_path, True))
    recs = records(log)
    end = [r for r in recs if r["k"] == "sbstk" and "chunks" in r][0]
    agent = sorted((r for r in recs if r["k"] == "istk" and "agent_loop" in stacks_of(log, r)), key=lambda r: r["t0"])
    # the agent is sampled for ~5 s: at least two runs of 2 s (three when the scan picks it early), plus the tool's
    assert end["runs"] >= 3 and len(agent) >= 2, (end, agent)
    assert all(b["t0"] - a["t1"] < 0.6 for a, b in zip(agent, agent[1:]))


def test_a_box_that_dies_keeps_what_was_sampled(log, tmp_path):
    asyncio.run(agent_among_others(sbx_stacks_box.NsBox, tmp_path, kill_box=True))
    recs = records(log)
    agent = [r for r in recs if r["k"] == "istk" and "agent_think" in stacks_of(log, r)]
    end = [r for r in recs if r["k"] == "sbstk" and "chunks" in r][0]
    # py-spy writes its file when its process goes away: the ~2 s the agent ran under py-spy before the box died (10 Hz)
    assert agent and sum(r["n"] for r in agent) >= 10 and end["why"] is None, (agent, end)


def test_chrometrace_becomes_windows_of_samples():
    t0 = 1000.0
    ev = lambda ph, ts, name, line=1, tid=1: {"ph": ph, "ts": ts * 1e6, "pid": 7, "tid": tid, "name": name,  # noqa: E731
                                              "args": {"filename": f"/usr/lib/python3.12/site-packages/pkg/{name}.py", "line": line}}  # fmt: skip
    events = [ev("B", 0.0, "main"), ev("B", 0.0, "work"), ev("E", 1.5, "work"), ev("B", 1.5, "wait"),  # main;work 0-1.5 s
              ev("B", 0.5, "loop", tid=2),  # a second thread from 0.5 s, merged as py-spy's raw format merges them
              ev("E", 3.0, "wait"), ev("E", 3.0, "main"), ev("E", 3.0, "loop", tid=2)]  # fmt: skip
    events.sort(key=lambda e: e["ts"])
    w = stk.windows(json.dumps(events), t0, t0 + 3.2, 2.0, 10)
    assert w == {t0: {"main (pkg/main.py:1);work (pkg/work.py:1)": 15, "main (pkg/main.py:1);wait (pkg/wait.py:1)": 5, "loop (pkg/loop.py:1)": 15},
                 t0 + 2.0: {"main (pkg/main.py:1);wait (pkg/wait.py:1)": 10, "loop (pkg/loop.py:1)": 10}}  # fmt: skip
    assert stk.windows("not json", t0, t0 + 1, 2.0, 10) == {} and stk.short_file("/srv/app/run.py") == "run.py"


def test_inside_py_spy_through_upload_and_exec(log, tmp_path, monkeypatch):
    monkeypatch.setenv("AGPROF_SANDBOX_PULL_S", "3")  # periodic pulls, then the final one at stop
    asyncio.run(agent_run(sbx_stacks_box.HFStandIn, tmp_path, False))
    chunks = check_chunks(log, "sb")
    on = [r for r in records(log) if r["k"] == "sbstk" and "on" in r][0]
    assert on["how"] == "inside"
    assert isinstance(on["pid"], int) and 1 < on["pid"] < 1000  # the sampler's box pid: the builder folds its processes
    assert not list((tmp_path / "kit" / "stk").glob("c.*"))  # every chunk file was pulled and removed in the box


def test_failures_turn_stacks_off_with_a_reason(log, tmp_path):
    async def main():
        env = sbx_stacks_box.make(sbx_stacks_box.NsBox, tmp_path, "x")
        hf = sbx_stacks_box.make(sbx_stacks_box.HFStandIn, tmp_path, "y")
        await stk.start(env, Box(0, "a1", "env"), {"pidns": os.readlink("/proc/self/ns/pid"), "uid": 0, "d": "/tmp"})
        await stk.start(env, Box(1, "a1", "env"), None)
        await stk.start(hf, Box(2, "a1", "env"), {"pidns": "pid:[1]", "uid": 1000, "d": "/tmp"})
        await stk.start(hf, Box(3, "a1", "env"), None)
        await stk.start(env, Box(4, "a1", "env"), {"pidns": "pid:[1]", "uid": 0, "d": "/tmp"})
        for sb in range(5):
            await stk.stop(env, Box(sb, "a1", "env"))  # nothing to stop: returns at once

    asyncio.run(main())
    for _ in range(100):  # a box seen from the host gets its record from its sampler thread, once /proc was walked
        if len({r["sb"] for r in records(log) if r["k"] == "sbstk"}) == 5:
            break
        time.sleep(0.1)
    why = {r["sb"]: r["why"] for r in records(log) if r["k"] == "sbstk"}
    assert all(not r["on"] for r in records(log) if r["k"] == "sbstk")
    assert why == {0: "the sandbox shares the OpenEnv server's pid namespace", 1: "no pid namespace from the install exec",
                   2: "not root inside", 3: "in-box kit not installed", 4: "the sandbox's processes are not visible from the host"}  # fmt: skip


def test_one_sandbox_in_n(monkeypatch):
    monkeypatch.setenv("AGPROF_SANDBOX_STACKS", "4")
    assert [sb for sb in range(10) if stk.stacks_wanted(Box(sb, "a1", "env"))] == [0, 4, 8]
    assert not stk.stacks_wanted(Box(0, "a1", "verifier__0")) and not stk.stacks_wanted(Box(0, None, "env"))
    monkeypatch.setenv("AGPROF_SANDBOX_STACKS", "")
    assert not stk.stacks_wanted(Box(0, "a1", "env"))


def test_pull_parser_is_strict():
    text = ("== off ptrace denied; rm -rf /\n== index 0 80\nk 12 7,1 100.5 102.5 0 0\nk 12 7,1 bad\nk 13 - 101.0 103.0 0 0\n"
            "== c c.12.0 40\nmain (a.py:3);work (b.py:9) 17\nnot a stack line\n== c ../etc 9\nx 1\n== c c.13.0 5\n\x01bin 4\n== end\n")  # fmt: skip
    index, chunks, why, ok = stk.parse_pull(text)
    assert ok and why == "ptrace denied rm rf"
    assert index == [{"pid": 12, "anc": [7, 1], "t0": 100.5, "t1": 102.5, "k": 0, "rc": 0},
                     {"pid": 13, "anc": [], "t0": 101.0, "t1": 103.0, "k": 0, "rc": 0}]  # fmt: skip
    assert chunks == {"c.12.0": "main (a.py:3);work (b.py:9) 17\nnot a stack line", "c.13.0": "\x01bin 4"}


def _server_run(tmp_path, go):
    """The OpenEnv server's self-sampling thread under a trainer that samples (capture.json says so): with `go`, the
    trainer's window opens 1 s in and closes 3 s later while the main thread spins; without, it never opens and the
    server stops after 2 s. Returns the srvstk records and the capture directory. The thread is started by hand: under
    `agprof exec` it starts with the server's log, and the trainer's window cannot be timed from a test."""
    from trl_asyncgrpo_profile.capture import sandbox
    from trl_asyncgrpo_profile.capture.ptrace import allow_ptrace

    allow_ptrace()  # as `agprof exec` does: py-spy, a child, may read this process
    out = tmp_path / "srv"
    (out / "ext").mkdir(parents=True)
    (out / "capture.json").write_text(json.dumps({"collectors": {"pyspy": {"steps": [2, 3]}}}))
    slog = SpanLog(str(out / "ext"), "envsrv-node-a-1")
    stop = threading.Event()
    th = threading.Thread(target=sandbox._server_stacks, args=(sandbox._State(str(out)), slog, stop), daemon=True)
    th.start()
    time.sleep(1.0)
    if go:
        (out / "pyspy_go").touch()

        def spin_in_the_loop():
            t = time.time()
            while time.time() - t < 3.0:
                pass

        time.sleep(1.5)  # py-spy is started on the next 1 s tick, and needs a moment to attach
        spin_in_the_loop()
        (out / "pyspy_stop").touch()
    else:
        time.sleep(1.0)
        stop.set()
    th.join(30)
    slog.close()
    recs = [json.loads(x) for x in (out / "ext" / "envsrv-node-a-1.jsonl").read_text().splitlines()]
    return [r for r in recs if r["k"] == "srvstk"], out


def test_env_server_samples_itself_over_the_trainers_window(tmp_path):
    recs, out = _server_run(tmp_path, go=True)
    assert recs[0]["on"] is True and recs[0]["how"] == "trainer" and recs[0]["rate"] == 100, recs
    end = recs[-1]
    assert end["file"] == "flame_envsrv-node-a-1.txt" and end["why"] is None and end["t1"] - end["t0"] < 15, end
    flame = (out / "ext" / end["file"]).read_text()
    assert "spin_in_the_loop" in flame and "MainThread" in flame


def test_env_server_says_when_the_trainers_window_never_came(tmp_path):
    recs, _ = _server_run(tmp_path, go=False)
    assert [(r.get("on"), r.get("why")) for r in recs] == [(False, "the trainer's py-spy window did not come while this server ran")]


def test_one_proc_walk_serves_every_box_for_half_a_second():
    """A process started right after a walk of /proc is not seen until the walk is NS_MAX_AGE_S old: one walk serves
    every box's sampler for that long, whatever namespace each asks for."""
    ns = os.readlink("/proc/self/ns/pid")
    time.sleep(stk.NS_MAX_AGE_S + 0.1)
    assert os.getpid() in stk.box_processes(ns)  # a fresh walk
    p = subprocess.Popen(["sleep", "5"])
    try:
        stk.box_processes("pid:[1]")  # another box, from the same walk
        assert p.pid not in stk.box_processes(ns)
        time.sleep(stk.NS_MAX_AGE_S + 0.1)
        assert p.pid in stk.box_processes(ns)
    finally:
        p.kill()
        p.wait()
