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
        r = await env.exec(f"python3 {tmp_path}/agent.py {tmp_path}/tool.py; echo pid1=$(cat /proc/1/comm)")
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
    assert on and on[0]["on"] and on[0]["rate"] == 20 and on[0]["chunk_s"] == 2, on
    end = [r for r in recs if r["k"] == "sbstk" and "chunks" in r]
    assert end and end[0]["why"] is None and end[0]["samples"] > 0, end
    chunks = [r for r in recs if r["k"] == "istk"]
    assert chunks and all(r["clk"] == clk and r["sb"] == 0 and r["t1"] >= r["t0"] and r["n"] > 0 for r in chunks)
    agent = [r for r in chunks if "agent_loop" in stacks_of(log, r)]
    tool = [r for r in chunks if "tool_work" in stacks_of(log, r)]
    assert agent and tool, [(r["pid"], r["anc"]) for r in chunks]
    a_pid = agent[0]["pid"]
    assert {r["pid"] for r in agent} == {a_pid} and len(agent) >= 2  # back-to-back chunks of the same process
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
    why = {r["sb"]: r["why"] for r in records(log) if r["k"] == "sbstk"}
    assert all(not r["on"] for r in records(log) if r["k"] == "sbstk")
    assert why == {0: "the sandbox shares the env server's pid namespace", 1: "no pid namespace from the install exec",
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
    assert chunks == {"c.12.0": {"main (a.py:3);work (b.py:9)": 17}, "c.13.0": {}}
