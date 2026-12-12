"""
`track` and `actor` on a rollout that drives its own sandboxes: a team of two agents, each with a local box (a
directory on the host, its commands real `bash` processes), one box with sync methods driven from the thread pool as
TRL runs blocking calls, one with async methods. The model calls are written as TRL's rollout loop hook writes them.

    sbatch -p <cpu partition> tests/unit.sbatch
"""

import asyncio
import json
import os
import shutil
import subprocess
import time
import zipfile

import pytest

from trl_asyncgrpo_profile import actor, bundlefile, track
from trl_asyncgrpo_profile.build import bundle
from trl_asyncgrpo_profile.capture import auto, tools
from trl_asyncgrpo_profile.capture.spanlog import SpanLog


def records(path):
    out = []
    for f in sorted(os.listdir(path)):
        if f.endswith(".jsonl"):
            out += [json.loads(line) for line in open(os.path.join(path, f)) if line.strip()]
    return out


def entries(path):
    with zipfile.ZipFile(path) as z:
        e = {n: json.loads(z.read(n)) for n in z.namelist() if n.endswith(".json")}
        e.update({f"extra/{k}.json": bundlefile.load_extra(z, ex) for k, ex in e["manifest.json"]["extras"].items()})  # whatever layout write_extra chose
        return e


@pytest.fixture
def cap(tmp_path):
    auto.install(auto.DEFAULT_LAYERS)
    log = SpanLog(str(tmp_path / "cap"), "rollout")
    tools._activate(log)
    yield log
    auto.restore()
    log.close()
    tools._activate(None)


class LocalBox:
    """A sandbox that is a directory on the host."""

    def __init__(self, root):
        self.root = root

    def start(self):
        os.makedirs(self.root)
        return self

    def exec(self, command, timeout=10):
        return subprocess.run(["bash", "-c", command], cwd=self.root, capture_output=True, text=True, timeout=timeout)

    def stop(self):
        shutil.rmtree(self.root)


class AsyncLocalBox(LocalBox):
    async def start(self):
        return LocalBox.start(self)

    async def exec(self, command, timeout=10):
        proc = await asyncio.create_subprocess_exec("bash", "-c", command, cwd=self.root)
        await asyncio.wait_for(proc.wait(), timeout)
        return proc

    async def stop(self):
        LocalBox.stop(self)


def test_a_team_rollout_gets_one_lane_per_agent(cap, tmp_path):
    def model_call(reqs):
        # what the rollout loop's `_post` hook writes for one request, in the task that sends it
        t0 = time.time()
        time.sleep(0.02)
        rid = len(reqs)
        cap.rec("req", id=rid, t0=t0, t1=time.time(), p=10, c=5, sub=tools.sub_index())
        reqs.append(rid)

    async def main():
        tools.rollout_of.set(7)
        tools.subs.set({})
        tools.sub_names.set({})
        reqs = []
        tools.turn_reqs.set(reqs)
        loop = asyncio.get_running_loop()
        t0 = time.time()
        a = track(LocalBox(str(tmp_path / "a")), backend="local", image="img", actor="agent-001")
        b = track(AsyncLocalBox(str(tmp_path / "b")), backend="local", image="img", actor="agent-002")
        await asyncio.gather(loop.run_in_executor(None, a.start), b.start())
        await loop.run_in_executor(None, a.exec, "mkdir -p work")  # before any model call: setup

        async def agent(name, box, commands):
            with actor(name):
                for command in commands:
                    model_call(reqs)
                    await (box.exec(command) if box is b else loop.run_in_executor(None, box.exec, command))
                model_call(reqs)

        await asyncio.gather(agent("agent-001", a, ["ls", "exit 3", "printf 42 > work/answer.txt"]), agent("agent-002", b, ["echo hi"]))
        await loop.run_in_executor(None, a.exec, "cat work/answer.txt")  # the grade, outside any agent: still agent-001's box
        await asyncio.gather(loop.run_in_executor(None, a.stop), b.stop())
        cap.rec("rollout", id=7, g=0, t0=t0, t1=time.time(), reqs=reqs, ok=True)

    t0 = time.time()
    asyncio.run(main())
    cap.flush()
    recs = records(cap.out)
    trials = [r for r in recs if r["k"] == "trial"]
    assert len(trials) == 1 and trials[0]["agent"] == "direct" and trials[0]["ro"] == 7
    assert [(r["sub"], r["backend"]) for r in recs if r["k"] == "sbx0"] == [(0, "local"), (1, "local")]
    assert sorted(r["ok"] for r in recs if r["k"] == "sbx") == [True, True]
    assert {r["sub"]: r["name"] for r in recs if r["k"] == "tname"} == {0: "agent-001", 1: "agent-002"}
    calls = [(r["name"], r["a"]["phase"], r["a"].get("rc"), r["sub"]) for r in recs if r["k"] == "tool" and r["a"].get("src") == "sandbox"]
    assert sorted(calls, key=str) == sorted([("start", "start", None, 0), ("start", "start", None, 1), ("exec mkdir", "setup", 0, 0),
                                             ("exec ls", "agent", 0, 0), ("exec exit", "agent", 3, 0), ("exec printf", "agent", 0, 0), ("exec echo", "agent", 0, 1),
                                             ("exec cat", "agent", 0, 0), ("stop", "teardown", None, 0), ("stop", "teardown", None, 1)], key=str)  # fmt: skip
    # the sync box's calls run in TRL's thread calls, which count their time; the async box's are counted themselves
    assert all(r["a"].get("nested") for r in recs if r["k"] == "tool" and r["a"].get("src") == "sandbox" and r["a"]["sb"] == 0)
    assert sorted(r["sub"] for r in recs if r["k"] == "req") == [0, 0, 0, 0, 1, 1]

    trainer = SpanLog(cap.out, "trainer_r0")
    t1 = time.time()
    trainer.span("fetch", t0, t1, step=1)
    trainer.span("step", t0, t1 + 0.1, step=1)
    trainer.close()
    path, manifest, _ = bundle.build_bundle(cap.out, str(tmp_path / "cap.agprof"))
    e = entries(path)
    sb = e["extra/sandboxes.json"]
    assert sb["ro"] == [7, 7] and sb["sub"] == [0, 1] and sb["level"] == ["host", "host"]
    ro = e["extra/rollouts.json"]
    i = ro["id"].index(7)
    assert ro["names"][i] == {"0": "agent-001", "1": "agent-002"} and sorted(ro["gen_sub"][i]) == [0, 0, 0, 0, 1, 1]
    assert ro["join"][i] == "same process" and sorted(ro["sb"][i]) == sb["sb"]
    t = e["extra/tools.json"]
    A = lambda k: t["attrs"][t["attr"][k] - 1] if t["attr"][k] else {}  # noqa: E731
    phase = {t["names"][n]: A(k).get("phase") for k, n in enumerate(t["name"]) if A(k).get("src") == "sandbox"}
    # no verification event: the grade, after the rollout's last model call, is only known to come after it
    assert phase["exec cat"] == "after" and phase["exec mkdir"] == "setup" and phase["exec ls"] == "agent"
    split = ro["agent_split"][i]
    assert split["calls"] == 6 and split["n_tools"] == 4
    assert manifest["capture"]["build_problems"] == {}


def test_track_and_actor_do_nothing_without_a_capture(tmp_path):
    box = LocalBox(str(tmp_path / "a"))
    assert track(box, actor="agent-001") is box and "exec" not in vars(box)
    with actor("agent-001"):
        assert box.start().exec("echo ok").stdout == "ok\n"
    box.stop()
