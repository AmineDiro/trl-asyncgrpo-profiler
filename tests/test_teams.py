"""
`teams` (capture/teams.py, build/teams.py) on a team of two agents with local boxes (a directory each, commands real
`bash` processes with the box's BASH_ENV hook) and a real board CLI shaped like the example's `legion-tool` (fcntl
lock, the board file read line by line, `wait` polling), run as a subprocess. The board mount is a directory on the
host here, so the script and its prelude get that path in place of /run/legion-board.

    sbatch -p <cpu partition> tests/unit.sbatch
"""

import asyncio
import json
import os
import subprocess
import sys
import time
import zipfile

import pytest

from trl_asyncgrpo_profile import actor, bundlefile, teams, track
from trl_asyncgrpo_profile.build import bundle
from trl_asyncgrpo_profile.capture import auto, tools
from trl_asyncgrpo_profile.capture.spanlog import SpanLog


BOARD_CLI = r'''#!/usr/bin/env python3
import fcntl, json, os, sys, time

AGENT = __AGENT__
BOARD = "/run/legion-board/board.jsonl"


def load():
    with open(BOARD, "a+") as f:
        fcntl.flock(f, fcntl.LOCK_SH)
        f.seek(0)
        return [json.loads(line) for line in f if line.strip()]


def post(text):
    with open(BOARD, "a+") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        f.seek(0)
        n = len([line for line in f if line.strip()]) + 1
        f.write(json.dumps({"id": n, "sender": AGENT, "body": text}) + "\n")
    return {"id": n}


def wait(timeout=1):
    end = time.time() + timeout
    while len(load()) < 3 and time.time() < end:  # a third message never comes: polls until the timeout
        time.sleep(0.2)
    return {"events": [m["body"] for m in load()]}


try:
    args = json.loads(sys.argv[3])
    print(json.dumps({"message_board.post": post, "message_board.wait": wait}[sys.argv[1]](**args)))
except Exception as error:
    print(json.dumps({"error": f"{type(error).__name__}: {error}"}))
    sys.exit(1)
'''


class LocalBox:
    """A sandbox that is a directory on the host, with the board mounted at `board` and the container env `env`."""

    def __init__(self, root, board, env):
        self.root, self.board, self.env = root, board, env

    def start(self):
        os.makedirs(self.root)
        return self

    def exec(self, command, timeout=10):
        env = {**os.environ, **self.env, "PATH": f"{self.root}:{os.environ['PATH']}"}
        return subprocess.run(["bash", "-c", command], cwd=self.root, capture_output=True, text=True, timeout=timeout, env=env)

    def stop(self):
        pass


def box_env(args, mount, board):
    """`podman run -e K=V` arguments as the box's environment, with the board mount's path on the host."""
    return dict(a.replace(mount, board).split("=", 1) for a in args[1::2])


@pytest.fixture
def cap(tmp_path):
    auto.install(auto.DEFAULT_LAYERS)
    log = SpanLog(str(tmp_path / "cap"), "rollout")
    tools._activate(log)
    yield log
    open(os.path.join(log.out, "stop"), "w").close()  # the teams sampler exits on it
    auto.restore()
    log.close()
    tools._activate(None)


def entries(path):
    with zipfile.ZipFile(path) as z:
        e = {n: json.loads(z.read(n)) for n in z.namelist() if n.endswith(".json")}
        e.update({f"extra/{k}.json": bundlefile.load_extra(z, ex) for k, ex in e["manifest.json"]["extras"].items()})  # whatever layout write_extra chose
        return e


def test_a_team_in_rounds_with_a_board(cap, tmp_path):
    board = str(tmp_path / "board")
    os.makedirs(board)
    mount = teams.BOARD_MOUNT

    def model_call(reqs, s):
        t0 = time.time()
        time.sleep(s)
        cap.rec("req", id=len(reqs), t0=t0, t1=time.time(), p=10, c=5, sub=tools.sub_index())
        reqs.append(len(reqs))

    async def main():
        tools.rollout_of.set(3)
        tools.subs.set({})
        tools.sub_names.set({})
        reqs = []
        tools.turn_reqs.set(reqs)
        loop = asyncio.get_running_loop()
        t0 = time.time()
        boxes = {}
        for name in ("agent-001", "agent-002"):
            env = box_env(teams.box_args(board, name), mount, board)
            box = track(LocalBox(str(tmp_path / name), board, env), backend="local", image="img", actor=name)
            await loop.run_in_executor(None, box.start)
            script = teams.board_tool(BOARD_CLI.replace("__AGENT__", repr(name))).replace(mount, board)
            with open(os.path.join(box.root, "legion-tool"), "w") as f:
                f.write(f"#!{sys.executable}\n" + script.split("\n", 1)[1])
            os.chmod(os.path.join(box.root, "legion-tool"), 0o755)
            boxes[name] = box

        async def agent(name, model_s, cmds):
            box = boxes[name]
            with actor(name), teams.round():
                for c in cmds:
                    model_call(reqs, model_s)
                    await loop.run_in_executor(None, box.exec, c)

        # round 0: agent-002 is slow (holds the barrier); round 1: agent-001 waits on the board for its teammate's post
        await asyncio.gather(agent("agent-001", 0.02, ["legion-tool message_board.post --json '{\"text\": \"plan\"}'"]),
                             agent("agent-002", 0.3, ["echo hi", "legion-tool message_board.post --json '{\"text\": \"other plan\"}'"]))
        await asyncio.gather(agent("agent-001", 0.02, ["legion-tool message_board.wait --json '{\"timeout\": 1}'"]),
                             agent("agent-002", 0.02, ["true"]))
        teams.collect(board, error=None, grades=[1.0, 0.0])
        cap.rec("rollout", id=3, g=0, t0=t0, t1=time.time(), reqs=reqs, ok=True)

    t0 = time.time()
    asyncio.run(main())
    cap.flush()
    recs = [json.loads(line) for line in open(os.path.join(cap.out, "rollout.jsonl"))]
    team = next(r for r in recs if r["k"] == "tteam")
    a1, a2 = team["names"]["agent-001"], team["names"]["agent-002"]  # the agents' indexes in the rollout
    rounds = sorted((r["sub"], r["r"]) for r in recs if r["k"] == "tround")
    assert rounds == sorted([(a1, 0), (a1, 1), (a2, 0), (a2, 1)])
    calls = [r for r in recs if r["k"] == "tboard"]
    assert sorted(c["cmd"] for c in calls) == ["post", "post", "wait"]
    post = next(c for c in calls if c["cmd"] == "post")
    assert post["ln"] == 1 and post["lwx"] == 1 and post["wb"] > 0 and post["rc"] == 0 and post["ps"] <= post["t0"] <= post["t1"]
    wait = next(c for c in calls if c["cmd"] == "wait")
    assert wait["args"] == {"timeout": 1} and wait["n"] == 2 and wait["ln"] >= 1 and wait["rb"] > 0
    # every bash of a box's exec stamped its start
    assert len([r for r in recs if r["k"] == "tsh"]) >= 5
    assert team["n_board"] == 3 and team["lost"] == 0

    trainer = SpanLog(cap.out, "trainer_r0")
    t1 = time.time()
    trainer.span("fetch", t0, t1, step=1)
    trainer.span("step", t0, t1 + 0.1, step=1)
    trainer.close()
    path, manifest, _ = bundle.build_bundle(cap.out, str(tmp_path / "cap.agprof"))
    assert "teams" not in manifest["capture"]["build_problems"]
    E = entries(path)
    T = E["extra/teams.json"]  # the index; the team's calls are in its detail chunk, with indexes local to it
    (t,) = T["teams"]
    (d,) = T["detail"]
    assert (d["t0"], d["t1"]) == (0, 1)
    C = E[d["entry"]]
    assert bundlefile.check_bundle(path)[0] == []
    rounds = E[d["rows"]]["rounds"][0]  # the team's rounds and agents: a member beside its detail chunk, read with it
    assert t["ro"] == 3 and t["n_rounds"] == 2 and [r["crit"] for r in rounds] == [a2, a1]  # agent-002 held round 1's barrier, agent-001 round 2's
    kinds = T["kinds"]
    seg = C["seg"]
    by = {}
    for i, k in enumerate(seg["kind"]):
        by.setdefault((seg["sub"][i], kinds[k]), 0.0)
        by[(seg["sub"][i], kinds[k])] += seg["t1"][i] - seg["t0"][i]
    assert by[(a1, "team_wait")] > 0.3  # agent-001 waited for agent-002 in round 1
    assert by.get((a1, "board_poll"), 0) > 0.1  # and polled the board in round 2
    assert by[(a1, "model")] > 0 and by[(a2, "bash")] > 0 and by[(a2, "exec_start")] > 0
    # each agent's states add up to the team's wall
    for s in (a1, a2):
        assert abs(sum(v for (sub, _), v in by.items() if sub == s) - t["wall"]) < 0.01
    B, X = C["board"], C["execs"]
    assert sorted(B["cmd"]) == ["post", "post", "wait"] and all(X["board"][x] == j for j, x in enumerate(B["x"]))
    S = T["summary"]
    assert S["board"]["post"]["wall"]["n"] == 2 and S["exec_start"]["board"]["n"] == 3 and S["findings"]
    # every model call, render and exec is joined to its agent; what is left is the stand-in agent loop's own time
    assert S["unattributed"] < 0.2, S["unattributed"]


def test_teams_does_nothing_without_a_capture(tmp_path):
    assert teams.box_args(str(tmp_path), "agent-001") == []
    assert teams.board_tool(BOARD_CLI) == BOARD_CLI
    with actor("agent-001"), teams.round():
        pass
    teams.collect(str(tmp_path))
    assert os.listdir(tmp_path) == []
