"""
The builder for the inside of sandboxes (build/sandbox.py part 2) on capture directories written record by record
(tests/sbx_fixture.py): clock bounds, commands under the right command and rollout, processes, the time join, levels,
caps only when real, and a capture cut while sandboxes were still running. Needs numpy (the bundle writer).

    sbatch -p <cpu partition> tests/sandbox.sbatch
"""

import asyncio
import collections
import json
import os
import threading
import time
import zipfile

import pytest

from trl_asyncgrpo_profile import bundlefile
from trl_asyncgrpo_profile.build import bundle
from trl_asyncgrpo_profile.build.sandbox import IDLE_FRAME, clock_bounds, clock_of, loop_flame, pair_by_time, timeline_text
from trl_asyncgrpo_profile.bundlefile import check_bundle
from trl_asyncgrpo_profile.capture import auto, sandbox_stacks, tools
from trl_asyncgrpo_profile.capture.spanlog import SpanLog

import sbx_fixture


def entries(path):
    with zipfile.ZipFile(path) as z:
        e = {n: json.loads(z.read(n)) for n in z.namelist() if n.endswith(".json")}
        e.update({f"extra/{k}.json": bundlefile.load_extra(z, ex) for k, ex in e["manifest.json"]["extras"].items()})  # whatever layout write_extra chose
        return e


def built(tmp_path, ext_only=False, edit=None):
    raw = str(tmp_path / "cap")
    sbx_fixture.write(raw, ext_only=ext_only)
    if edit:
        edit(os.path.join(raw, "ext", "envsrv-100.jsonl"))
    path, manifest, _ = bundle.build_bundle(raw, str(tmp_path / "cap.agprof"))
    assert manifest["capture"]["build_problems"] == {}
    assert check_bundle(path)[0] == []
    return entries(path), manifest


def test_clock_bounds_from_brackets():
    # the box clock is 2.5 s ahead; each pull reads it somewhere inside the host's send/receive window
    br = [(100.0, 100.010, 102.504, 1e-6), (130.0, 130.004, 132.501, 1e-6), (160.0, 160.020, 162.515, 1e-6)]
    lo, hi, n = clock_bounds(br)
    assert n == 3 and lo == pytest.approx(2.497) and hi == pytest.approx(2.501, abs=1e-5)
    clk, off, unc, *_ = clock_of("hf-sandbox", br, True)
    assert clk == "sb" and off == pytest.approx(2.499, abs=1e-5) and unc == pytest.approx(0.002, abs=1e-5)
    # a clock that jumped between pulls (a VM restored from a snapshot): the brackets do not meet
    jumped = br[:2] + [(190.0, 190.01, 1090.0, 1e-6)]
    assert clock_bounds(jumped)[:2] == (None, None)
    assert clock_of("hf-sandbox", jumped, True)[0] == "dur"
    # no bracket at all: a local box shares the host clock, a remote one gives durations only
    assert clock_of("singularity", [], True)[:3] == ("host", 0.0, 0.0)
    assert clock_of("hf-sandbox", [], True)[0] == "dur"
    # a local box whose brackets contain 0 is on the host clock; one whose brackets do not is aligned like a remote one
    same = [(10.0, 10.003, 10.001, 1e-6), (40.0, 40.002, 40.002, 1e-6)]
    assert clock_of("podman", same, True)[0] == "host"
    assert clock_of("podman", [(10.0, 10.003, 15.001, 1e-6)], True)[0] == "sb"
    # busybox `date` has whole seconds: a same clock read at 10.7 prints 10, and the bracket must still hold 0
    whole = [(10.7, 10.71, 10.0, 1.0), (40.2, 40.21, 40.0, 1.0)]
    lo, hi, n = clock_bounds(whole)
    assert lo <= 0 <= hi and hi - lo < 1.0
    assert clock_of("podman", whole, True)[0] == "host"


def test_pair_by_time_takes_only_unambiguous_pairs():
    lost = [(7, 100.0, 140.0), (8, 150.0, 300.0)]
    assert pair_by_time(lost, [("t1", 110.0, 130.0), ("t2", 250.0, 290.0)]) == {"t1": 7, "t2": 8}
    # t1 overlaps both rollouts, so rollout 8 has two candidates: neither pair is certain, nothing is joined
    assert pair_by_time(lost, [("t1", 110.0, 190.0), ("t2", 250.0, 290.0)]) == {}
    assert pair_by_time([(7, 100.0, 200.0), (8, 100.0, 200.0)], [("t1", 110.0, 190.0)]) == {}


def test_commands_land_under_their_command_exec_and_rollout(tmp_path):
    e, manifest = built(tmp_path)
    C, P, S, Ro, Tl = (e[f"extra/{k}.json"] for k in ("sbcmds", "sbprocs", "sandboxes", "rollouts", "tools"))
    rows = [{k: C[k][i] for k in C} for i in range(len(C["sb"]))]
    sb0 = [r for r in rows if r["sb"] == 0]
    # the agent-run bash is the root, named after its longest child (the agent); the tool calls sit under it
    root = sb0[0]
    assert root["depth"] == 0 and root["name"] == "python3" and root["parent"] is None
    names = [r["name"] for r in sb0 if r["depth"] == 1]
    assert names == ["ls", "bash", "python3", "bash", "grep"]
    failed = [r for r in sb0 if r["rc"] not in (0, None)]
    assert [(r["name"], r["rc"], r["depth"]) for r in failed] == [("bash", 3, 1)]
    nested = [r for r in sb0 if r["name"] == "exit"]  # the bash it ran logs itself: no exit code, its end from the poller
    assert [(r["rc"], r["depth"], C["name"][r["parent"]]) for r in nested] == [(None, 2, "bash")] and nested[0]["t1_hi"] > nested[0]["t1"]
    assert all(r["ro"] == 0 for r in sb0)
    # each command points at the host exec it ran under: the agent-run exec of its sandbox
    for r in sb0:
        i = next(i for i, j in enumerate(Tl["attr"]) if j and Tl["attrs"][j - 1].get("sb") == 0 and Tl["attrs"][j - 1].get("x") == r["x"])
        assert Tl["names"][Tl["name"][i]] == "exec mini-swe-agent" and Tl["t0"][i] <= r["t0"] and r["t1"] <= Tl["t1"][i]
    # `cd /app && pytest` is named after pytest
    assert "pytest" in [r["name"] for r in rows if r["sb"] == 1 and r["depth"] == 1]
    # processes under their command; the busy python3 child under the python3 tool call
    procs = [{k: P[k][i] for k in P if k != "folded"} for i in range(len(P["sb"]))]
    busy = [p for p in procs if p["sb"] == 0 and p["comm"] == "python3" and not p["agent"]]
    assert len(busy) == 1 and C["name"][busy[0]["cmd"]] == "python3" and C["depth"][busy[0]["cmd"]] == 1
    assert busy[0]["u"] + busy[0]["s"] > 1.8
    agent = [p for p in procs if p["sb"] == 0 and p["agent"]]
    assert len(agent) == 1 and C["depth"][agent[0]["cmd"]] == 0
    assert root["src"] == "sh" and root["u"] + root["s"] >= agent[0]["u"] + agent[0]["s"] > 0
    # a bash command's CPU is everything under it, counted once: its own process, the processes it ran, the commands it
    # started (a `py` row already holds its children), as RUSAGE_CHILDREN gives a `py` row
    cpu = lambda r: (r["u"] or 0) + (r["s"] or 0)  # noqa: E731
    ri = C["sb"].index(0)
    under = [p for p in procs if p["sb"] == 0 and p["cmd"] == ri] + [r for r in rows if r["parent"] == ri]
    own = cpu(root) - sum(map(cpu, under))  # the agent-run bash's own few ms (the poller's row for its pid)
    assert 0 <= own < 0.05 and cpu(root) > cpu(busy[0]) + cpu(agent[0])
    # the grader's pytest ran with no hook: a process with no command
    assert any(p["comm"] == "pytest" and p["cmd"] is None for p in procs if p["sb"] == 0)
    # the HF box is 37.25 s ahead: its commands are back on the host clock, inside their exec, with the bound
    i3 = S["sb"].index(3)
    assert S["clk"][i3] == "sb" and S["clk_n"][i3] >= 2 and S["clk_lo"][i3] < 37.25 < S["clk_hi"][i3]
    sb3 = [r for r in rows if r["sb"] == 3]
    assert sb3 and all(0 < r["unc"] <= 0.006 for r in sb3)
    ex = next(i for i, j in enumerate(Tl["attr"]) if j and Tl["attrs"][j - 1].get("sb") == 3 and Tl["attrs"][j - 1].get("phase") == "agent")
    assert all(Tl["t0"][ex] <= r["t0"] and r["t1"] <= Tl["t1"][ex] for r in sb3)
    # local boxes are on the host clock
    assert [S["clk"][S["sb"].index(g)] for g in (0, 1, 2)] == ["host"] * 3


def test_levels_join_by_time_and_open_sandboxes(tmp_path):
    e, manifest = built(tmp_path)
    S, Ro, C = e["extra/sandboxes.json"], e["extra/rollouts.json"], e["extra/sbcmds.json"]
    lvl = dict(zip(S["sb"], zip(S["level"], S["why"])))
    assert lvl[0] == ("no-cgroup", "the sandbox has no cgroup of its own") and lvl[3] == ("full", None)
    assert lvl[5][0] == "durations" and "jumped" in lvl[5][1]
    # the box the server never stopped: open, alive at the end, its inside records up to its last pull
    assert lvl[4][0] == "open" and "last pull" in lvl[4][1] and S["alive_at_end"] == [False, False, False, False, True, False]
    assert 4 in C["sb"]
    # rollout 4 lost its result: joined to trial 4 by time; trial 5 has no TRL rollout and gets a row of its own
    k4 = Ro["id"].index(4)
    assert Ro["join"][k4] == "time" and Ro["sb"][k4] == [4]
    assert Ro["join"][Ro["id"].index(0)] == "trial"
    summ = manifest["meta"]["summary"]["sandbox"]
    assert summ["rollouts_joined_by_time"] == 1 and summ["trials_without_rollout"] == 1
    assert summ["commands_failed"] == 1 and summ["alive_at_end"] == 1  # the agent's `bash -c "exit 3"`; its bash row has no code
    # ready split: the four parts add up to asked -> agent start
    i = S["sb"].index(0)
    parts = S["ask_box"][i] + S["box_healthy"][i] + S["up_setup"][i] + S["setup_agent"][i]
    assert S["ready_at"][i] == "agent" and parts == pytest.approx(S["ready_s"][i], abs=0.01)
    assert S["start_wait"][S["sb"].index(2)] == pytest.approx(3.0)
    assert S["cold"][:2] == [True, False]  # same image: the second start is warm


def test_agent_time_between_model_calls(tmp_path):
    e, _ = built(tmp_path)
    Ro = e["extra/rollouts.json"]
    a = Ro["agent_split"][Ro["id"].index(0)]
    assert a["calls"] == 6 and a["n_tools"] == 5
    assert a["tools"] == pytest.approx(0.02 + 0.03 + 2.1 + 3.05 + 0.05, abs=0.01)
    assert a["agent_cpu"] == pytest.approx(1.25, abs=0.01)
    assert a["tools"] + a["agent_cpu"] + a["other"] == pytest.approx(a["between"], abs=0.001)
    # the box with no clock bound: lengths only, marked approximate
    assert Ro["agent_split"][Ro["id"].index(next(r for r, sb in zip(Ro["id"], Ro["sb"]) if sb == [5]))]["approx"] is True


def test_caps_only_when_real(tmp_path):
    e, manifest = built(tmp_path)
    series = manifest["sections"]["series"] if "series" in manifest["sections"] else None
    assert manifest["meta"]["summary"]["sandbox"]["caps"] == {"MAX_CONCURRENT_ENVS": 4}

    def no_cap(path):
        text = open(path).read().replace('"caps": {"MAX_CONCURRENT_ENVS": 4}', '"caps": {}')
        open(path, "w").write(text)

    _, manifest = built(tmp_path / "nocap", edit=no_cap)
    assert manifest["meta"]["summary"]["sandbox"]["caps"] is None
    assert series is None or not any(c["name"] == "sandbox/cap" for c in series["cols"])


def test_processes_beyond_64_are_folded(tmp_path):
    def many(path):
        recs = [json.loads(line) for line in open(path)]
        t = next(r["t"] for r in recs if r["k"] == "sbx0" and r["sb"] == 2)
        recs += [{"k": "iproc", "sb": 2, "pid": 9000 + i, "ppid": 1, "comm": "git", "t0": t + 10 + i * 0.01, "t1": t + 10.6 + i * 0.01,
                  "t1_hi": t + 11 + i * 0.01, "u": 0.01, "s": 0.0, "rss": 1 << 20} for i in range(80)]  # fmt: skip
        open(path, "w").write("\n".join(json.dumps(r) for r in recs) + "\n")

    e, _ = built(tmp_path, edit=many)
    P = e["extra/sbprocs.json"]
    assert sum(1 for g in P["sb"] if g == 2) == 64
    f = P["folded"]
    folded = sum(n for g, n in zip(f["sb"], f["count"]) if g == 2)
    assert folded > 0 and "git" in [c for g, c in zip(f["sb"], f["comm"]) if g == 2]


def test_inside_stacks_sampler_processes_go_into_its_own_row(tmp_path):
    """On an HF sandbox py-spy runs in the box, so the poller sees the sampler, its per-process subshells, py-spy and a
    `sleep 1` a second: they are the profiler's, not the agent's, and fold into the sampler's row like the poller's."""
    def sampler(path):
        recs = [json.loads(line) for line in open(path)]
        on = next(r for r in recs if r["k"] == "sbstk" and r["sb"] == 3 and r.get("on"))
        on["pid"] = 70
        box = [r for r in recs if r["k"] == "iproc" and r["sb"] == 3]
        t0, t1 = min(r["t0"] for r in box), max(r["t1"] for r in box)  # the box's own clock
        row = lambda pid, ppid, comm, a, b, u: {"k": "iproc", "sb": 3, "pid": pid, "ppid": ppid, "comm": comm, "t0": a, "t1": b,  # noqa: E731
                                                "t1_hi": b + 0.5, "u": u, "s": 0.0, "rss": 1 << 20}
        recs += [row(70, 1, "sh", t0, t1, 0.1), row(71, 70, "sh", t0 + 1, t1 - 1, 0.0), row(72, 71, "py-spy", t0 + 1, t0 + 6, 0.2)]
        recs += [row(80 + i, 70, "sleep", t0 + i, t0 + i + 1, 0.0) for i in range(5)]
        open(path, "w").write("\n".join(json.dumps(r) for r in recs) + "\n")

    base, _ = built(tmp_path / "base")
    e, _ = built(tmp_path / "sampler", edit=sampler)
    P = e["extra/sbprocs.json"]
    mine = {pid: (comm, u) for g, pid, comm, u in zip(P["sb"], P["pid"], P["comm"], P["u"]) if g == 3}
    assert mine[70] == ("sh", 0.3)  # its own row, with the CPU of what it ran
    assert not {71, 72, 80, 81, 82, 83, 84} & set(mine) and "py-spy" not in P["folded"]["comm"]
    assert len(P["sb"]) == len(base["extra/sbprocs.json"]["sb"]) + 1  # nothing else dropped


def test_ext_only_capture_builds_with_the_inside(tmp_path):
    """An OpenEnv server profiled on its own (no trainer, no TRL): every trial gets a rollout row, the inside views build."""
    e, manifest = built(tmp_path, ext_only=True)
    Ro = e["extra/rollouts.json"]
    assert len(Ro["id"]) == 6 and all(j is None for j in Ro["join"])
    assert set(e["extra/sbcmds.json"]["sb"]) == {0, 1, 2, 3, 4, 5}
    assert manifest["meta"]["duration_s"] < 120  # the boxes' own clocks (one 15 min ahead) do not stretch the run
    out, ok = timeline_text(str(tmp_path / "cap"))
    assert ok and "commands inside" in out and "exit" in out and "rc=3" in out


def test_stacks_interned_and_tied_to_their_commands(tmp_path):
    e, manifest = built(tmp_path)
    K, C, S, Ro = (e[f"extra/{k}.json"] for k in ("sbstacks", "sbcmds", "sandboxes", "rollouts"))
    assert len(K["frames"]) == len(set(K["frames"])) and all(0 <= f < len(K["frames"]) for st in K["stacks"] for f in st)
    assert set(K["sb"]) == {0, 3}
    # status per sandbox: sampled from the host, inside, asked for but off, or not asked for (null)
    i = {g: S["sb"].index(g) for g in range(6)}
    assert [S["stk"][i[g]] for g in range(6)] == [True, False, None, True, None, None]
    assert S["stk_why"][i[1]] == "ptrace denied" and S["stk_how"][i[3]] == "inside" and S["stk_how"][i[0]] == "host-nsenter"
    assert S["stk_n"][i[0]] == sum(n for g, n in zip(K["sb"], K["n"]) if g == 0) > 0
    assert manifest["meta"]["summary"]["sandbox"]["stacks"] == {"sandboxes": 2, "samples": sum(K["n"])}
    frames = lambda j: [K["frames"][f] for f in K["stacks"][K["stack"][j]]]  # noqa: E731
    for g in (0, 3):
        rows = [j for j in range(len(K["sb"])) if K["sb"][j] == g]
        ro = Ro["id"][Ro["sb"].index([g])] if [g] in Ro["sb"] else None
        k = Ro["id"].index(ro)
        assert all(K["ro"][j] == ro and Ro["t0"][k] <= K["t0"][j] <= K["t1"][j] <= Ro["t1"][k] for j in rows)  # host clock
        agent = [j for j in rows if any("minisweagent" in f for f in frames(j))]
        tool = [j for j in rows if any(f.startswith("fib (solve.py") for f in frames(j))]
        assert agent and tool
        # the agent's samples sit under the agent run, a tool's under its own tool call
        assert {K["cmd"][j] for j in agent} == {next(c for c in range(len(C["sb"])) if C["sb"][c] == g and C["run"][c])}
        assert all(C["name"][K["cmd"][j]] == "python3" and C["sb"][K["cmd"][j]] == g and not C["run"][K["cmd"][j]] for j in tool)
    assert not any("/" in f.split(" (")[0] or f.startswith("/") for f in K["frames"])


def test_a_sandbox_left_out_of_one_in_n_says_so(tmp_path):
    """The OpenEnv server ran with AGPROF_SANDBOX_STACKS=3 (the fixture's `sbsrv`): the bundle carries N, and the text view
    says why a sandbox that was not sampled has no stacks."""
    e, manifest = built(tmp_path)
    assert manifest["meta"]["summary"]["sandbox"]["stacks_every"] == 3
    S = e["extra/sandboxes.json"]
    assert [S["stk"][S["sb"].index(g)] for g in (0, 1, 2)] == [True, False, None]
    for g, why in ((2, True), (0, False), (1, False)):  # 2 was not sampled; 0 was; 1 was asked for and went off
        out, ok = timeline_text(str(tmp_path / "cap"), sbx_fixture._h(g, "a"))
        assert ok and ("no stacks: this run sampled 1 sandbox in 3 (AGPROF_SANDBOX_STACKS=3)" in out) == why, out

    def unset(path):
        text = open(path).read().replace(', "stacks_every": 3', "")
        open(path, "w").write(text)

    _, manifest = built(tmp_path / "old", edit=unset)  # a capture from before the server recorded N
    assert manifest["meta"]["summary"]["sandbox"]["stacks_every"] is None


def test_an_agent_with_no_stacks_is_named_in_the_note(tmp_path):
    """A Node agent (pi): py-spy samples its Python tools but never the agent itself. The sandbox says so; a Python
    agent with no sample is said to be not sampled, not to be other than Python."""

    def edit(node):
        def go(path):  # sandbox 0's agent leaves no chunk, as a non-Python agent does
            recs = [json.loads(line) for line in open(path) if line.strip()]
            agent = collections.Counter(r["ppid"] for r in recs if r["k"] == "icmd" and r["sb"] == 0).most_common(1)[0][0]
            for r in recs:
                if node and r["k"] == "iproc" and r["sb"] == 0 and r["pid"] == agent:
                    r["comm"] = "node"
            with open(path, "w") as f:
                f.writelines(json.dumps(r) + "\n" for r in recs if not (r["k"] == "istk" and r["sb"] == 0 and r["pid"] == agent))

        return go

    e, _ = built(tmp_path / "node", edit=edit(True))
    S = e["extra/sandboxes.json"]
    i0, i3 = S["sb"].index(0), S["sb"].index(3)
    assert S["stk_skip"][i0] == "node" and not S["stk_miss"][i0] and S["stk_skip"][i3] is None and not S["stk_miss"][i3]
    assert S["stk_n"][i0] > 0  # its tools still were
    out, ok = timeline_text(str(tmp_path / "node" / "cap"))
    assert ok and "(the agent, node, is not a Python process: no stacks of it)" in out
    e, _ = built(tmp_path / "py", edit=edit(False))
    S, P = e["extra/sandboxes.json"], e["extra/sbprocs.json"]
    assert next(P["comm"][p] for p in range(len(P["sb"])) if P["sb"][p] == 0 and P["agent"][p]).startswith("python")
    assert S["stk_skip"][i0] is None and S["stk_miss"][i0] is True
    out, ok = timeline_text(str(tmp_path / "py" / "cap"))
    assert ok and "(the agent process was not sampled)" in out and "is not a Python process" not in out


def test_stack_files_out_of_place_or_garbled_are_skipped(tmp_path):
    def edit(path):
        with open(path, "a") as f:
            f.write(json.dumps({"k": "istk", "sb": 0, "pid": 5, "anc": [], "t0": 1.8e9 + 5, "t1": 1.8e9 + 6, "clk": "host", "n": 3, "file": "../../../etc/passwd"}) + "\n")
        stk = os.path.join(os.path.dirname(path), "stacks")
        name = sorted(os.listdir(stk))[0]
        with open(os.path.join(stk, name), "a") as f:
            f.write("no count here\n\x00\x01 7\n" + "a;b 99999999999\n")

    e, _ = built(tmp_path, edit=edit)
    K = e["extra/sbstacks.json"]
    assert 5 not in K["pid"] and all("passwd" not in f and "no count" not in f for f in K["frames"])


def test_agent_process_without_a_last_sighting_still_holds_its_tool_calls():
    """Sandbox 52 of a real run (demo/runs/gpu-prof1, reduced to its own records): the final pull read the logs one
    tick before the agent's process was seen gone, so it comes out `open` with its first sighting as `t1`. An open
    process's end is unknown, not its first sighting: the tool calls it started later still sit under the agent run."""
    from trl_asyncgrpo_profile.build.sandbox import Inside, Model

    with open(os.path.join(os.path.dirname(__file__), "sbx_lost_final_x.jsonl")) as f:
        recs = [json.loads(line) for line in f]
    I = Inside(Model([("rollout", []), ("ext", recs)]), 0)
    run = next(i for i, c in enumerate(I.cmds) if c["name"] == "mini-swe-agent")
    tools = [c for c in I.cmds if c["src"] == "py"]
    assert [c["name"] for c in tools] == ["uname", "ls", "wc", "cat"]
    assert all(c["parent"] == run and c["depth"] == 1 for c in tools) and I.cmds[run]["run"]


def test_sandbox_calls_past_the_trainers_end_are_kept(tmp_path):
    """The trainer stops after three steps (the run's end at 31.9 s) while trial 3's sandbox still runs: its rollout,
    phases and inside records reach past that end, and so do its host calls, the agent run, verifier and stop included."""
    raw = str(tmp_path / "cap")
    sbx_fixture.write(raw)
    tr = os.path.join(raw, "trainer_r0.jsonl")
    with open(tr) as f:
        lines = [line for line in f if json.loads(line).get("step", 0) < 3]
    with open(tr, "w") as f:
        f.writelines(lines)
    path, manifest, _ = bundle.build_bundle(raw, str(tmp_path / "cap.agprof"))
    e = entries(path)
    S, Tl = e["extra/sandboxes.json"], e["extra/tools.json"]
    attr = lambda j: Tl["attrs"][Tl["attr"][j] - 1] if Tl["attr"][j] else {}  # noqa: E731
    calls = [(Tl["names"][Tl["name"][j]], Tl["t0"][j]) for j in range(len(Tl["tq"])) if attr(j).get("sb") == 3]
    names = [n for n, _ in calls]
    assert "exec mini-swe-agent" in names and "exec bash" in names and names[-1] == "stop"
    assert max(t for _, t in calls) > 31.9 and calls[-1][1] < S["t_down1"][S["sb"].index(3)]


def test_no_agent_without_an_agent_run(tmp_path):
    """A box whose agent run was never recorded (no command holds the agent): the host's execs are its only commands, all
    started by the box's exec server. That server is not the agent, and no command is the agent run."""
    def no_run(path):
        recs = [json.loads(line) for line in open(path)]
        t0 = min(r["t0"] for r in recs if r["k"] == "icmd" and r["sb"] == 2)
        recs = [r for r in recs if not (r["k"] == "icmd" and r["sb"] == 2)]
        recs.append({"k": "iproc", "sb": 2, "pid": 15, "ppid": 1, "comm": "python3", "t0": t0 - 3, "t1": t0 + 9, "t1_hi": t0 + 9.5, "u": 0.5, "s": 0.1, "rss": 1 << 25})
        recs += [{"k": "icmd", "sb": 2, "src": "sh", "pid": 900, "ppid": 15, "t0": t0 - 0.5, "t1": t0 - 0.49, "t1_hi": t0 - 0.1, "rc": None, "u": 0.0, "s": 0.0, "name": "mkdir"},
                 {"k": "icmd", "sb": 2, "src": "sh", "pid": 901, "ppid": 15, "t0": t0, "t1": None, "noend": True, "rc": None, "u": None, "s": None, "name": "mini-swe-agent"}]  # fmt: skip
        open(path, "w").write("\n".join(json.dumps(r) for r in recs) + "\n")

    e, _ = built(tmp_path, edit=no_run)
    C, P = e["extra/sbcmds.json"], e["extra/sbprocs.json"]
    assert sorted(n for g, n in zip(C["sb"], C["name"]) if g == 2) == ["mini-swe-agent", "mkdir"]
    assert not any(r for g, r in zip(C["sb"], C["run"]) if g == 2)
    assert not any(a for g, a in zip(P["sb"], P["agent"]) if g == 2)
    # the other boxes still find their agent: the process that started the tool calls under the agent run
    assert [c for g, c, a in zip(P["sb"], P["comm"], P["agent"]) if g == 0 and a] == ["python3"]


def test_slow_start_and_install_get_a_finding(tmp_path):
    """The fixture's boxes start in 1.1 to 8 s (median 4 s, Apptainer) and install the agent in 2.5 s: one finding, for
    the start, with the OpenEnv server's loop lag (blocked 4.4 s of its 60 s, max 1.2 s), measured facts only. Without the
    lag records the finding is the median alone; with every start call cut to 1 s, none."""
    _, manifest = built(tmp_path)
    slow = manifest["meta"]["summary"]["sandbox"]["slow"]
    assert slow == ["Sandbox start takes 4.00 s (median); the OpenEnv server event loop was blocked 4.4 s in total over 41 stalls (7% of its 60 s), "
                    "max 1.20 s (OpenEnv server lane) (docs/SANDBOX.md, Making sandboxes start fast)"]  # fmt: skip
    path = str(tmp_path / "cap.agprof")
    assert f"SLOW {slow[0]}" in check_bundle(path)[1]

    def no_lag(path):
        recs = [json.loads(line) for line in open(path)]
        open(path, "w").write("\n".join(json.dumps(r) for r in recs if r["k"] != "lag") + "\n")

    _, manifest = built(tmp_path / "nolag", edit=no_lag)
    assert manifest["meta"]["summary"]["sandbox"]["slow"] == ["Sandbox start takes 4.00 s (median) (docs/SANDBOX.md, Making sandboxes start fast)"]

    def fast(path):
        recs = [json.loads(line) for line in open(path)]
        for r in recs:
            if r["k"] == "tool" and r["name"] == "start":
                r["t1"] = r["t0"] + 1.0
        open(path, "w").write("\n".join(json.dumps(r) for r in recs) + "\n")

    _, manifest = built(tmp_path / "fast", edit=fast)
    assert manifest["meta"]["summary"]["sandbox"]["slow"] is None


@pytest.mark.parametrize("ext_only", [False, True], ids=["with-trainer", "ext-only"])
def test_env_server_loop_and_stacks(tmp_path, ext_only):
    """The OpenEnv server's own records: its loop stalls and loop-thread CPU in `extra/envsrv.json` (times from the run's
    start), its py-spy run as the flame `envsrv_0` of the loop's thread only (the pool thread dropped, the selector wait
    as one idle block, the select under subprocess.run kept as work), and the numbers in the summary and `agprof check`."""
    e, manifest = built(tmp_path, ext_only=ext_only)
    T0 = manifest["meta"]["t0_unix"]
    (srv,) = e["extra/envsrv.json"]["servers"]
    assert (srv["i"], srv["key"], srv["name"]) == (0, "envsrv_0", "envsrv-100")
    assert srv["lag_n"] == 41 and srv["lag_s"] == pytest.approx(4.4, abs=0.01) and srv["lag_max_s"] == pytest.approx(1.2)
    assert srv["lag"][0] == [pytest.approx(sbx_fixture.T + 0.5 - T0, abs=1e-3), pytest.approx(0.08, abs=1e-4)]
    assert len(srv["cpu"]) == 60 and srv["cpu_share"] == pytest.approx((57 * 0.4 + 3 * 0.9) / 60, abs=1e-3)
    assert srv["cpu"][12] == [pytest.approx(sbx_fixture.T + 12 - T0, abs=1e-3), pytest.approx(sbx_fixture.T + 13 - T0, abs=1e-3), 0.9]
    assert srv["stacks"] == {"how": "fixed", "window": [pytest.approx(sbx_fixture.T + 20 - T0, abs=1e-3), pytest.approx(sbx_fixture.T + 50 - T0, abs=1e-3)],
                             "samples": 1000, "busy": 0.7}  # fmt: skip
    F = e["flames/envsrv_0.json"]
    assert (F["total_samples"], F["idle_samples"], F["rate_hz"], F["thread"]) == (1000, 300, 100, "event loop")
    assert F["stacks"]["event loop idle (waiting for I/O)"] == 300
    assert not any("ThreadPoolExecutor" in st or "queue.py" in st or st.startswith("thread") for st in F["stacks"])
    stop = [n for st, n in F["stacks"].items() if "SingularityEnvironment.stop" in st]
    assert stop == [500] and next(st for st in F["stacks"] if "SingularityEnvironment.stop" in st).endswith("select (selectors.py:415)")
    assert manifest["sections"]["flames"]["envsrv_0"]["rate_hz"] == 100
    assert manifest["capture"]["collectors"]["flames"]["envsrv_0"] == {"ok": True, "samples": 1000}
    assert (srv["trials"], srv["sandboxes"], srv["model_calls"]) == (6, 6, manifest["meta"]["summary"]["sandbox"]["model_calls"])
    assert manifest["meta"]["summary"]["sandbox"]["envsrv"] == [{k: srv[k] for k in ("i", "host", "caps", "span_s", "lag_n", "lag_s", "lag_max_s", "cpu_share", "trials", "sandboxes", "model_calls", "stacks")}]
    notes = check_bundle(str(tmp_path / "cap.agprof"))[1]
    assert "OpenEnv server 0: event loop blocked 4.4 s over 41 stalls, max 1.20 s; loop thread on CPU 42%; stacks: 1000 samples, loop busy 70%" in notes


def test_several_env_servers_are_numbered_in_file_order(tmp_path):
    """A second server (sbx_fixture --servers 2: its loop records only) is envsrv_1, with no sessions of its own."""
    raw = str(tmp_path / "cap")
    sbx_fixture.write(raw, servers=2)
    path, manifest, _ = bundle.build_bundle(raw, str(tmp_path / "cap.agprof"))
    S = entries(path)["extra/envsrv.json"]["servers"]
    assert [(s["key"], s["name"], s["trials"], s["sandboxes"]) for s in S] == [("envsrv_0", "envsrv-100", 6, 6), ("envsrv_1", "envsrv-101", 0, 0)]
    assert S[1]["lag_n"] == 20 and S[1]["stacks"] is None
    assert len(manifest["meta"]["summary"]["sandbox"]["envsrv"]) == 2


def test_env_server_without_stacks_says_why(tmp_path):
    """A server whose py-spy did not run: no flame, the reason in the summary, the collectors and `agprof check`."""

    def off(path):
        recs = [json.loads(line) for line in open(path)]
        recs = [r for r in recs if r["k"] != "srvstk"] + [{"k": "srvstk", "t": sbx_fixture.T, "on": False, "why": "no py-spy binary (set AGPROF_PYSPY)"}]
        open(path, "w").write("\n".join(json.dumps(r) for r in recs) + "\n")

    e, manifest = built(tmp_path, edit=off)
    assert "flames/envsrv_0.json" not in e
    assert e["extra/envsrv.json"]["servers"][0]["stacks"] == {"how": None, "why": "no py-spy binary (set AGPROF_PYSPY)"}
    assert manifest["capture"]["collectors"]["flames"]["envsrv_0"]["ok"] is False
    assert any(n.endswith("; no stacks: no py-spy binary (set AGPROF_PYSPY)") for n in check_bundle(str(tmp_path / "cap.agprof"))[1])


def test_env_servers_on_two_hosts_with_the_same_pid(tmp_path):
    """Two OpenEnv servers with pid 100 on hosts node-a and node-b (`envsrv-<host>-<pid>` logs in one OUT), server 1
    running trials 3-5: each gets its own sessions, sandboxes and model calls, its own cap; the hosts are indices, and
    no host name reaches the bundle. The sandboxes lane's cap is the sum of the two."""
    raw = str(tmp_path / "cap")
    sbx_fixture.write(raw, servers=2, hosts=True)
    path, manifest, _ = bundle.build_bundle(raw, str(tmp_path / "cap.agprof"))
    assert manifest["capture"]["build_problems"] == {} and check_bundle(path)[0] == []
    S = entries(path)["extra/envsrv.json"]["servers"]
    summ = manifest["meta"]["summary"]["sandbox"]
    assert [(s["name"], s["host"], s["pid"], s["trials"], s["sandboxes"]) for s in S] == [("envsrv-h0-100", 0, 100, 3, 3), ("envsrv-h1-100", 1, 100, 3, 3)]
    assert all(s["model_calls"] > 0 for s in S) and sum(s["model_calls"] for s in S) == summ["model_calls"]
    assert [s["caps"] for s in S] == [{"MAX_CONCURRENT_ENVS": 4}] * 2
    assert summ["caps"] == {"MAX_CONCURRENT_ENVS": 8} and summ["caps_by"] == {"MAX_CONCURRENT_ENVS": [4, 4]}
    assert summ["sandboxes"] == 6 and S[0]["stacks"]["samples"] == 1000
    with zipfile.ZipFile(path) as z:
        assert not any(b"node-a" in z.read(n) or b"node-b" in z.read(n) for n in z.namelist())


# py-spy's raw lines of an idle uvicorn server (tests: review probes on hopper-cpu): with uvloop the wait is native, so
# the innermost Python frame is the loop runner, which differs by Python version
UVLOOP_310 = "thread (0x7861C96FC740): MainThread;<module> (<string>:1);run (uvicorn/main.py:632);run (uvicorn/server.py:86);asyncio_run (uvicorn/_compat.py:60) 299"
UVLOOP_311 = ("thread (3674898): MainThread;<module> (<string>:1);run (uvicorn/main.py:643);Server.run (uvicorn/server.py:86);asyncio_run (uvicorn/_compat.py:30)"
              ";Runner.run (asyncio/runners.py:118) 299")  # fmt: skip
UVLOOP_PLAIN = "thread (0x1): MainThread;<module> (srv.py:9);run (asyncio/runners.py:44) 50"  # asyncio.run(...) under uvloop's policy, 3.10
ASYNCIO_312 = ("thread (3676471): MainThread;<module> (<string>:1);run (uvicorn/main.py:643);Server.run (uvicorn/server.py:86);run (asyncio/runners.py:195)"
               ";Runner.run (asyncio/runners.py:118);BaseEventLoop.run_until_complete (asyncio/base_events.py:678);BaseEventLoop.run_forever (asyncio/base_events.py:645)"
               ";BaseEventLoop._run_once (asyncio/base_events.py:1961);EpollSelector.select (selectors.py:468) 298")  # fmt: skip
BUSY_310 = "thread (0x7861C96FC740): MainThread;<module> (<string>:1);run (uvicorn/main.py:632);run (uvicorn/server.py:86);asyncio_run (uvicorn/_compat.py:60);handle (app.py:7) 1"
WORKER = "thread (0x2): ThreadPoolExecutor-0_0;Thread._bootstrap (threading.py:1032);_worker (concurrent/futures/thread.py:89);Queue.get (queue.py:171) 5000"


@pytest.mark.parametrize("lines,busy", [([UVLOOP_310, BUSY_310], 1), ([UVLOOP_311], 0), ([UVLOOP_PLAIN], 0), ([ASYNCIO_312], 0)],
                         ids=["uvloop-py3.10", "uvloop-py3.11", "uvloop-asyncio-run", "asyncio-py3.12"])  # fmt: skip
def test_an_idle_loop_is_idle_on_every_loop_and_python(tmp_path, lines, busy):
    """An idle event loop is idle whatever runs it, and the loop's thread is found by its loop frames, not by being
    the busiest (a pool thread with more samples is left out)."""
    f = tmp_path / "flame.txt"
    f.write_text("\n".join([WORKER, *(x.replace(": MainThread;", ";") for x in lines)]) + "\n")  # no thread names: py-spy may give none
    stacks, idle = loop_flame(str(f))
    assert sum(stacks.values()) == sum(int(x.rsplit(" ", 1)[1]) for x in lines) and not any("queue.py" in st for st in stacks)
    assert sum(stacks.values()) - idle == busy and stacks[IDLE_FRAME] == idle


def test_profiler_parsing_runs_off_the_loop_and_is_no_tool_call(tmp_path):
    """off_loop runs its function in the profiler's own `agprof-io` threads, not the loop's, and the `threads` layer of
    the rollout child records nothing of it: no tool call, no pool."""
    auto.install(("threads",))
    log = SpanLog(str(tmp_path / "cap"), "rollout")
    tools._activate(log)
    seen = []

    def parse():
        seen.append(threading.current_thread().name)
        return 7

    async def main():
        tools.rollout_of.set(3)
        seen.append(threading.current_thread().name)
        assert await sandbox_stacks.off_loop(parse) == 7
        await asyncio.get_running_loop().run_in_executor(None, time.sleep, 0)  # a user's call: recorded

    try:
        asyncio.run(main())
    finally:
        auto.restore()
        log.close()
        tools._activate(None)
    assert seen[0] != seen[1] and seen[1].startswith("agprof-io"), seen
    text = open(tmp_path / "cap" / "rollout.jsonl").read()
    recs = [json.loads(x) for x in text.splitlines()]
    names = [r["name"] for r in recs if r["k"] == "tool"]
    assert len(names) == 1 and "sleep" in names[0] and "agprof-io" not in text, names  # the user's call only


def test_a_cancelled_pull_finishes_its_parse_first():
    """Cancelling a task parked in off_loop: the CancelledError reaches it only once the parse ended, so whoever
    cancelled it (the final pull at stop) never reads state the parse is still writing."""
    state = []

    def parse():
        time.sleep(0.4)
        state.append("parsed")

    async def main():
        task = asyncio.ensure_future(sandbox_stacks.off_loop(parse))
        await asyncio.sleep(0.05)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        return list(state)

    assert asyncio.run(main()) == ["parsed"]


def test_loop_thread_cpu_from_the_real_heartbeat(tmp_path):
    """The OpenEnv server's heartbeat with `lcpu` records: each covers its stretch of wall time with the CPU time of the
    loop's thread; a stretch where the loop spins is near one core, one where it sleeps near zero."""
    auto.install(())  # an OpenEnv server: no `lag` layer, its heartbeat is started by hand
    log = SpanLog(str(tmp_path / "ext"), "envsrv-node-a-1")
    tools._activate(log)

    async def main():
        hb = asyncio.ensure_future(auto.heartbeat(cpu_every=0.5))
        await asyncio.sleep(1.2)  # idle
        t = time.time()
        while time.time() - t < 1.5:  # busy, yielding every 10 ms so the heartbeat still runs
            u = time.time()
            while time.time() - u < 0.01:
                pass
            await asyncio.sleep(0)
        hb.cancel()

    try:
        asyncio.run(main())
    finally:
        auto.restore()
        log.close()
        tools._activate(None)
    recs = [json.loads(x) for x in open(tmp_path / "ext" / "envsrv-node-a-1.jsonl")]
    cpu = [r for r in recs if r["k"] == "lcpu"]
    assert len(cpu) >= 4 and all(0 <= r["cpu"] <= r["t1"] - r["t0"] + 0.05 and r["t1"] - r["t0"] >= 0.5 for r in cpu), cpu
    assert cpu[0]["cpu"] / (cpu[0]["t1"] - cpu[0]["t0"]) < 0.2 and cpu[-1]["cpu"] / (cpu[-1]["t1"] - cpu[-1]["t0"]) > 0.7, cpu


def test_the_loop_thread_is_the_one_that_runs_the_sandbox_calls(tmp_path):
    """A server with two event loops (its own in MainThread, its capture proxy's in a thread, idler and with more
    samples): the flame is MainThread's, or the thread `srvstk` names."""
    f = tmp_path / "flame.txt"
    f.write_text("\n".join([UVLOOP_311.replace(" 299", " 80"), BUSY_310.replace(" 1", " 20").replace("asyncio_run (uvicorn/_compat.py:60)", "Runner.run (asyncio/runners.py:118)"),
                             UVLOOP_311.replace("MainThread", "Thread-1 (run)").replace("thread (3674898)", "thread (3674899)").replace(" 299", " 150")]) + "\n")  # fmt: skip
    assert loop_flame(str(f)) == ({IDLE_FRAME: 80, "<module> (<string>:1);run (uvicorn/main.py:632);run (uvicorn/server.py:86);Runner.run (asyncio/runners.py:118);handle (app.py:7)": 20}, 80)
    assert loop_flame(str(f), "Thread-1 (run)") == ({IDLE_FRAME: 150}, 150)
