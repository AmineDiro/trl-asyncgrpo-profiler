"""
The builder's output against a reference: a capture directory written record by record (the sandbox capture of
tests/sbx_fixture.py, plus telemetry, three teams of agents with their sampler file and box py-spy files, a loop stall
with its py-spy dump, and JSONL lines a crash or a copy leaves behind) builds the run in tests/build_reference.json.gz.
That file was written by the builder before it was made faster (a60c2cb): a change to the builder that changes its
output fails here. When the output is meant to change, write the file again with the new builder:

    PYTHONPATH=src:tests python tests/test_build_reference.py

Needs numpy (the bundle writer).
"""

import gzip
import json
import os
import sys

from trl_asyncgrpo_profile.build import bundle

import sbx_fixture


T = sbx_fixture.T
REFERENCE = os.path.join(os.path.dirname(__file__), "build_reference.json.gz")


def jsonl(path, recs, mode="a"):
    with open(path, mode) as f:
        f.write("".join(json.dumps(r) + "\n" for r in recs))


def write_teams(raw):
    """Three teams of two agents in three rounds (the async_grpo_teams example's records); the last one still running
    when the capture ends (no rollout record, one model call with no rollout id)."""
    recs, ext = [{"k": "tthr", "nid": 1, "name": "MainThread"}, {"k": "tthr", "nid": 2, "name": "ThreadPoolExecutor-0_3"}], []
    rid = 1000
    for k in range(3):
        ro, t_start, reqs, end = 10 + k, T + 5 + 15 * k, [], 0.0
        for s, name in enumerate(("planner", "coder")):
            recs.append({"k": "tname", "ro": ro, "sub": s, "name": name})
        for r in range(3):
            for s in range(2):
                a = t_start + 1 + 4 * r + 0.25 * s
                recs.append({"k": "tool", "name": "Tok.apply_chat_template", "tq": a - 0.3, "t0": a - 0.2, "t1": a - 0.05, "ok": True, "ro": ro,
                             "g": k, "turn": r, "sub": s, "a": {"src": "thread"}})  # fmt: skip
                q0 = {"k": "req0", "id": rid, "t0": a, "p": 100 + 7 * r, "v": r}
                q1 = {"k": "req", "id": rid, "t0": a, "t1": a + 1.5 + 0.3 * s, "c": 40 + 11 * r + s, "st": 200, "sub": s}
                if not (k == 2 and r == 0 and s == 1):  # a request from before requests carried their rollout
                    q0.update(ro=ro, sub=s)
                    q1["ro"] = ro
                recs += [q0, q1]
                reqs.append(rid)
                rid += 1
                x0, x1 = a + 1.9, a + 3.2 + 0.4 * s
                board = (r + s) % 2 == 1
                tool = "team.board_exec" if board else "team.sandbox_exec"
                rc = 124 if (k, r, s) == (1, 2, 0) else 0
                recs.append({"k": "tool", "name": "exec", "tq": x0, "t0": x0, "t1": x1, "ok": rc == 0, "ro": ro, "g": k, "turn": r, "sub": s,
                             "a": {"src": "sandbox", "tool": tool, "rc": rc, **({"rt_err": "oci"} if rc else {})}})  # fmt: skip
                recs.append({"k": "tsh", "ro": ro, "sub": s, "t": x0 + 0.11})
                if board:
                    recs.append({"k": "tboard", "ro": ro, "sub": s, "cmd": "wait" if r else "post", "args": "x", "ps": x0 + 0.15, "t0": x0 + 0.3,
                                 "t1": x1 - 0.1, "lw": 0.05, "ln": 1, "lwx": 0.05, "lh": 0.01, "rs": 0.01, "rb": 2048, "ws": 0.02, "wb": 512,
                                 "ss": 0.2 * r, "sn": r, "n": 3, "rc": 0, "err": "lock" if r == 2 else None})  # fmt: skip
                else:
                    recs.append({"k": "tcmd", "ro": ro, "sub": s, "t0": x0, "cmd": f"ls -la /fsx/someone/work/{k} && cat notes.txt",
                                 "head": "total 8\n", "tail": "done\n", "n_out": 2})  # fmt: skip
                recs.append({"k": "tround", "ro": ro, "sub": s, "r": r, "t0": a - 0.3, "t1": x1})
                end = max(end, x1)
        recs.append({"k": "tteam", "ro": ro, "names": {"planner": 0, "coder": 1}, "board": f"/data/boards/b{k}", "error": "boom" if k == 1 else None,
                     "err_class": "Timeout" if k == 1 else None, "grades": [1.0, 0.5], "t": end + 0.5})  # fmt: skip
        if k < 2:
            recs.append({"k": "rollout", "id": ro, "g": k, "t0": t_start, "t1": end + 1, "reqs": reqs, "ok": k == 0})
        for s in range(2):
            ext.append({"k": "tbox", "key": f"b{k}/{s}", "team": f"/data/boards/b{k}", "agent": f"agent {s}", "how": "cgroup" if s else "pids"})
            pid = 500 + 10 * k + s
            ext.append({"k": "tbspy", "key": f"b{k}/agent{s}", "pid": pid, "cmd": "python run.py", "t": t_start + 2, "file": f"ext/boxspy/{pid}.txt"})
            if (k, s) != (2, 1):
                ext.append({"k": "tbspy_end", "pid": pid, "t": t_start + 12, "rc": 0})
    recs.append({"k": "http_err", "t": T + 30, "err": "ConnectError", "label": "vllm"})
    # the sampler: CPU per thread, runtime process and box, a second at a time; the rollout worker's stacks
    for i in range(60):
        ext.append({"k": "tcpu", "t": T + i, "dt": 1.0 if i % 7 else 0.9, "thr": {"1": 0.5 + 0.01 * i, "2": 0.1, "3": 0.02}, "rt": {"conmon": 0.05},
                    "box": {f"b{k}/{s}": 0.1 * (k + 1) + 0.03 * s for k in range(3) for s in range(2) if 5 + 15 * k <= i < 20 + 15 * k},
                    "own": 0.6, "kids": 0.1 * (i % 3)})  # fmt: skip
    ext += [{"k": "tbspy_skip", "pid": 9}, {"k": "tspy", "rate": 20}, {"k": "tsd", "i": 0, "s": "_bootstrap (threading.py:1);run (a.py:2);select (selectors.py:3)"},
            {"k": "tsd", "i": 1, "s": "_bootstrap (threading.py:1);run (a.py:2);score (reward.py:12)"}]  # fmt: skip
    ext += [{"k": "tstk", "i": i % 2, "th": "MainThread" if i % 3 else "pool", "t": T + i, "n": 5 + i % 4} for i in range(40)]
    os.makedirs(os.path.join(raw, "ext", "boxspy"), exist_ok=True)
    for k in range(3):
        for s in range(2):
            pid = 500 + 10 * k + s
            if (k, s) == (1, 1):  # its sampler wrote no sample, only a log
                with open(os.path.join(raw, "ext", "boxspy", f"{pid}.txt.log"), "w") as f:
                    f.write("Error: permission denied\n")
                continue
            with open(os.path.join(raw, "ext", "boxspy", f"{pid}.txt"), "w") as f:
                f.write(f"main (run.py:1);work (run.py:{5 + s}) {12 + k}\nmain (run.py:1);idle (run.py:9) 3\nbroken line\n")
    jsonl(os.path.join(raw, "rollout.jsonl"), recs)
    jsonl(os.path.join(raw, "ext", "teams-node-1.jsonl"), ext, "w")


def write(raw):
    sbx_fixture.write(raw)
    # the sidecar's ticks, a second apart
    jsonl(os.path.join(raw, "telemetry.jsonl"), [{"t": T - 1 + i, "gpu": {}, "proc": {"rollout": {"cpu": 40.0 + i % 5, "rss_gb": 1.25, "thr": 12}},
                                                  "host": {"cpu": 12.5, "mem_used_gb": 30.0}, "cost_s": 0.001} for i in range(73)], "w")  # fmt: skip
    write_teams(raw)
    # a stall of the rollout worker's loop with its py-spy dump: beat 2 is the stall's, beat 1 no stall's
    jsonl(os.path.join(raw, "rollout.jsonl"), [{"k": "stall", "t0": T + 33, "t1": T + 33.4, "loop": "asyncio", "n": 3, "win": 0.4, "cpu": 0.3,
                                               "rq": 0.05, "oth": 0.01, "stacks": [["run_forever (asyncio/base_events.py:640);score (reward.py:12)", 1, 1, 3]],
                                               "tasks": [["Task-7", 3]], "spy": ["rollout.1.0.pyspy", 2], "lt": [1234], "gc": [3, 1, 0]}])  # fmt: skip
    beat = ('Thread 1234 (active+gil): "MainThread"\n    score (reward.py:12)\n    run_forever (asyncio/base_events.py:640)\n'
            'Thread 0x7f01 (active+gil): "hog"\n    spin (app/hog.py:3)\n    run (threading.py:1012)\nThread 99 (idle): "pool"\n'
            "    _worker (concurrent/futures/thread.py:89)\n\n")  # fmt: skip
    with open(os.path.join(raw, "rollout.1.0.pyspy"), "w") as f:
        f.write(f"== beat 1 t0 {T + 10} t1 {T + 10.01} rc 0\n{beat}== beat 2 t0 {T + 33.1} t1 {T + 33.13} rc 0\n{beat}")
    # what a crash or a copy leaves in a JSONL file: NaN, bytes that are not UTF-8, a lone surrogate, a cut line, not an object
    with open(os.path.join(raw, "rollout.jsonl"), "ab") as f:
        f.write(b'{"k": "note", "x": NaN}\n{"k": "note", "s": "caf\xe9"}\n{"k": "note", "s": "\\ud800"}\n[1, 2]\n\n{"k": "tool", "name": ')


def built(tmp_path):
    raw = str(tmp_path / "cap")
    write(raw)
    run, summ = bundle.build_run(raw, "ref")
    return json.loads(bundle.dumps(bundle.clean({"run": run, "summary": summ})))


def test_the_build_matches_the_reference(tmp_path):
    got = built(tmp_path)
    with gzip.open(REFERENCE, "rt") as f:
        want = json.load(f)
    assert got["run"]["build_problems"] == {}
    assert got["run"]["teams"] and got["run"]["loop_stalls"]["stalls"][-1]["dump"] and got["run"]["series"]["sandbox"]
    for key in sorted(set(want["run"]) | set(got["run"])):
        assert got["run"].get(key) == want["run"].get(key), key
    assert got["summary"] == want["summary"]


if __name__ == "__main__":
    import pathlib
    import tempfile

    with tempfile.TemporaryDirectory() as d:
        out = built(pathlib.Path(d))
    with gzip.open(REFERENCE, "wt") as f:
        json.dump(out, f, separators=(",", ":"), sort_keys=True)
    print("wrote", REFERENCE, os.path.getsize(REFERENCE), "bytes;", "run keys:", sorted(out["run"]))
    sys.exit(0)
