"""
Tests for `pi-swarm` subagent capture (`capture/subagents.py`), worker session-key attribution (`tkey`), and
`build/subagents.py` -> `extra/teams.json` (chunking, validation, and strict privacy: zero prompt/task/command text).
"""

import json
import os
import zipfile

from trl_asyncgrpo_profile import bundlefile
from trl_asyncgrpo_profile.build import bundle
from trl_asyncgrpo_profile.capture import sandbox, subagents
from trl_asyncgrpo_profile.capture.spanlog import SpanLog


SECRET_PROMPT = "SUPER_SECRET_USER_PROMPT_DO_NOT_LEAK"
SECRET_CMD = "echo SUPER_SECRET_COMMAND_ARG"
SECRET_OUTPUT = "SUPER_SECRET_ASSISTANT_COMPLETION"


def _write_jsonl(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")


def _make_trial_dir(root, base_ts):
    """Create a realistic pi + pi-subagents agent dir with orchestrator + 2 parallel children (worker + scout)."""
    from datetime import datetime, timezone

    iso = lambda dt: datetime.fromtimestamp(base_ts + dt, tz=timezone.utc).isoformat().replace("+00:00", "Z")  # noqa: E731
    agent = root / "agent"
    # Orchestrator session
    _write_jsonl(agent / "pi" / "sessions" / "orch.jsonl", [
        {"type": "session", "timestamp": iso(0.0)},
        {"type": "message", "timestamp": iso(0.5), "message": {"role": "user", "content": [{"type": "text", "text": SECRET_PROMPT}]}},
        {"type": "message", "timestamp": iso(5.5), "message": {
            "role": "assistant", "stopReason": "toolUse",
            "usage": {"input": 2000, "output": 300, "reasoning": 120},
            "content": [{"type": "thinking", "thinking": SECRET_OUTPUT}, {"type": "toolCall", "name": "subagent", "arguments": {"tasks": [SECRET_CMD]}}],
        }},
        {"type": "message", "timestamp": iso(5.6), "message": {"role": "toolResult", "toolName": "subagent", "isError": False, "content": [{"type": "text", "text": "ok"}]}},
        {"type": "message", "timestamp": iso(7.0), "message": {
            "role": "assistant", "stopReason": "toolUse",
            "usage": {"input": 2400, "output": 80, "reasoning": 20},
            "content": [{"type": "toolCall", "name": "subagent_wait", "arguments": {"id": "w1"}}],
        }},
        {"type": "message", "timestamp": iso(25.0), "message": {"role": "toolResult", "toolName": "subagent_wait", "isError": False, "content": [{"type": "text", "text": SECRET_OUTPUT}]}},
        {"type": "message", "timestamp": iso(29.0), "message": {
            "role": "assistant", "stopReason": "stop",
            "usage": {"input": 4500, "output": 220, "reasoning": 50},
            "content": [{"type": "text", "text": SECRET_OUTPUT}],
        }},
    ])
    # Subagent metadata
    art = agent / "pi" / "sessions" / "subagent-artifacts"
    art.mkdir(parents=True, exist_ok=True)
    (art / "run-w1_worker_meta.json").write_text(json.dumps({"runId": "run-w1", "agent": "worker", "exitCode": 0, "model": "worker/m:high", "task": SECRET_PROMPT}))
    (art / "run-s1_scout_meta.json").write_text(json.dumps({"runId": "run-s1", "agent": "scout", "exitCode": 0, "model": "worker/m:low", "task": SECRET_PROMPT}))
    # Worker (slower straggler: ends at +24.8s)
    _write_jsonl(agent / "subagent-sessions" / "run-w1" / "run-0" / "session.jsonl", [
        {"type": "session", "timestamp": iso(6.0)},
        {"type": "message", "timestamp": iso(6.8), "message": {"role": "user", "content": [{"type": "text", "text": SECRET_PROMPT}]}},
        {"type": "message", "timestamp": iso(15.0), "message": {
            "role": "assistant", "stopReason": "toolUse",
            "usage": {"input": 1500, "output": 600, "reasoning": 400},
            "content": [{"type": "toolCall", "name": "bash", "arguments": {"command": SECRET_CMD}}],
        }},
        {"type": "message", "timestamp": iso(18.0), "message": {"role": "toolResult", "toolName": "bash", "isError": False, "content": [{"type": "text", "text": SECRET_OUTPUT}]}},
        {"type": "message", "timestamp": iso(24.8), "message": {
            "role": "assistant", "stopReason": "stop",
            "usage": {"input": 2200, "output": 450, "reasoning": 200},
            "content": [{"type": "text", "text": SECRET_OUTPUT}],
        }},
    ])
    # Scout (faster: ends at +16.0s)
    _write_jsonl(agent / "subagent-sessions" / "run-s1" / "run-0" / "session.jsonl", [
        {"type": "session", "timestamp": iso(6.2)},
        {"type": "message", "timestamp": iso(6.7), "message": {"role": "user", "content": [{"type": "text", "text": SECRET_PROMPT}]}},
        {"type": "message", "timestamp": iso(12.0), "message": {
            "role": "assistant", "stopReason": "toolUse",
            "usage": {"input": 1200, "output": 350, "reasoning": 100},
            "content": [{"type": "toolCall", "name": "read", "arguments": {"path": "/secret/path"}}],
        }},
        {"type": "message", "timestamp": iso(12.1), "message": {"role": "toolResult", "toolName": "read", "isError": False, "content": [{"type": "text", "text": SECRET_OUTPUT}]}},
        {"type": "message", "timestamp": iso(16.0), "message": {
            "role": "assistant", "stopReason": "stop",
            "usage": {"input": 1800, "output": 250, "reasoning": 80},
            "content": [{"type": "text", "text": SECRET_OUTPUT}],
        }},
    ])
    return agent


def test_swarm_subagents_capture_and_bundle(tmp_path):
    host_t0 = 1_700_000_000.0
    sb_offset = 12.5  # simulate a remote HF sandbox whose clock is 12.5 s ahead of the host
    agent_dir = _make_trial_dir(tmp_path / "trial", host_t0 + 10.0 + sb_offset)

    sw = subagents.collect_trial(agent_dir)
    assert sw is not None
    assert sw["n_children"] == 2
    assert [a["name"] for a in sw["actors"]] == ["orchestrator", "worker-1", "scout-1"]
    assert all(a["finished"] for a in sw["actors"])
    raw_json = json.dumps(sw)
    for secret in (SECRET_PROMPT, SECRET_CMD, SECRET_OUTPUT, "/secret/path"):
        assert secret not in raw_json

    # Write a minimal capture dir with trainer, rollout, and OpenEnv server ext log (including tkey + tswarm)
    cap = tmp_path / "cap"
    th = sandbox.h8("trial-0")
    orch_cap = sandbox.h8("sess-orch")
    work_cap = sandbox.h8("sess-work")

    tr = SpanLog(str(cap), "trainer_r0")
    tr.span("fetch", host_t0, host_t0 + 45.0, step=1)
    tr.span("step", host_t0, host_t0 + 46.0, step=1)
    tr.close()

    ro = SpanLog(str(cap), "rollout")
    ro.rec("ext", ro=1, trial=th, cap=orch_cap, ok=True, err=None, t0=host_t0, t1=host_t0 + 44.0)
    ro.rec("rollout", id=1, g=0, t0=host_t0, t1=host_t0 + 44.0, reqs=[], ok=True)
    ro.close()

    srv = SpanLog(os.path.join(str(cap), "ext"), "envsrv-h0-123")
    srv.rec("trial", trial=th, task=sandbox.h8("t0"), agent="pi-swarm", installed=True, keys=[orch_cap], ro=None, t=host_t0)
    srv.rec("sbx0", sb=0, trial=th, role="env", backend="hf-sandbox", image=sandbox.h8("img"), t=host_t0)
    srv.rec("tev", ev="environment-start", t=host_t0, ro=th)
    srv.rec("tool", name="start", tq=host_t0, t0=host_t0, t1=host_t0 + 5.0, ok=True, ro=th, g=None, turn=None, sub=None, a={"src": "sandbox", "phase": "start", "sb": 0})
    srv.rec("tool", name="exec npm", tq=host_t0 + 5.0, t0=host_t0 + 5.0, t1=host_t0 + 10.0, ok=True, ro=th, g=None, turn=None, sub=None, a={"src": "sandbox", "phase": "setup", "sb": 0})
    srv.rec("tev", ev="agent-start", t=host_t0 + 10.0, ro=th)
    srv.rec("tkey", trial=th, cap=work_cap, role="worker")
    # Orchestrator & worker proxy model calls on host clock
    for a, b, p, c in ((10.5, 15.5, 2000, 300), (15.6, 17.0, 2400, 80), (35.0, 39.0, 4500, 220)):
        srv.rec("preq", cap=orch_cap, t0=host_t0 + a, t1=host_t0 + b, p=p, c=c, st=200, ro=None, sub=None)
    for a, b, p, c in ((16.8, 25.0, 1500, 600), (28.0, 34.8, 2200, 450)):
        srv.rec("preq", cap=work_cap, t0=host_t0 + a, t1=host_t0 + b, p=p, c=c, st=200, ro=None, sub=None)
    srv.rec("tev", ev="agent-end", t=host_t0 + 39.5, ro=th)
    srv.rec("tool", name="exec pytest", tq=host_t0 + 39.5, t0=host_t0 + 39.5, t1=host_t0 + 42.0, ok=True, ro=th, g=None, turn=None, sub=None, a={"src": "sandbox", "phase": "grade", "sb": 0})
    srv.rec("sbx", sb=0, trial=th, t_ask=host_t0, t_up=host_t0 + 5.0, t_ready=host_t0 + 10.0, t_down0=host_t0 + 42.0, t_down1=host_t0 + 44.0, ok=True, err=None, n_exec=3, in_state="not-installed:no kit", in_bytes=0)
    srv.rec("tswarm", trial=th, rewards={"correctness": 1.0}, **sw)
    srv.close()

    out_path = str(tmp_path / "swarm.agprof")
    path, manifest, summ = bundle.build_bundle(str(cap), out_path)
    problems, notes = bundlefile.check_bundle(path)
    assert problems == [], problems
    assert "teams" not in manifest["capture"]["build_problems"]
    # Worker preqs must be attributed (zero orphans!)
    assert summ["sandbox"]["model_calls"] == 5
    assert summ["sandbox"]["model_calls_unattributed"] == 0

    with zipfile.ZipFile(path) as z:
        # Privacy check across EVERY entry in the zip bundle
        for nm in z.namelist():
            if nm.endswith(".json"):
                txt = z.read(nm).decode("utf-8", errors="replace")
                for secret in (SECRET_PROMPT, SECRET_CMD, SECRET_OUTPUT, "/secret/path"):
                    assert secret not in txt, f"leaked {secret} in {nm}"
        T = bundlefile.load_extra(z, manifest["extras"]["teams"])
        assert T["mode"] == "swarm"
        (t,) = T["teams"]
        assert t["n_children"] == 2 and t["max_concurrent"] == 2 and t["n_finished"] == 2
        assert t["orch_tok"] == 600 and t["worker_tok"] == 1650
        (d,) = T["detail"]
        rows = json.loads(z.read(d["rows"]))
        (rounds,) = rows["rounds"]
        assert len(rounds) == 1
        # worker-1 (sub=1) ended at +24.8, scout-1 (sub=2) at +16.0 -> worker-1 held the wave barrier by ~8.8s
        assert rounds[0]["crit"] == 1
        assert abs(rounds[0]["wait_tail"] - 8.8) < 0.2
        # Verify clock alignment snapped the +12.5s sandbox offset right onto host_t0 + 15.5s
        C = json.loads(z.read(d["entry"]))
        orch_call_t1 = [C["calls"]["t1"][i] for i in range(len(C["calls"]["t1"])) if C["calls"]["sub"][i] == 0]
        expected_rel = host_t0 + 15.5 - manifest["meta"]["t0_unix"]
        assert abs(orch_call_t1[0] - expected_rel) < 0.05
        assert T["summary"]["swarm"]["clock_align"] == {"preq": 1}
        assert T["summary"]["findings"]
