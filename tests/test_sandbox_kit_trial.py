"""
The in-box kit wired into the sandbox layer, through a real Harbor `Trial` in a local-subprocess box (tests/sbx_box.py,
tests/sbx_kit_box.py): mini-swe-agent's real Harbor adapter runs a scripted Python agent inside the box through the
environment's exec, as Harbor runs mini-swe-agent; the kit is installed after `start`, pulled every 0.5 s here
(`AGPROF_SANDBOX_PULL_S`) and once before `stop`, and every assertion is made on the capture's records.

    sbatch -p <cpu partition> tests/sandbox.sbatch
"""

import asyncio
import json
import os
import sys

import pytest


pytest.importorskip("harbor.trial.trial")

from trl_asyncgrpo_profile.capture import auto, sandbox, tools  # noqa: E402
from trl_asyncgrpo_profile.capture.spanlog import SpanLog  # noqa: E402


def records(path):
    out = []
    for f in sorted(os.listdir(path)):
        if f.endswith(".jsonl"):
            out += [json.loads(line) for line in open(os.path.join(path, f)) if line.strip()]
    return out


class Capture:
    def __init__(self, path):
        auto.install(auto.DEFAULT_LAYERS)
        self.log = SpanLog(str(path), "rollout")
        tools._activate(self.log)

    def close(self):
        auto.restore()
        self.log.close()
        tools._activate(None)
        return records(self.log.out)


@pytest.fixture(autouse=True)
def fast_pulls(monkeypatch):
    monkeypatch.setenv("AGPROF_SANDBOX_PULL_S", "0.5")
    monkeypatch.setenv("PROXY_URL", "http://127.0.0.1:9")  # the scripted agent makes no model call


def run_trial(tmp_path, box="sbx_box:LocalBox", die_after=-1, name="oe-kit-0000abcd", env=None):
    from harbor.models.trial.config import AgentConfig, EnvironmentConfig, TaskConfig, TrialConfig, VerifierConfig
    from harbor.trial.trial import Trial
    from sbx_box import make_task
    from sbx_kit_box import write_agent

    os.environ["KIT_AGENT"] = str(tmp_path / f"agent-{name}.py")
    write_agent(os.environ["KIT_AGENT"], die_after)
    config = TrialConfig(
        task=TaskConfig(path=make_task(tmp_path / name)),
        agent=AgentConfig(import_path="sbx_kit_box:ScriptedAgent", model_name="openai/stub", env=env or {}),
        environment=EnvironmentConfig(import_path=box, delete=True),
        verifier=VerifierConfig(),
        trial_name=name,
        trials_dir=tmp_path / "trials",
    )

    async def main():
        trial = await Trial.create(config)
        return await trial.run()

    res = asyncio.run(main())
    out = tmp_path / "trials" / name / "agent" / "agent-out.json"
    return res, (json.loads(out.read_text()) if out.exists() else None)


def kinds(recs, k):
    return [r for r in recs if r["k"] == k]


def test_kit_records_every_tool_call(tmp_path):
    cap = Capture(tmp_path / "cap")
    res, out = run_trial(tmp_path)
    recs = cap.close()
    assert res.exception_info is None and res.verifier_result.rewards == {"reward": 1.0}
    assert out[2] == 0 and "call 7 rc 0" in out[0]
    (trial,) = kinds(recs, "trial")
    assert trial["agent"] == "mini-swe-agent" and trial["installed"] is True
    (kit,) = kinds(recs, "sbkit")
    assert kit["ok"] and kit["in_state"] == "no-cgroup" and kit["pidns"].startswith("pid:[") and kit["in_pid1"] > 0
    (sbx,) = kinds(recs, "sbx")
    assert sbx["in_state"] == "no-cgroup" and sbx["in_bytes"] > 0
    pulls = kinds(recs, "sbpull")
    assert len(pulls) >= 3 and all(p["ok"] for p in pulls) and [p["final"] for p in pulls].count(True) == 1
    assert pulls[-1]["final"] and pulls[-1]["t1"] <= sbx["t_down1"]
    assert all(p["t0"] <= p["in_clk"] <= p["t1"] + 0.01 for p in pulls)  # same clock on one node
    py = [r for r in kinds(recs, "icmd") if r["src"] == "py"]
    assert [(r["name"], r["rc"]) for r in py] == [
        ("ls", 0), ("cat", 0), ("exit", 3), (os.path.basename(sys.executable), 0), ("bash", 0), ("bash", 1),
        ("bash", 7), ("true", 0),
    ]  # fmt: skip
    assert all(r["sb"] == sbx["sb"] for r in py)
    sh = [r for r in kinds(recs, "icmd") if r["src"] == "sh"]
    agent = next(r for r in sh if r["name"] == "set")  # the agent exec itself, as Harbor sends it
    assert agent["rc"] is None and agent["t1_hi"] >= max(r["t1"] for r in py)  # ended, seen by the poller
    tools_ = sorted((r for r in sh if r is not agent), key=lambda r: r["t0"])
    assert [(r["name"], r["rc"]) for r in tools_] == [("grep", None), ("false", None), ("sleep", None)]
    assert [r["pid"] for r in tools_] == [r["pid"] for r in py[4:7]]  # the same bash, seen from both sides
    busy = py[3]
    row = next(r for r in kinds(recs, "iproc") if r["pid"] == busy["pid"])
    assert abs(row["t0"] - busy["t0"]) < 0.03 and busy["t1"] - 0.55 < row["t1"] <= busy["t1"] + 0.02 and busy["u"] >= 1.8
    # read by the builder: each `bash -c` the agent ran is one command row (the agent's), not two
    from trl_asyncgrpo_profile.build.sandbox import Inside, load

    m = load(str(tmp_path / "cap"))
    (g,) = m.boxes
    built = sorted((c["name"], c["rc"], c["src"]) for c in Inside(m, g).cmds if c["name"] == "bash")
    assert built == [("bash", 0, "py"), ("bash", 1, "py"), ("bash", 7, "py")]
    (poller,) = [r for r in kinds(recs, "iproc") if r["pid"] == kit["rec"]]  # the poller's own row: its cost
    assert poller["comm"] == "sh" and poller["open"] and poller["u"] + poller["s"] > 0
    rows = [r for r in kinds(recs, "tool") if (r.get("a") or {}).get("src") == "sandbox"]
    assert not [r for r in rows if "rec.sh" in r["name"] or "agprof" in r["name"]]  # the kit's execs are not the trial's
    text = " ".join(json.dumps(r) for r in recs)
    assert "grep -c" not in text and "/etc/passwd" not in text and "answer.txt" not in text


def test_kit_changes_nothing_the_agent_sees(tmp_path):
    _, off = run_trial(tmp_path, name="oe-kit-off")
    cap = Capture(tmp_path / "cap")
    _, on = run_trial(tmp_path, name="oe-kit-on")
    recs = cap.close()
    assert on == off and off[2] == 0 and "err line" in off[0]
    assert kinds(recs, "sbkit")[0]["ok"] and len(kinds(recs, "icmd")) >= 8


def test_agent_config_pythonpath_and_bash_env(tmp_path, monkeypatch):
    # Harbor puts AgentConfig.env over the per-exec env (a scope): the kit's PYTHONPATH is composed with the config's
    lib = tmp_path / "agent-lib"
    lib.mkdir()
    cap = Capture(tmp_path / "cap")
    _, out = run_trial(tmp_path, name="oe-kit-pp", env={"PYTHONPATH": str(lib)})
    st = sandbox.summary()["status"]
    recs = cap.close()
    assert out[2] == 0 and len([r for r in kinds(recs, "icmd") if r["src"] == "py"]) == 8
    assert "kit_bash_env" not in st and st["trial_reads"] == "ok" and st["installed_agent"] == "ok"
    assert st["environment_reads"] == "ok"  # scoped_exec_env among them
    # the config's own BASH_ENV wins: the bash hook is off for that trial, with a status line
    img = tmp_path / "agent_env.sh"
    img.write_text("AGENT_ENV=1\n")
    cap = Capture(tmp_path / "cap2")
    _, out = run_trial(tmp_path, name="oe-kit-be", env={"BASH_ENV": str(img)})
    st = sandbox.summary()["status"]
    recs = cap.close()
    assert out[2] == 0 and st["kit_bash_env"].startswith("off:")
    assert [r for r in kinds(recs, "icmd") if r["src"] == "sh"] == [] and len(kinds(recs, "icmd")) == 8
    # the config's other keys still beat the per-exec env, as without the kit: Harbor's own docstring example
    monkeypatch.setenv("KIT_EXEC_ENV", json.dumps({"IS_SANDBOX": "1"}))
    _, off = run_trial(tmp_path, name="oe-kit-is-off", env={"PYTHONPATH": str(lib), "IS_SANDBOX": "0"})
    cap = Capture(tmp_path / "cap3")
    _, on = run_trial(tmp_path, name="oe-kit-is-on", env={"PYTHONPATH": str(lib), "IS_SANDBOX": "0"})
    recs = cap.close()
    assert "IS_SANDBOX 0\n" in off[0] and on == off and len([r for r in kinds(recs, "icmd") if r["src"] == "py"]) == 8


def test_unwritable_tmp_and_home_leave_the_kit_out(tmp_path):
    cap = Capture(tmp_path / "cap")
    res, out = run_trial(tmp_path, box="sbx_kit_box:ReadOnlyTmpBox")
    recs = cap.close()
    assert res.exception_info is None and res.verifier_result.rewards == {"reward": 1.0} and out[2] == 0
    (kit,) = kinds(recs, "sbkit")
    assert not kit["ok"] and kit["in_state"] == "not-installed:no writable dir"
    assert kinds(recs, "sbx")[0]["in_state"] == "not-installed:no writable dir"
    assert kinds(recs, "sbpull") == [] and kinds(recs, "icmd") == []


def test_a_box_that_dies_keeps_what_was_pulled(tmp_path):
    cap = Capture(tmp_path / "cap")
    res, out = run_trial(tmp_path, box="sbx_kit_box:DyingBox", die_after=2)
    recs = cap.close()
    assert out[2] == 0 and res.exception_info is not None  # the trial fails on its own after the box is gone
    pulls = kinds(recs, "sbpull")
    assert any(p["ok"] for p in pulls) and not pulls[-1]["ok"] and pulls[-1]["final"]
    (sbx,) = kinds(recs, "sbx")
    assert sbx["in_state"].startswith("partial:")
    py = [r for r in kinds(recs, "icmd") if r["src"] == "py"]
    assert [(r["name"], r["rc"]) for r in py[:3]] == [("ls", 0), ("cat", 0), ("exit", 3)]  # pulled before it died
    run = [r for r in kinds(recs, "icmd") if r["src"] == "sh" and r["name"] == "set"]
    assert run and run[-1]["noend"] and run[-1]["t1"] is None  # the agent run, seen starting, comes out open
    assert sbx["t_down1"] - sbx["t_down0"] < sandbox.KIT_PULL_S + 2
