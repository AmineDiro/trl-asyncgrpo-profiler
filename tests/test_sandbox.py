"""
The sandbox layer (capture/sandbox.py) and its builder (build/sandbox.py), on real Harbor 0.25.0 and OpenEnv 0.15.0
objects: a real `Trial` with Harbor's oracle agent in a local-subprocess box (tests/sbx_box.py), OpenEnv's real
`InferenceClient` behind a Starlette proxy. Stand-ins only for remote services (the inference engine, the harbor_env
server). Skipped where Harbor is not installed (Python < 3.12).

    sbatch -p <cpu partition> tests/sandbox.sbatch
"""

import asyncio
import json
import os
import shutil
import socket
import subprocess
import sys
import zipfile

import pytest


pytest.importorskip("harbor.trial.trial")

from trl_asyncgrpo_profile import bundlefile  # noqa: E402
from trl_asyncgrpo_profile.build import bundle  # noqa: E402
from trl_asyncgrpo_profile.build.sandbox import timeline_text  # noqa: E402
from trl_asyncgrpo_profile.capture import auto, sandbox, tools  # noqa: E402
from trl_asyncgrpo_profile.capture.compat import SANDBOX_MODULES, resolves  # noqa: E402
from trl_asyncgrpo_profile.capture.spanlog import SpanLog  # noqa: E402


HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(os.path.dirname(HERE), "src")
HARBOR_ENV_SRC = os.environ.get("HARBOR_ENV_SRC")  # envs/harbor_env of OpenEnv's v0.15.0 tag (not in the wheel)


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
    """The rollout child's capture: automatic layers with `sandbox`, a rollout log."""
    auto.install(auto.DEFAULT_LAYERS)
    log = SpanLog(str(tmp_path / "cap"), "rollout")
    tools._activate(log)
    yield log
    auto.restore()
    log.close()
    tools._activate(None)


def test_names_exist_in_the_pinned_versions(tmp_path):
    """Every name compat.py lists for the sandbox layer resolves in the installed Harbor, OpenEnv, hub, Starlette
    and httpx (harbor_env when its source is given)."""
    import importlib

    for mod_name, comps in SANDBOX_MODULES.items():
        if mod_name == "harbor_env.harness" and not HARBOR_ENV_SRC:
            continue
        if mod_name == "harbor_env.harness":
            _harbor_env(tmp_path)
        mod = importlib.import_module(mod_name)
        for comp, paths in comps.items():
            assert all(resolves(mod, p) for p in paths), (mod_name, comp)


def test_program_names():
    p = sandbox.program
    assert p("set -o pipefail; mini-swe-agent --yolo --task='x y' 2>&1 </dev/null | tee /logs/agent/m.txt") == "mini-swe-agent"
    assert p('if [ -f "$HOME/.local/bin/env" ]; then . "$HOME/.local/bin/env"; fi; FOO=1 /usr/bin/python3 -c pass') == "python3"
    assert p("chmod +x /solution/solve.sh") == "chmod"
    assert p("bash /solution/solve.sh > /logs/agent/oracle.txt 2>&1") == "bash"
    assert p("cd /app && echo hi > out.txt") == "echo"
    assert p("echo out; echo err >&2; exit 3") == "echo"
    assert p("set -euo pipefail; if ! command -v uv >/dev/null 2>&1; then curl -LsSf https://x/install.sh | sh; fi") == "curl"
    assert p('"$AGENT" --run') == "?"
    assert p("") == "sh"


def test_context_carry_into_executor_threads(cap):
    """A record made in a `run_in_executor` thread carries the rollout of the code that submitted it."""
    seen = []

    def in_thread():
        seen.append(tools.rollout_of.get())
        tools.record_tool("inside", 1.0, 1.0, 2.0)

    async def main():
        tools.rollout_of.set(7)
        await asyncio.get_running_loop().run_in_executor(None, in_thread)

    asyncio.run(main())
    cap.flush()
    recs = records(cap.out)
    assert seen == [7]
    assert [r["ro"] for r in recs if r["k"] == "tool" and r["name"] == "inside"] == [7]


def _trial(tmp_path, name="oe-count-files-0000abcd", session="sess-0001", kwargs=None):
    import socket

    from sbx_box import make_task, proxy_app, run_trial, serve, start_engine

    async def main():
        engine = start_engine()
        s = socket.socket()
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
        s.close()
        os.environ["PROXY_URL"] = f"http://127.0.0.1:{port}"
        server, task = await serve(proxy_app(engine), port)
        try:
            return await run_trial(make_task(tmp_path), tmp_path / "trials", name, session, kwargs)
        finally:
            server.should_exit = True
            await task

    return asyncio.run(main())


def test_trial_keys_hold_a_session_nested_in_the_agent_kwargs(cap, tmp_path):
    """OpenEnv's pi seam gives the agent its session key inside a kwarg dict (`intercept_config`), not as a value of its
    own: the trial record still holds its hash, so pi's model calls find their trial."""
    from openenv.harbor.seams import SEAMS

    res = _trial(tmp_path, kwargs=SEAMS["pi"].kwargs("http://127.0.0.1:9", "sess-nested-0002", "m"))
    assert res.exception_info is None
    cap.flush()
    (trial,) = [r for r in records(cap.out) if r["k"] == "trial"]
    assert sandbox.h8("sess-nested-0002") in trial["keys"]


def test_trial_in_a_local_box(cap, tmp_path):
    """A real Harbor Trial (oracle agent) in a local-subprocess box: start, every exec with its rc, uploads,
    downloads and stop, each with its phase; every trial event; the two model calls the solution makes through the
    proxy, tied to the trial by the session key."""
    res = _trial(tmp_path)
    assert res.exception_info is None and res.verifier_result.rewards == {"reward": 1.0}
    cap.flush()
    recs = records(cap.out)
    th = sandbox.h8("oe-count-files-0000abcd")
    evs = [r["ev"] for r in recs if r["k"] == "tev"]
    assert evs == ["start", "environment-start", "agent-start", "agent-end", "verification-start", "end"]
    (trial,) = [r for r in recs if r["k"] == "trial"]
    assert trial["trial"] == th and trial["agent"] == "oracle" and sandbox.h8("sess-0001") in trial["keys"]
    (sbx0,) = [r for r in recs if r["k"] == "sbx0"]
    (sbx,) = [r for r in recs if r["k"] == "sbx"]
    assert sbx0["trial"] == th and sbx0["backend"] == "local-box" and sbx["ok"] and sbx["n_exec"] >= 2
    assert sbx["t_ask"] <= sbx["t_up"] <= sbx["t_ready"] <= sbx["t_down0"] <= sbx["t_down1"]
    rows = [r for r in recs if r["k"] == "tool" and (r["a"] or {}).get("src") == "sandbox"]
    phases = {(r["name"], r["a"]["phase"]) for r in rows}
    assert ("start", "start") in phases and ("stop", "teardown") in phases
    assert ("exec solve.sh", "agent") in phases  # the oracle runs the task's solution script
    assert ("upload_dir", "agent") in phases and any(p == "grade" for _, p in phases)
    assert all(r["a"]["rc"] == 0 for r in rows if r["name"].startswith("exec") and r["name"] != "exec test")  # is_dir probes
    assert all(r["ro"] == th for r in rows)
    preq = [r for r in recs if r["k"] == "preq"]
    assert len(preq) == 2 and all(p["cap"] == sandbox.h8("sess-0001") and p["st"] == 200 and (p["p"], p["c"]) == (11, 3) for p in preq)
    agent = next(r for r in rows if r["name"] == "exec solve.sh")
    assert all(agent["t0"] <= p["t0"] and p["t1"] <= agent["t1"] for p in preq)
    text = " ".join(json.dumps(r) for r in recs)
    # the kit's pulls were parsed in the profiler's threads, and the threads layer recorded none of it as a call
    assert [r for r in recs if r["k"] == "sbpull"] and "agprof-io" not in text
    assert not [r for r in recs if r["k"] == "tool" and r["name"].startswith("trl_asyncgrpo_profile")]
    assert "oe-count-files" not in text and "sess-0001" not in text and "answer.txt" not in text  # names hashed, no command text


def test_a_failing_command_keeps_its_rc_and_the_trial_runs_unchanged(cap, tmp_path):
    from sbx_box import LocalBox

    from harbor.models.task.config import EnvironmentConfig as TaskEnv
    from harbor.models.trial.paths import TrialPaths

    async def main():
        paths = TrialPaths(trial_dir=tmp_path / "t")
        paths.mkdir()
        env = LocalBox(environment_dir=tmp_path, environment_name="x", session_id="tr__env", trial_paths=paths, task_env_config=TaskEnv())
        sandbox.adopt(env)
        await env.start(force_build=False)
        r = await env.exec("echo out; echo err >&2; exit 3")
        await env.stop(delete=True)
        return r

    r = asyncio.run(main())
    assert (r.stdout, r.stderr, r.return_code) == ("out\n", "err\n", 3)
    cap.flush()
    (row,) = [x for x in records(cap.out) if x["k"] == "tool" and x["name"] == "exec echo"]
    assert row["a"]["rc"] == 3 and row["ok"] is False and row["a"]["phase"] == "setup"


def _harbor_env(tmp_path):
    if not HARBOR_ENV_SRC:
        pytest.skip("HARBOR_ENV_SRC not set (OpenEnv's envs/harbor_env from the v0.15.0 tag)")
    shutil.copytree(HARBOR_ENV_SRC, tmp_path / "pkgs" / "harbor_env")
    sys.path.insert(0, str(tmp_path / "pkgs"))


def test_ext_when_the_server_call_fails_and_when_it_works(cap, tmp_path):
    """`wait_for_completion` with the real HarborEnv client against a port nobody listens on: result None, so the
    ext record has no trial and err "transport". Then against a stand-in for the remote harbor_env server."""
    _harbor_env(tmp_path)
    from harbor_env.harness import HarborSession  # imported after the capture started: the post-import hook patches it

    from openenv.harbor.client import HarborEnv
    from openenv.harbor.models import HarborRolloutResult

    def session(env):
        return HarborSession(env=env, split="s", task_index=0, instruction="i", harness="mini-swe-agent", sandbox="x",
                             llm_url="http://127.0.0.1:9", model="m")  # fmt: skip

    class Server:  # the remote harbor_env server
        def run_rollout(self, **kw):
            return HarborRolloutResult(trial_name="oe-t-1", session_id="sess-9", ok=True)

    tok = tools.rollout_of.set(5)  # the rollout TRL's harness thread carries
    try:
        assert session(HarborEnv(base_url="http://127.0.0.1:9")).wait_for_completion() == 1
        assert session(Server()).wait_for_completion() == 0
    finally:
        tools.rollout_of.reset(tok)
    cap.flush()
    recs = records(cap.out)
    ext = [r for r in recs if r["k"] == "ext"]
    assert [(e["ro"], e["trial"], e["cap"], e["ok"], e["err"]) for e in ext] == [
        (5, None, None, False, "transport"), (5, sandbox.h8("oe-t-1"), sandbox.h8("sess-9"), True, None)]
    assert [r["a"]["phase"] for r in recs if r["k"] == "tool"] == ["session", "session"]


def test_env_server_under_agprof_exec(tmp_path):
    """`agprof exec --out OUT` on a process that runs a trial and a capture proxy: the injected sitecustomize records
    into OUT/ext/; the capture (ext/ only, no trainer) builds into a bundle whose tool table has the phase rows, whose
    rollout has the model calls as requests; `agprof sandbox OUT` prints the trial's timeline."""
    out = tmp_path / "out"
    env = {k: v for k, v in os.environ.items() if k != "AGPROF_SANDBOX_STACKS"} | {"PYTHONPATH": SRC}
    cmd = [sys.executable, "-m", "trl_asyncgrpo_profile.cli", "exec", "--out", str(out), "--", sys.executable, "sbx_driver.py", str(tmp_path)]
    p = subprocess.run(cmd, cwd=HERE, env=env, capture_output=True, text=True, timeout=300)
    assert p.returncode == 0, p.stderr[-3000:]
    assert "rewards {'reward': 1.0}" in p.stdout
    files = os.listdir(out / "ext")
    assert len([f for f in files if f.startswith(f"envsrv-{socket.gethostname()}-") and f.endswith(".jsonl")]) == 1, files  # the host in the name
    path, manifest, _ = bundle.build_bundle(str(out), str(tmp_path / "out.agprof"))
    e = entries(path)
    t = e["extra/tools.json"]
    names = {t["names"][i] for i in t["name"]}
    assert {"start", "stop", "exec solve.sh", "upload_dir", "download_dir"} <= names
    phases = {a.get("phase") for a in t["attrs"]}
    assert {"start", "agent", "download", "grade", "teardown"} <= phases  # the oracle has no setup execs
    ro = e["extra/rollouts.json"]
    assert ro["n_req"] == [2] and ro["sb"] == [[0]] and ro["sb_s"][0]["agent"] > 0 and ro["join"] == [None]
    sb = e["extra/sandboxes.json"]
    assert sb["level"] == ["no-cgroup"] and sb["backend"] == ["local-box"]  # the in-box kit is in, the box has no cgroup of its own
    summ = manifest["meta"]["summary"]["sandbox"]
    assert summ["trials"] == 1 and summ["model_calls"] == 2 and summ["model_calls_unattributed"] == 0
    assert summ["stacks_every"] == 0 and summ["stacks"] is None  # AGPROF_SANDBOX_STACKS unset: off, and the bundle says so
    assert manifest["capture"]["build_problems"] == {}
    p = subprocess.run([sys.executable, "-m", "trl_asyncgrpo_profile.cli", "sandbox", str(out)], env=env, capture_output=True, text=True)
    print(p.stdout)
    assert p.returncode == 0 and "model call" in p.stdout and "exec solve.sh [sb 0]" in p.stdout and "rc=0" in p.stdout
    assert "level no-cgroup" in p.stdout


def test_a_server_log_cut_mid_line_builds(tmp_path):
    """The OpenEnv server died mid-write: the cut line is skipped, the sandbox it opened is shown as still open."""
    os.makedirs(tmp_path / "cap" / "ext")
    T = 1_800_000_000.0
    recs = [{"k": "pid", "pid": 1, "ppid": 0},
            {"k": "trial", "trial": "aaaa0001", "task": "t", "agent": "oracle", "keys": ["c0ffee00"], "ro": None, "t": T},
            {"k": "sbx0", "sb": 0, "trial": "aaaa0001", "role": "env", "backend": "singularity", "image": None, "t": T},
            {"k": "tev", "ev": "environment-start", "t": T + 0.1, "ro": "aaaa0001"},
            {"k": "tool", "name": "start", "tq": T + 0.1, "t0": T + 0.2, "t1": T + 2.0, "ok": True, "ro": "aaaa0001",
             "a": {"src": "sandbox", "phase": "start", "sb": 0}},
            {"k": "preq", "cap": "c0ffee00", "t0": T + 3, "t1": T + 4, "p": 5, "c": 6, "st": 200}]  # fmt: skip
    text = "\n".join(json.dumps(r) for r in recs) + '\n{"k": "tool", "name": "exec ba'
    (tmp_path / "cap" / "ext" / "envsrv-1.jsonl").write_text(text)
    path, manifest, _ = bundle.build_bundle(str(tmp_path / "cap"), str(tmp_path / "cap.agprof"))
    e = entries(path)
    assert e["extra/sandboxes.json"]["level"] == ["open"] and e["extra/sandboxes.json"]["alive_at_end"] == [True]
    assert e["extra/sandboxes.json"]["start_wait"] == [0.1]
    assert e["extra/rollouts.json"]["n_req"] == [1]
    out, ok = timeline_text(str(tmp_path / "cap"))
    assert ok and "level open" in out and "start [sb 0]" in out
