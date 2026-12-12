"""
The sandbox layer on a harness that drives HF Sandboxes itself (a loop-owning agent that TRL runs in a thread call): real
huggingface_hub 2.5.0 `Sandbox` objects and a real OpenAI client, run in an executor thread as TRL runs a session.
Stand-ins only for the remote services (tests/sbx_hf_standin.py: the Jobs API, the in-job server, the engine).

    sbatch -p <cpu partition> tests/sandbox.sbatch
"""

import asyncio
import contextvars
import json
import os
import time
import zipfile

import pytest

import sbx_hf_standin


URL = sbx_hf_standin.start()
os.environ["HF_ENDPOINT"] = URL  # read when huggingface_hub is imported
os.environ["HF_TOKEN"] = "hf_standin_token"
pytest.importorskip("huggingface_hub._sandbox")

from huggingface_hub import Sandbox, SandboxPool  # noqa: E402

from trl_asyncgrpo_profile import bundlefile  # noqa: E402
from trl_asyncgrpo_profile.build import bundle  # noqa: E402
from trl_asyncgrpo_profile.capture import auto, sandbox, tools, workers  # noqa: E402
from trl_asyncgrpo_profile.capture.spanlog import SpanLog  # noqa: E402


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


def test_a_bash_c_command_is_named_after_its_script():
    cmd = ["bash", "-c", "exec >/tmp/out-x 2>&1\ncd /testbed && grep -rn foo ."]
    assert sandbox._cmd_program(cmd) == "grep"
    assert sandbox._cmd_program(["bash", "-c", "exec >/tmp/out-x 2>&1\nhead -n 5 x"]) == "head"  # a newline ends the redirect line
    assert sandbox._cmd_program(["git", "status"]) == "git"
    assert sandbox._cmd_program("cd /app && pytest -x") == "pytest"


def rollout(work):
    """One session as the harness runs it: create, set up, the agent (a model call, two commands, the model call that
    ends it, sent by an async client), the verifier after the agent's last model call, kill."""
    import openai

    sbx = Sandbox.create(image="python:3.12")
    sbx.run(["bash", "-c", f"exec >{work}/o 2>&1\ncd {work} && git --version"], check=False)
    sbx.files.read(f"{work}/o")
    client = openai.OpenAI(base_url=f"{URL}/v1", api_key="trl")
    client.chat.completions.create(model="m", messages=[{"role": "user", "content": "hi"}])
    sbx.run(["bash", "-c", f"cd {work} && ls"], check=False)
    sbx.run(["bash", "-c", "sleep 0.2; exit 3"], check=False)
    aclient = openai.AsyncOpenAI(base_url=f"{URL}/v1", api_key="trl")  # an async client counts the same
    asyncio.run(aclient.chat.completions.create(model="m", messages=[{"role": "user", "content": "done?"}]))
    sbx.run(["bash", "-c", f"cd {work} && python3 -c 'print(1)'"], check=False)  # the verifier
    sbx.kill()


def test_a_rollout_that_drives_hf_sandboxes_itself(cap, tmp_path):
    work = tmp_path / "w"
    work.mkdir()

    async def main():
        tools.rollout_of.set(5)
        t0 = time.time()
        await asyncio.get_running_loop().run_in_executor(None, rollout, str(work))
        cap.rec("rollout", id=5, g=0, t0=t0, t1=time.time(), reqs=[], ok=True)  # what the rollout loop's hook writes

    t0 = time.time()
    asyncio.run(main())
    cap.flush()
    recs = records(cap.out)
    trials = [r for r in recs if r["k"] == "trial"]
    assert len(trials) == 1 and trials[0]["agent"] == "hf-direct" and trials[0]["ro"] == 5
    th, key = trials[0]["trial"], trials[0]["keys"][0]
    assert len([r for r in recs if r["k"] == "sbx0"]) == 1 and [r["ok"] for r in recs if r["k"] == "sbx"] == [True]
    calls = [(r["name"], r["a"]["phase"], r["a"].get("rc"), r["ro"]) for r in recs if r["k"] == "tool" and r["a"].get("src") == "sandbox"]
    assert calls == [("start", "start", None, 5), ("exec git", "setup", 0, 5), ("download_file", "setup", None, 5),
                     ("exec ls", "agent", 0, 5), ("exec sleep", "agent", 3, 5), ("exec python3", "agent", 0, 5),
                     ("stop", "teardown", None, 5)]  # fmt: skip
    assert all("in_ms" in r["a"] for r in recs if r["k"] == "tool" and r["name"].startswith("exec "))
    # the executor thread call is the rollout's counted time; the sandbox calls inside it are its details
    assert all(r["a"].get("nested") for r in recs if r["k"] == "tool" and r["a"].get("src") == "sandbox")
    assert "thread" in {r["a"]["src"] for r in recs if r["k"] == "tool" and not r["a"].get("nested")}
    preq = [r for r in recs if r["k"] == "preq"]
    assert len(preq) == 2 and {p["cap"] for p in preq} == {key} and preq[0]["p"] == 11 and preq[0]["c"] == 3 and preq[0]["st"] == 200
    assert [r["ev"] for r in recs if r["k"] == "tev" and r["ro"] == th] == ["environment-start", "agent-start"]
    assert sbx_hf_standin.CANCELLED  # the sandbox's job was cancelled for real

    # the trainer's rank 0 waited for this rollout through one step (what its hooks write)
    trainer = SpanLog(cap.out, "trainer_r0")
    t1 = time.time()
    trainer.span("fetch", t0, t1, step=1)
    trainer.span("step", t0, t1 + 0.1, step=1)
    trainer.close()
    path, manifest, _ = bundle.build_bundle(cap.out, str(tmp_path / "cap.agprof"))
    e = entries(path)
    sb = e["extra/sandboxes.json"]
    assert sb["backend"] == ["hf-sandbox"] and sb["level"] == ["host"] and sb["ro"] == [5]
    t = e["extra/tools.json"]
    by_name = {}
    for i, n in enumerate(t["name"]):
        by_name.setdefault(t["names"][n], []).append(t["attrs"][t["attr"][i] - 1].get("phase"))
    # no verification event: after the last model call, it may be the agent's or the verifier's
    assert by_name["exec python3"] == ["after"]
    assert by_name["exec ls"] == ["agent"] and by_name["exec git"] == ["setup"]
    ro = e["extra/rollouts.json"]
    i = ro["id"].index(5)
    assert ro["sb"][i] == sb["sb"] and ro["join"][i] == "same process" and ro["sb_s"][i]["after"] > 0 and "grade" not in ro["sb_s"][i]
    split = ro["agent_split"][i]
    assert split["calls"] == 2 and split["n_tools"] == 2 and split["tools"] > 0
    summ = manifest["meta"]["summary"]["sandbox"]
    assert summ["model_calls"] == 2 and summ["model_calls_unattributed"] == 0
    assert manifest["capture"]["build_problems"] == {}


def test_an_openenv_session_splits_agent_and_verifier_at_verify(cap, tmp_path):
    """An OpenEnv session driven as TRL's harness drives it (`wait_for_completion`, then `verify`, in a thread call):
    the agent's one model call asks for a tool whose exec runs long after it, then `verify` runs its own exec. The long
    exec is the agent's, the verifier's exec is `grade`."""
    import openai

    harness = pytest.importorskip("openenv.core.harness")
    ResourceSession, VerifyResult = harness.ResourceSession, harness.VerifyResult

    class Session(ResourceSession):  # defined once the capture is on, as a harness module imported by the rollout child
        def __init__(self):
            self.sbx = Sandbox.create(image="python:3.12")

        def initial_messages(self):
            return []

        def list_tools(self):
            return []

        def call_tool(self, name, arguments):
            raise NotImplementedError

        def wait_for_completion(self, timeout_s=None):
            client = openai.OpenAI(base_url=f"{URL}/v1", api_key="trl")
            client.chat.completions.create(model="m", messages=[{"role": "user", "content": "hi"}])
            self.sbx.run(["bash", "-c", "sleep 0.5"], check=False)  # the tool call the model asked for
            return 0

        def verify(self, transcript, final_state=None):
            self.sbx.run(["bash", "-c", "pytest -q"], check=False)
            return VerifyResult(env_reward=1.0)

        def close(self):
            self.sbx.kill()

    def run_session():
        session = Session()
        session.wait_for_completion()
        session.verify([])
        session.close()

    async def main():
        tools.rollout_of.set(3)
        await asyncio.get_running_loop().run_in_executor(None, run_session)
        cap.rec("rollout", id=3, g=0, t0=t0, t1=time.time(), reqs=[], ok=True)

    t0 = time.time()
    asyncio.run(main())
    cap.flush()
    recs = records(cap.out)
    th = next(r["trial"] for r in recs if r["k"] == "trial")
    assert [r["ev"] for r in recs if r["k"] == "tev" and r["ro"] == th] == ["environment-start", "agent-start", "agent-end", "verification-start",
                                                                            "verification-end"]  # fmt: skip
    trainer = SpanLog(cap.out, "trainer_r0")
    trainer.span("step", t0, time.time(), step=1)
    trainer.close()
    path, _, _ = bundle.build_bundle(cap.out, str(tmp_path / "cap.agprof"))
    e = entries(path)
    t = e["extra/tools.json"]
    phase = {t["names"][n]: t["attrs"][t["attr"][i] - 1].get("phase") for i, n in enumerate(t["name"]) if t["names"][n].startswith("exec ")}
    assert phase == {"exec sleep": "agent", "exec pytest": "grade"}
    ro = e["extra/rollouts.json"]
    i = ro["id"].index(3)
    assert ro["sb_s"][i]["agent"] >= 0.5 and ro["sb_s"][i]["grade"] > 0
    assert ro["agent_split"][i]["n_tools"] == 1 and ro["agent_split"][i]["tools"] >= 0.5  # the exec after its only model call


def test_a_thread_reused_without_a_fresh_context_starts_a_new_trial(cap, tmp_path):
    """Two rollouts one after the other in the same context with no TRL rollout id (a thread reused without a fresh
    context): the second gets its own trial once the first one's sandbox is gone."""
    work = tmp_path / "w"
    work.mkdir()
    ctx = contextvars.Context()
    ctx.run(rollout, str(work))
    ctx.run(rollout, str(work))
    cap.flush()
    recs = records(cap.out)
    trials = [r["trial"] for r in recs if r["k"] == "trial"]
    assert len(set(trials)) == 2
    assert [r["trial"] for r in recs if r["k"] == "sbx0"] == trials


def test_a_retried_create_stays_in_its_rollout(cap, tmp_path):
    """A create that fails and is retried is one rollout: one trial, the failed start recorded with its error."""

    def retried():
        tools.rollout_of.set(9)
        with pytest.raises(ValueError):
            Sandbox.create(image="python:3.12", labels={"hf-sandbox": "x"})  # a reserved label: refused by the hub
        Sandbox.create(image="python:3.12").kill()

    contextvars.Context().run(retried)
    cap.flush()
    recs = records(cap.out)
    assert [r["ro"] for r in recs if r["k"] == "trial"] == [9]
    starts = [r for r in recs if r["k"] == "tool" and r["name"] == "start"]
    assert [r["a"].get("error") for r in starts] == ["ValueError", None]
    assert [r["ok"] for r in recs if r["k"] == "sbx"] == [False, True]


def test_an_async_harness_and_a_pooled_sandbox(cap, tmp_path, monkeypatch):
    """An async rollout reaches the sync Sandbox through `asyncio.to_thread` (a copied context each time) and calls the
    model with an async client: the trial is the TRL rollout's, so every call finds it. Its sandbox comes from a pool,
    a streamed model call is left out, and `run(check=True)` keeps the exit code it raised with."""
    import openai

    monkeypatch.setenv("HF_HOME", str(tmp_path / "hf"))  # the pool's host cache
    pool = SandboxPool(image="python:3.12", warm_up=1)  # boots one host job

    async def rollout():
        tools.rollout_of.set(7)
        sbx = await asyncio.to_thread(pool.create)
        await asyncio.to_thread(sbx.run, ["bash", "-c", "true"], check=False)
        client = openai.AsyncOpenAI(base_url=f"{URL}/v1", api_key="trl")
        await client.chat.completions.create(model="m", messages=[{"role": "user", "content": "hi"}])
        with pytest.raises(Exception):
            await asyncio.to_thread(sbx.run, ["bash", "-c", "exit 4"])
        await client.chat.completions.create(model="m", messages=[{"role": "user", "content": "x"}], stream=True)
        await asyncio.to_thread(sbx.files.exists, "/tmp")
        await asyncio.to_thread(sbx.kill)

    asyncio.run(rollout())
    cap.flush()
    recs = records(cap.out)
    trials = [r for r in recs if r["k"] == "trial"]
    assert [r["ro"] for r in trials] == [7]
    calls = [(r["name"], r["a"]["phase"], r["a"].get("rc")) for r in recs if r["k"] == "tool" and r["a"].get("src") == "sandbox"]
    assert calls == [("start", "start", None), ("exec true", "setup", 0), ("exec exit", "agent", 4), ("files exists", "agent", None),
                     ("stop", "teardown", None)]  # fmt: skip
    assert len([r for r in recs if r["k"] == "preq" and r["cap"] == trials[0]["keys"][0]]) == 1  # the streamed one is not


def blocking_sleep():
    time.sleep(0.5)


@pytest.mark.parametrize("runner", ["asyncio", "uvloop"])
def test_a_harness_loop_gets_a_heartbeat_with_no_hooked_call(cap, runner):
    """A harness loop that makes no sandbox or model call itself (the MiMo example runs them in worker threads) still
    gets a heartbeat: every loop the rollout process runs starts one, so a callback that blocks it is a `stall`."""

    async def main():
        await asyncio.sleep(0.6)  # past SPY_GAP_S
        blocking_sleep()
        await asyncio.sleep(0.5)  # the watchdog writes its record after the heartbeat's late wake-up

    if runner == "uvloop":
        pytest.importorskip("uvloop").run(main())
    else:
        asyncio.run(main())
    cap.flush()
    recs = records(cap.out)
    assert len([r for r in recs if r["k"] == "lag" and r["t1"] - r["t0"] > 0.4]) == 1
    stalls = [r for r in recs if r["k"] == "stall"]
    assert any(any("blocking_sleep" in s[0] for s in r["stacks"]) for r in stalls), stalls


@pytest.mark.parametrize("first", ["sandbox", "model"])
def test_a_harness_loop_with_hooked_calls_has_one_heartbeat(cap, tmp_path, first):
    """Sandbox and model calls on the harness loop add no second heartbeat, and a callback that blocks the loop is
    written as a `stall` with its stack."""
    import openai

    async def main():
        if first == "sandbox":
            sbx = Sandbox.create(image="python:3.12")  # sync, on the loop
        client = openai.AsyncOpenAI(base_url=f"{URL}/v1", api_key="trl")
        await client.chat.completions.create(model="m", messages=[{"role": "user", "content": "hi"}])
        await asyncio.sleep(0.6)  # past SPY_GAP_S
        blocking_sleep()
        await asyncio.sleep(0.5)  # the watchdog writes its record after the heartbeat's late wake-up
        if first == "sandbox":
            sbx.kill()

    asyncio.run(main())
    cap.flush()
    recs = records(cap.out)
    assert len([r for r in recs if r["k"] == "lag" and r["t1"] - r["t0"] > 0.4]) == 1  # one heartbeat on the loop
    stalls = [r for r in recs if r["k"] == "stall"]
    assert any(any("blocking_sleep" in s[0] for s in r["stacks"]) for r in stalls), stalls


@pytest.mark.parametrize("where", ["thread", "process"])
def test_sessions_in_worker_processes_join_their_rollouts_as_in_threads(cap, tmp_path, monkeypatch, where):
    """TRL's OpenEnv harness with `session_processes`: two rollouts each run an OpenEnv session (an HF Sandbox, a model
    call, a tool exec, `verify`) in a spawned session worker process, dispatched over queues with no rollout context.
    The worker gets the capture from the environment the rollout child exported, writes its own log next to the
    rollout child's, and the bundle joins every sandbox, model call and phase to its rollout through the episode id,
    with the same tables as when the sessions run in the rollout child's threads."""
    import multiprocessing

    pytest.importorskip("openenv.core.harness")
    import sbx_worker

    t0 = time.time()
    if where == "thread":

        async def one(ro):
            tools.rollout_of.set(ro)
            t = time.time()
            rid, pid = await asyncio.get_running_loop().run_in_executor(None, sbx_worker.run_session, URL)
            cap.rec("rollout", id=ro, g=0, t0=t, t1=time.time(), reqs=[], ok=True, rid=rid)
            return pid

        async def main():
            return await asyncio.gather(*(asyncio.create_task(one(ro)) for ro in (5, 6)))

        pids = asyncio.run(main())
    else:
        monkeypatch.setenv("PYTHONPATH", os.environ.get("PYTHONPATH", ""))
        monkeypatch.delenv(workers.ENV, raising=False)
        workers.export(cap.out)  # what the rollout loop's hook does before the loop starts its session processes
        ctx = multiprocessing.get_context("spawn")
        tasks, results = ctx.Queue(), ctx.Queue()
        proc = ctx.Process(target=sbx_worker.serve, args=(tasks, results), daemon=True)
        proc.start()
        for task_id in (5, 6):
            tasks.put((task_id, URL))
        pids = []
        for _ in range(2):
            ro, rid, pid = results.get(timeout=120)
            cap.rec("rollout", id=ro, g=0, t0=t0, t1=time.time(), reqs=[], ok=True, rid=rid)  # what the loop's hook writes
            pids.append(pid)
        tasks.put(None)
        proc.join(60)
        assert proc.exitcode == 0
    cap.flush()
    lanes = sorted(f[:-6] for f in os.listdir(cap.out) if f.endswith(".jsonl"))
    if where == "process":
        assert set(pids) == {proc.pid} and lanes == ["rollout", "rollout_w0"]
        assert int(open(os.path.join(cap.out, "rollout_w0.pid")).read()) == proc.pid  # the sidecar's role for it
        assert os.path.exists(os.path.join(cap.out, "rollout_w0.done"))  # closed on exit
        own = [json.loads(line) for line in open(os.path.join(cap.out, "rollout.jsonl"))]
        assert not [r for r in own if r["k"] in ("sbx0", "trial", "preq", "tev")]  # the rollout child's log is its own
    else:
        assert set(pids) == {os.getpid()} and lanes == ["rollout"]
    recs = records(cap.out)
    trials = [r for r in recs if r["k"] == "trial"]
    assert len(trials) == 2
    for tr in trials:
        th = tr["trial"]
        assert [r["ev"] for r in recs if r["k"] == "tev" and r["ro"] == th] == ["environment-start", "agent-start", "agent-end",
                                                                                "verification-start", "verification-end"]  # fmt: skip
        calls = [r for r in recs if r["k"] == "tool" and r["a"].get("src") == "sandbox" and r["ro"] == tr["ro"]]
        assert [c["name"] for c in calls] == ["start", "exec sleep", "exec pytest", "stop"]
        assert [p["ro"] for p in recs if p["k"] == "preq" and p["cap"] == tr["keys"][0]] == [tr["ro"]]

    trainer = SpanLog(cap.out, "trainer_r0")
    trainer.span("step", t0, time.time(), step=1)
    trainer.close()
    path, manifest, _ = bundle.build_bundle(cap.out, str(tmp_path / "cap.agprof"))
    e = entries(path)
    sb = e["extra/sandboxes.json"]
    assert sorted(sb["ro"]) == [5, 6] and sb["backend"] == ["hf-sandbox"] * 2 and sorted(sb["sb"]) == [0, 1]
    t = e["extra/tools.json"]
    a = [t["attrs"][j - 1] if j else {} for j in t["attr"]]
    rows = sorted((t["names"][n], a[i].get("phase"), t["ro"][i]) for i, n in enumerate(t["name"]) if a[i].get("src") == "sandbox")
    assert rows == sorted((name, phase, ro) for ro in (5, 6) for name, phase in
                          (("start", "start"), ("exec sleep", "agent"), ("exec pytest", "grade"), ("stop", "teardown")))  # fmt: skip
    ro = e["extra/rollouts.json"]
    assert sorted(ro["id"]) == [5, 6]  # no rollout row made up for an unclaimed trial
    for r in (5, 6):
        i = ro["id"].index(r)
        assert ro["join"][i] == "same process" and ro["sb"][i] == [sb["sb"][sb["ro"].index(r)]]
        assert ro["sb_s"][i]["agent"] >= 0.5 and ro["sb_s"][i]["grade"] > 0
        assert ro["agent_split"][i]["calls"] == 1 and ro["agent_split"][i]["n_tools"] == 1
    summ = manifest["meta"]["summary"]["sandbox"]
    assert summ["model_calls"] == 2 and summ["model_calls_unattributed"] == 0
    assert manifest["capture"]["build_problems"] == {}
