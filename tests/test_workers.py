"""
Session worker processes (capture/workers.py), with the real sidecar: two spawned processes of the rollout child each
burn a core; each gets the capture from the environment the rollout child exported, the sidecar finds both through
their pid files, and the bundle sums the rollout side's CPU over them (above 100% of one core).

    sbatch -p <cpu partition> tests/unit.sbatch
"""

import json
import multiprocessing
import os
import subprocess
import sys
import time

import pytest

from trl_asyncgrpo_profile.build import bundle
from trl_asyncgrpo_profile.capture import workers
from trl_asyncgrpo_profile.capture.spanlog import SpanLog


def burn(seconds):
    end = time.time() + seconds
    while time.time() < end:
        pass


def test_two_busy_session_workers_add_up_to_more_than_one_core(tmp_path, monkeypatch):
    pytest.importorskip("psutil")
    out = str(tmp_path / "cap")
    rollout = SpanLog(out, "rollout")  # the rollout child: this process
    monkeypatch.setenv("PYTHONPATH", os.environ.get("PYTHONPATH", ""))
    monkeypatch.delenv(workers.ENV, raising=False)
    workers.export(out)
    side = subprocess.Popen([sys.executable, "-m", "trl_asyncgrpo_profile.capture.sidecar", "--out", out, "--parent", str(os.getpid())],
                            stdout=open(os.path.join(out, "sidecar.log"), "w"), stderr=subprocess.STDOUT)  # fmt: skip
    t0 = time.time()
    ctx = multiprocessing.get_context("spawn")
    procs = [ctx.Process(target=burn, args=(6.0,)) for _ in range(2)]
    for p in procs:
        p.start()
    for p in procs:
        p.join(60)
    t1 = time.time()
    open(os.path.join(out, "stop"), "w").close()
    side.wait(60)
    rollout.rec("rollout", id=0, g=0, t0=t0, t1=t1, reqs=[], ok=True)
    rollout.close()
    trainer = SpanLog(out, "trainer_r0")
    trainer.span("step", t0, t1, step=1)
    trainer.close()

    assert [p.exitcode for p in procs] == [0, 0]
    pids = {int(open(os.path.join(out, f"rollout_w{k}.pid")).read()) for k in (0, 1)}
    assert pids == {p.pid for p in procs} and all(os.path.exists(os.path.join(out, f"rollout_w{k}.done")) for k in (0, 1))
    roles = {json.loads(line)["role"] for line in open(os.path.join(out, "processes.jsonl"))}
    assert {"rollout", "rollout_w0", "rollout_w1"} <= roles

    _, manifest, _ = bundle.build_bundle(out, str(tmp_path / "cap.agprof"))
    meta = manifest["meta"]
    cpu = meta["summary"]["rollout_cpu_pct"]  # % of one core
    assert cpu["peak"] > 150 and set(cpu["by_process_mean"]) == {"rollout", "rollout_w0", "rollout_w1"}, cpu
    assert manifest["summary"]["rollout_cpu_cores_peak"] > 1.5
    kind = {p["id"]: p["role"] for p in meta["processes"]}
    assert kind["rollout_w0"] == kind["rollout_w1"] == "rollout"  # grouped under the rollout worker in the viewer
