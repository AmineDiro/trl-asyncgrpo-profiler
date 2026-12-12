"""
The builder, the capture directory and the loop-class probe on small capture directories written by the tests: no GPU,
no TRL, no server. Needs numpy (the bundle writer).

    uv run --no-project --with pytest --with numpy pytest -q tests/test_build.py      (or: sbatch tests/unit.sbatch)
"""

import collections
import dataclasses
import gzip
import json
import multiprocessing
import os
import queue
import threading
import time
import zipfile

import pytest

from trl_asyncgrpo_profile import bundlefile
from trl_asyncgrpo_profile.build import bundle
from trl_asyncgrpo_profile.build.legacy import BuildError, build_run, public_config
from trl_asyncgrpo_profile.bundlefile import check_bundle
from trl_asyncgrpo_profile.capture.compat import LOOP_METHODS
from trl_asyncgrpo_profile.capture.loop_hooks import profiled_class
from trl_asyncgrpo_profile.capture.spanlog import SpanLog, claim_dir


T = 1_800_000_000.0


def write_capture(path, steps=3, extra_rollout=()):
    """A capture directory with what trainer rank 0 writes for `steps` steps: one whole `sync` span at the start of
    training and, for every step, the spans of the step and the parts of its weight sync."""
    os.makedirs(path, exist_ok=True)
    recs = [{"k": "pid", "pid": 1, "ppid": 0}, {"k": "span", "lane": "trainer_r0", "name": "sync", "t0": T, "t1": T + 0.5, "step": 0, "attrs": None}]
    for s in range(1, steps + 1):
        a = T + s * 10
        for name, t0, t1 in (("fetch", a, a + 1), ("forward", a + 1, a + 3), ("backward", a + 3, a + 6), ("optimizer", a + 6, a + 6.5),
                             ("sync_pause", a + 6.5, a + 7), ("sync_transfer", a + 7, a + 8), ("sync_resume", a + 8, a + 8.2),
                             ("step", a, a + 9)):  # fmt: skip
            recs.append({"k": "span", "lane": "trainer_r0", "name": name, "t0": t0, "t1": t1, "step": s, "attrs": None})
    recs.append({"k": "overhead", "cost_s": 0.01, "records": len(recs), "hook_errors": 0})
    with open(os.path.join(path, "trainer_r0.jsonl"), "w") as f:
        f.write("\n".join(json.dumps(r) for r in recs) + "\n")
    if extra_rollout:
        with open(os.path.join(path, "rollout.jsonl"), "w") as f:
            f.write("\n".join(json.dumps(r) for r in extra_rollout) + "\n")
    return str(path)


def entries(path):
    """Every JSON entry of a bundle, parsed: fails if one is not valid JSON."""
    with zipfile.ZipFile(path) as z:
        e = {n: json.loads(z.read(n)) for n in z.namelist() if n.endswith(".json")}
        e.update({f"extra/{k}.json": bundlefile.load_extra(z, ex) for k, ex in e["manifest.json"]["extras"].items()})  # whatever layout write_extra chose
        return e


def test_every_weight_sync_gets_a_whole_span(tmp_path):
    run, _ = build_run(write_capture(tmp_path / "run"), "run")
    syncs = [s for s in run["spans"] if s["name"] == "sync"]
    assert [s["step"] for s in syncs] == [0, 1, 2, 3]
    assert [round(s["t1"] - s["t0"], 1) for s in syncs] == [0.5, 1.7, 1.7, 1.7]  # pause start to resume end
    assert [bool((s.get("attrs") or {}).get("derived")) for s in syncs] == [False, True, True, True]
    assert run["build_problems"] == {}


def test_a_capture_with_no_rank_0_span_is_a_clear_error(tmp_path):
    os.makedirs(tmp_path / "empty")
    (tmp_path / "empty" / "trainer_r0.jsonl").write_text(json.dumps({"k": "pid", "pid": 1, "ppid": 0}) + "\n")
    with pytest.raises(BuildError, match="no span from trainer rank 0"):
        build_run(str(tmp_path / "empty"), "empty")


def test_a_broken_section_does_not_lose_the_bundle(tmp_path):
    raw = write_capture(tmp_path / "run", extra_rollout=[{"k": "tool", "name": "t", "tq": T + 11}])  # a tool record cut short
    with gzip.open(os.path.join(raw, "torch_trace_r0.json.gz"), "wt") as f:
        f.write('{"traceEvents": [{"ph": "X", "name": "aten::add", "ts": 1')  # truncated trace
    with open(os.path.join(raw, "flame_trainer_r0.txt"), "w") as f:
        f.write("main;step not-a-number\n")
    path, manifest, _ = bundle.build_bundle(raw, str(tmp_path / "run.agprof"))
    problems = manifest["capture"]["build_problems"]
    assert set(problems) == {"kernels", "flames", "tools"}, problems
    assert manifest["summary"]["steps"] == 3
    problems, notes = check_bundle(path)  # the bundle is usable; `agprof check` names the missing parts
    assert problems == [] and sum("failed to build" in n for n in notes) == 3, (problems, notes)
    assert "extra/build_problems.json" not in entries(path)
    assert len(entries(path)) >= 3


def test_bundle_text_is_scrubbed_by_value_and_stays_valid_json(tmp_path):
    user = os.environ["USER"]  # read once, when the builder is imported
    assert bundle.scrub("samples_min") == "samples_min" and bundle.scrub("the same sample") == "the same sample"
    assert bundle.scrub("/home/sam/db/x.sqlite") == "<path>" and bundle.scrub(f"hub://datasets/{user}/x") == "hub://datasets/user/x"
    assert bundle.scrub("file:///home/sam/x.db") == "file://<path>" and bundle.scrub("sqlite:////data/sam/x.db") == "sqlite:///<path>"
    assert bundle.scrub("http://localhost:8000/data/items") == "http://localhost:8000/data/items"
    assert bundle.scrub("POST /v1/completions on ip-10-1-2-3") == "POST /v1/completions on node"
    nasty = 'SELECT "/scratch/sam/a\\" FROM t; -- /fsx/sam/db'
    cleaned = bundle.clean({"samples_min": 3.5, "q": nasty, "nan": float("nan"), "rows": [nasty]})
    assert cleaned == {"samples_min": 3.5, "q": 'SELECT "<path>" FROM t; -- <path>', "nan": None, "rows": ['SELECT "<path>" FROM t; -- <path>']}

    tool = {"k": "tool", "name": "execute_sql", "tq": T + 11, "t0": T + 11.5, "t1": T + 12, "ok": True, "ro": 0, "g": 0, "turn": 1,
            "a": {"q": nasty, "samples_min": 1}}  # fmt: skip
    rollout = {"k": "rollout", "id": 0, "g": 0, "t0": T + 10, "t1": T + 13, "reqs": [], "ok": True}
    raw = write_capture(tmp_path / "run", extra_rollout=[tool, rollout])
    with open(os.path.join(raw, "vllm_args.txt"), "w") as f:
        f.write("vllm serve some/model --port 8000 --return-tokens-as-token-ids --enable-prefix-caching --max-num-batched-tokens 8192 "
                "--tokenizer-mode auto --api-key s3cr3t s3cr3t-two --hf-token=hf_abc --dtype bfloat16")
    with open(os.path.join(raw, "capture.json"), "w") as f:
        json.dump({"model": "some/model", "dataset": None, "hooks": {}, "config_non_default": {
            "learning_rate": 1e-5, "optim": "adamw_torch", "hub_token": "hf_abc", "run_name": "sam-run", "logging_dir": "/fsx/sam/logs",
            "trackio_space_id": "sam/space", "vllm_server_base_url": "http://ip-10-1-2-3:8000", "bf16": True,
            "model_init_kwargs": {"dtype": "bfloat16", "cache_dir": "/fsx/sam/hub"}}}, f)  # fmt: skip
    path, manifest, _ = bundle.build_bundle(raw, str(tmp_path / "run.agprof"))
    files = entries(path)  # every entry parses
    text = json.dumps(files)
    for secret in ("s3cr3t", "hf_abc", "sam-run", "sam/space", "/fsx/", "/scratch/", "ip-10-1-2-3"):
        assert secret not in text, secret
    config = manifest["meta"]["config"]
    assert config["learning_rate"] == 1e-5 and config["optim"] == "adamw_torch" and config["bf16"] is True
    assert config["model_init_kwargs"] == {"dtype": "bfloat16"}
    assert config["vllm_serve"] == ("vllm serve some/model --return-tokens-as-token-ids --enable-prefix-caching --max-num-batched-tokens 8192 "
                                    "--tokenizer-mode auto --api-key <redacted> --hf-token <redacted> --dtype bfloat16")
    assert files["extra/tools.json"]["attrs"] == [{"q": 'SELECT "<path>" FROM t; -- <path>', "samples_min": 1}]
    assert manifest["meta"]["model"] == "some/model" and manifest["meta"]["dataset"] is None  # no made-up defaults


def test_public_config_keeps_numbers_and_listed_text_only():
    assert public_config({"a": 1, "b": "x", "optim": "adamw", "report_to": ["trackio"], "tags": ["me"], "d": {"dtype": "bf16", "p": "/x"}, "n": None}) == {
        "a": 1, "optim": "adamw", "report_to": ["trackio"], "d": {"dtype": "bf16"}, "n": None}  # fmt: skip


# -------------------------------------------------------------------------------------------- capture directory
def test_a_directory_that_holds_another_run_is_never_reused(tmp_path):
    out = str(tmp_path / "prof")
    assert claim_dir(out, "run-a") == out
    assert claim_dir(out, "run-a") == out  # the other ranks and a second look of the same run
    log = SpanLog(out, "trainer_r0")
    log.rec("span", name="step")
    log.close()
    assert claim_dir(out, "run-b") == out + ".1"  # a second run, or the same job after a requeue
    assert claim_dir(out, "run-b") == out + ".1"
    assert claim_dir(out, "run-c") == out + ".2"
    assert claim_dir(out, "run-a") == out
    assert sum(1 for _ in open(os.path.join(out, "trainer_r0.jsonl"))) == 3  # pid, span, overhead: no other run in it


def test_a_capture_made_before_run_ids_is_not_reused_and_other_files_do_not_count(tmp_path):
    old = write_capture(tmp_path / "old")
    assert claim_dir(old, "run-a") == old + ".1"
    staged = tmp_path / "staged"
    staged.mkdir()
    (staged / "vllm.log").write_text("the launcher put its server log here before training started")
    assert claim_dir(str(staged), "run-a") == str(staged)


# ------------------------------------------------------------------------------------------------ loop probe
class RenamedLoop:
    """A loop class from a TRL where `_retry` and `generate_one_turn` no longer exist under those names."""

    async def generate_one(self, prompt, tools, group_id=0, new_argument=None):
        return prompt, tools, group_id, new_argument

    async def _post(self, path, payload):
        return {}

    async def _execute_tool_calls(self, tool_calls, tool_dict):
        return []

    async def _score_group(self, group):
        return []

    def _push_metrics(self, values):
        return None


def test_loop_methods_are_probed_on_the_users_class(tmp_path):
    cls = profiled_class(RenamedLoop, None)
    assert cls.__mro__[2] is RenamedLoop and set(cls._agprof_methods) == set(LOOP_METHODS)
    assert cls._agprof_methods["retries"] == "missing: _retry"
    assert cls._agprof_methods["requests"] == "missing: generate_one_turn"
    assert all(cls._agprof_methods[k] == "ok" for k in ("requests_post", "tools", "score", "backpressure"))


@dataclasses.dataclass(frozen=True)
class LoopCfg:
    """The fields of `capture.context.CaptureConfig` the loop hooks read (that module imports torch)."""

    out: str
    auto: tuple = ()
    vllm_url: str | None = None


class LookaheadLoop:
    """The rollout worker's state after TRL's Little's-law lookahead: no `_token_allowance` or `_tokens_per_rollout`,
    the trainer's consumed tokens in an `mp.Value` and the limits from `_token_limits()`. No `_kv_cap`, to show one
    missing attribute costs its field only."""

    def __init__(self):
        ctx = multiprocessing.get_context("spawn")
        self.rollout_buffer = queue.Queue()
        for _ in range(3):
            self.rollout_buffer.put(None)
        self._groups_to_score = queue.Queue()
        self._concurrency = 5
        self._rollouts_unqueued = 2
        self._produced_tokens = 9000
        self._consumed_tokens = ctx.Value("q", 7000)
        self._step_tokens = ctx.Value("q", 4000)
        self._step_time = ctx.Value("d", 2.0)
        self._group_stats = collections.deque([(800, 3.0)], maxlen=64)
        self._model_version_value = ctx.Value("i", 4)
        self._stop_event = threading.Event()

    @property
    def model_version(self):
        return int(self._model_version_value.value)

    def _token_limits(self):
        return 6000.0, 5000.0, 100.0, 0.2  # lookahead, max_queued, tokens_per_rollout, min_gap_s


def test_gauges_are_recorded_on_the_lookahead_rollout_worker(tmp_path):
    out = str(tmp_path / "cap")
    loop = profiled_class(LookaheadLoop, LoopCfg(out=out))()
    time.sleep(1.2)
    loop._stop_event.set()
    for _ in range(40):
        if os.path.exists(os.path.join(out, "rollout.done")):
            break
        time.sleep(0.1)
    recs = [json.loads(line) for line in open(os.path.join(out, "rollout.jsonl"))]
    status = next(r["status"] for r in recs if r["k"] == "hooks")
    assert status["gauges"] == "missing: _kv_cap" and status["gauges.tokens"] == "ok"
    qs = [r for r in recs if r["k"] == "q"]
    assert len(qs) >= 2
    assert {k: v for k, v in qs[0].items() if k not in ("t", "k")} == {
        "depth": 3, "in_flight": 5, "score_q": 0, "unqueued": 2, "produced_tokens": 9000, "version": 4,
        "allowance": 13000.0, "tokens_per_rollout": 100.0, "consumed_tokens": 7000}  # fmt: skip
    assert [(r["field"], r["err"].startswith("AttributeError")) for r in recs if r["k"] == "q_err"] == [("kv_cap", True)]

    # the builder makes the queue series from these records, with the field that is missing left empty
    raw = write_gpus(write_capture(tmp_path / "run"), [("GPU-a0", [11], 40)])
    with open(os.path.join(raw, "rollout.jsonl"), "w") as f:
        f.write("\n".join(json.dumps({**r, "t": T + i / 2}) for i, r in enumerate(qs * 40)) + "\n")
    run, _ = build_run(raw, "run")
    assert run["series"]["queue"]["depth"][:3] == [3, 3, 3]
    assert run["series"]["queue"]["token_allowance_left"][:3] == [4000.0] * 3
    assert run["series"]["queue"]["kv_cap"][:3] == [None] * 3


@dataclasses.dataclass
class GateCfg:
    max_staleness: int = 8
    num_generations: int = 4


class StepTokensLoop:
    """The rollout worker after huggingface/trl#8830: no `_token_limits()`; the gate allows `max(S - 1, 1)` steps of
    the trainer's real step tokens past what it consumed, and tokens per rollout come from the finished groups."""

    def __init__(self):
        LookaheadLoop.__init__(self)
        self.config = GateCfg()

    model_version = LookaheadLoop.model_version


def test_gauges_follow_the_staleness_gate(tmp_path):
    out = str(tmp_path / "cap")
    loop = profiled_class(StepTokensLoop, LoopCfg(out=out))()
    time.sleep(1.2)
    loop._stop_event.set()
    for _ in range(40):
        if os.path.exists(os.path.join(out, "rollout.done")):
            break
        time.sleep(0.1)
    recs = [json.loads(line) for line in open(os.path.join(out, "rollout.jsonl"))]
    assert next(r["status"] for r in recs if r["k"] == "hooks")["gauges.tokens"] == "ok"
    q = next(r for r in recs if r["k"] == "q")
    # 7000 consumed + 7 * 4000; one group of 800 tokens over 4 generations; 9000 produced - 7000 consumed
    assert (q["allowance"], q["tokens_per_rollout"], q["step_tokens"], q["queued_tokens"]) == (35000, 200.0, 4000, 2000)


def test_trainer_gpu_memory_reaches_the_steps_and_the_summary(tmp_path):
    raw = write_capture(tmp_path / "run")
    with open(os.path.join(raw, "trainer_r0.jsonl"), "a") as f:
        for s, peak in ((1, 30.0), (2, 36.5), (3, 33.0)):
            f.write(json.dumps({"k": "mem", "t": T + s * 10 + 9, "step": s, "alloc_gb": 12.0, "reserved_gb": 40.0, "peak_alloc_gb": peak,
                                "peak_reserved_gb": 50.0, "retries": 0, "total_gb": 275.0}) + "\n")  # fmt: skip
    run, _ = build_run(raw, "run")
    assert [s["gpu_mem"]["trainer_r0"]["peak_alloc_gb"] for s in run["steps"]] == [30.0, 36.5, 33.0]
    assert run["meta"]["trainer_gpu_mem"] == {"peak_alloc_gb": 36.5, "peak_reserved_gb": 50.0, "total_gb": 275.0, "alloc_retries": 0}
    # a capture made before memory was recorded builds as before
    old, _ = build_run(write_capture(tmp_path / "old"), "old")
    assert old["meta"]["trainer_gpu_mem"] is None and "gpu_mem" not in old["steps"][0]


def write_gpus(raw, sidecar_gpus, ext=None):
    """The sidecar's GPUs (`sidecar_gpus`: [(uuid, pids, util)], NVML index = position, on host `node-a`), and with `ext`
    = (host, argv, [(uuid, pids, util)]) the GPU log `agprof exec --out` writes from another job. Trainer rank 0 is pid
    11, rank 1 pid 13, vLLM's engine core pid 22, all seen by the sidecar."""
    info = lambda gs: [{"nvml_index": i, "name": "NVIDIA H100 80GB HBM3", "uuid": u, "pci": f"0:{i}", "mem_total_gb": 79.6} for i, (u, _, _) in enumerate(gs)]  # noqa: E731
    sample = lambda gs: {str(i): {"util": util, "mem_util": 0, "mem_gb": 10.0, "power_w": 300.0, "sm_clock_mhz": 1980, "pids": pids} for i, (_, pids, util) in enumerate(gs)}  # noqa: E731
    with open(os.path.join(raw, "sampler_status.json"), "w") as f:
        json.dump({"host": "node-a", "gpus": info(sidecar_gpus), "fields": {}}, f)
    with open(os.path.join(raw, "processes.jsonl"), "w") as f:
        for pid, role in ((11, "trainer_r0"), (13, "trainer_r1"), (22, "vllm_engine_0")):
            f.write(json.dumps({"t": T, "pid": pid, "ppid": 1, "role": role, "cmd": ""}) + "\n")
    with open(os.path.join(raw, "telemetry.jsonl"), "w") as f:
        for k in range(80):
            f.write(json.dumps({"t": T + k / 2, "gpu": sample(sidecar_gpus), "proc": {}, "host": {}, "vllm": {}}) + "\n")
    if ext:
        host, argv, gs = ext
        os.makedirs(os.path.join(raw, "ext"), exist_ok=True)
        with open(os.path.join(raw, "ext", f"gpu-{host}-4242.jsonl"), "w") as f:
            f.write(json.dumps({"k": "gpus", "t": T, "host": host, "argv": argv, "gpus": info(gs), "fields": {}}) + "\n")
            for k in range(80):
                f.write(json.dumps({"k": "gpu", "t": T + 0.2 + k / 2, "gpu": sample(gs)}) + "\n")
    return raw


def gpu_lanes(run):
    """[(lane label, role, mean utilization)] per GPU of the bundle."""
    util = lambda g: [u for u in run["series"]["gpu"][str(g["index"])]["util"] if u is not None]  # noqa: E731
    return [(g.get("label"), g["role"], round(sum(util(g)) / len(util(g)))) for g in run["meta"]["gpus"]]


def test_gpu_0_of_two_hosts_is_two_gpus(tmp_path):
    # vLLM in a job of its own on another node: both jobs' NVML call their GPU index 0
    raw = write_gpus(write_capture(tmp_path / "run"), [("GPU-a0", [11], 40)], ("node-b", ["vllm", "serve", "Qwen/Qwen3-1.7B"], [("GPU-b0", [77], 90)]))
    run, _ = build_run(raw, "run")
    assert gpu_lanes(run) == [("trainer r0 · GPU 0 · h0", "trainer", 40), ("vLLM 0 · GPU 0 · h1", "vllm", 90)]
    assert run["meta"]["hardware"].startswith("2 nodes, 2 x NVIDIA H100")
    path, _, _ = bundle.build_bundle(raw, str(tmp_path / "run.agprof"))
    text = json.dumps(entries(path))
    assert "node-a" not in text and "node-b" not in text and "GPU-b0" not in text  # host names and UUIDs stay out


def test_two_jobs_on_one_node_are_two_gpus(tmp_path):
    # same node, one GPU per job (Slurm hides the other job's GPU from NVML): the pid names vLLM's GPU
    raw = write_gpus(write_capture(tmp_path / "run"), [("GPU-a0", [11], 40)], ("node-a", ["/venv/bin/vllm", "serve", "m"], [("GPU-a1", [22], 90)]))
    run, _ = build_run(raw, "run")
    assert gpu_lanes(run) == [("trainer r0 · GPU 0", "trainer", 40), ("vLLM 0 · GPU 0", "vllm", 90)]
    assert run["meta"]["hardware"].startswith("1 node, 2 x NVIDIA H100")


def test_a_gpu_both_jobs_see_is_one_gpu_and_one_job_looks_as_before(tmp_path):
    # no device isolation: the sidecar sees both GPUs, the vLLM job's log sees vLLM's GPU again under index 0
    raw = write_gpus(write_capture(tmp_path / "run"), [("GPU-a0", [11], 40), ("GPU-a1", [22], 90)], ("node-a", ["vllm", "serve", "m"], [("GPU-a1", [22], 90)]))
    run, _ = build_run(raw, "run")
    assert gpu_lanes(run) == [("trainer r0 · GPU 0", "trainer", 40), ("vLLM 0 · GPU 1", "vllm", 90)]
    assert run["meta"]["hardware"].startswith("1 node, 2 x NVIDIA H100")


def test_each_gpu_lane_is_labelled_with_its_own_gpu(tmp_path):
    # one job, vLLM on NVML 0 and the trainer ranks on 1 and 2: lanes sort trainers first, so the busy rank 1 on GPU 2
    # is lane 1, and its label must name GPU 2, not the lane
    raw = write_gpus(write_capture(tmp_path / "run"), [("GPU-a0", [22], 40), ("GPU-a1", [11], 5), ("GPU-a2", [13], 100)])
    run, _ = build_run(raw, "run")
    assert gpu_lanes(run) == [("trainer r0 · GPU 1", "trainer", 5), ("trainer r1 · GPU 2", "trainer", 100), ("vLLM 0 · GPU 0", "vllm", 40)]


def test_the_run_table_counts_the_weight_sync_path_the_run_took(tmp_path):
    # full weights: the trainer's wait on /pause, 0.5 s a step
    row = bundle.index_row(build_run(write_capture(tmp_path / "full", steps=6), "full")[0])
    assert (row["sync"], row["pause_max"], row["pause_wait"]) == ("full", 0.5, round(4 * 0.5 / 39, 4))
    # adapter-only LoRA: no weight transfer on rank 0, so only the whole sync is recorded (2 s a step), and it counts
    raw = tmp_path / "lora"
    os.makedirs(raw)
    recs = [{"k": "pid", "pid": 1, "ppid": 0}]
    for s in range(1, 7):
        a = T + s * 10
        for name, t0, t1 in (("fetch", a, a + 1), ("forward", a + 1, a + 3), ("backward", a + 3, a + 6), ("sync", a + 6.5, a + 8.5), ("step", a, a + 9)):
            recs.append({"k": "span", "lane": "trainer_r0", "name": name, "t0": t0, "t1": t1, "step": s, "attrs": None})
    (raw / "trainer_r0.jsonl").write_text("\n".join(json.dumps(r) for r in recs) + "\n")
    (raw / "capture.json").write_text(json.dumps({"hooks": {"sync": "ok", "sync_pause": "off: no weight transfer on this rank"}}))
    row = bundle.index_row(build_run(str(raw), "lora")[0])
    assert (row["sync"], row["pause_max"], row["pause_wait"]) == ("lora_adapter", 2.0, round(4 * 2 / 39, 4))


def test_the_run_table_counts_generated_tokens_from_vllm_when_no_model_call_was_recorded(tmp_path):
    # an agent harness whose sandboxes start in a thread pool, outside the rollout: its model calls join no trial, so the
    # rollouts carry no tokens; vLLM generates 1000 tok/s all along
    rollout = [{"k": "rollout", "id": 0, "g": 0, "t0": T + 5, "t1": T + 65, "reqs": [], "ok": True}]
    raw = write_capture(tmp_path / "run", steps=6, extra_rollout=rollout)
    with open(os.path.join(raw, "telemetry.jsonl"), "w") as f:
        for s in range(71):
            f.write(json.dumps({"t": T + s, "gpu": {}, "proc": {}, "vllm": {"0": {"num_preemptions_total": 0.0, "prompt_tokens_total": 0.0, "generation_tokens_total": 1000.0 * s}}}) + "\n")
    row = bundle.index_row(build_run(raw, "run")[0])
    assert (row["tok_s"], row["stale_tok"]) == (1000, None)


def test_view_lists_a_bundle_that_lands_after_it_started(tmp_path):
    import http.server
    import threading
    import urllib.request

    from trl_asyncgrpo_profile.cli import make_handler

    runs = tmp_path / "runs"
    os.makedirs(runs)
    first, _, _ = bundle.build_bundle(write_capture(tmp_path / "a"), str(runs / "a.agprof"))
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), make_handler([first], [str(runs)]))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{server.server_address[1]}"

    def runs_listed():
        rows = json.load(urllib.request.urlopen(f"{url}/index.json"))
        return sorted(r["file"] for r in rows)

    try:
        assert runs_listed() == ["b/0/a.agprof"]
        bundle.build_bundle(write_capture(tmp_path / "b"), str(runs / "b.agprof"))
        deadline = time.time() + 15  # the server rescans at most every 5 s
        while runs_listed() != ["b/0/a.agprof", "b/1/b.agprof"] and time.time() < deadline:
            time.sleep(0.5)
        assert runs_listed() == ["b/0/a.agprof", "b/1/b.agprof"]
        assert urllib.request.urlopen(f"{url}/b/1/b.agprof").read()[:2] == b"PK"
    finally:
        server.shutdown()


def test_split_parts_join_back():
    obj = {"t0": list(range(10)), "attrs": [{"a": i} for i in range(3)], "names": ["x"], "rate": 25, "empty": []}
    for n in (1, 2, 3, 7):
        parts = bundlefile.split_parts(obj, n)
        assert len(parts) == n and bundlefile.join_parts(parts) == obj
