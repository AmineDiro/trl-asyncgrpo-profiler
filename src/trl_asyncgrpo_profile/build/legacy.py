"""
Capture directory -> the run dict the viewer draws (spans, requests, steps, series, flames, kernels, meta) and a summary.

Ported from the prototype's `build_run_json.py` by `tools/port_builder.py`; the body is that script inside a function.
Nothing is synthesized: every number is read from the capture files, or computed from them (sums, counter deltas,
interval unions). Times are seconds relative to `meta.t0_unix`.
"""

import bisect
import collections
import gzip
import json
import math
import os
import re
import statistics
import sys

from .stalls import start_build_stalls
from .util import clean_frame, merge, quantile, subtract, union_len
from .util import jl as read_jl


# Training arguments whose text values say how the run was set up and cannot name a person, a place or a secret.
CONFIG_TEXT_KEYS = {"optim", "lr_scheduler_type", "loss_type", "save_strategy", "eval_strategy", "logging_strategy", "dtype",
                    "torch_dtype", "mixed_precision", "report_to", "importance_sampling_level"}  # fmt: skip


def public_config(cfg):
    """The part of the non-default training arguments that goes into a bundle: numbers and booleans, and text only
    under the keys in CONFIG_TEXT_KEYS. Everything else (paths, tokens, project, run and repo names, URLs) stays out."""
    out = {}
    for k, v in cfg.items():
        if isinstance(v, dict):
            v = public_config(v)
        elif isinstance(v, (list, tuple)):
            v = [x for x in v if isinstance(x, (bool, int, float)) or (isinstance(x, str) and k in CONFIG_TEXT_KEYS)]
        elif isinstance(v, str) and k not in CONFIG_TEXT_KEYS:
            continue
        if v is None or isinstance(v, (bool, int, float, str)) or v:
            out[k] = v
    return out


class BuildError(Exception):
    """The capture directory cannot be built into a bundle; the message says why."""


def build_run(RAW, NAME, warmup_steps=5):
    WARMUP_STEPS = warmup_steps


    def jl(name):  # telemetry and probe records have no `k`
        return read_jl(os.path.join(RAW, name), need_k=False)


    def jload(name, default=None):
        path = os.path.join(RAW, name)
        if not os.path.exists(path):
            return default
        with open(path) as f:
            return json.load(f)


    def rnd(x, n=3):
        return None if x is None or (isinstance(x, float) and not math.isfinite(x)) else round(x, n)


    # ---------------------------------------------------------------------------------------------------------------------
    # Raw records
    # ---------------------------------------------------------------------------------------------------------------------
    rank_files = sorted(f for f in os.listdir(RAW) if re.fullmatch(r"trainer_r\d+\.jsonl", f))
    trainer = {f[:-6]: jl(f) for f in rank_files}
    rollout = jl("rollout.jsonl")
    telemetry = jl("telemetry.jsonl")
    processes = jl("processes.jsonl")
    cap = jload("capture.json", {})
    sampler_status = jload("sampler_status.json", {})
    pyspy = jload("pyspy.json")
    pyspy_exit = jload("pyspy_exit.json")

    # Captures made before the per-step sync callback was hooked have one whole-sync span (the sync at the start of
    # training) and the parts of every other sync. Rebuild the missing whole-sync spans from their parts.
    for lane, recs in trainer.items():
        have = {r.get("step") for r in recs if r["k"] == "span" and r["name"] == "sync"}
        parts = {}
        for r in recs:
            if r["k"] == "span" and r["name"] in ("sync_pause", "sync_gather", "sync_transfer", "sync_resume") and r.get("step") not in have:
                a = parts.setdefault(r.get("step"), [r["t0"], r["t1"]])
                a[0], a[1] = min(a[0], r["t0"]), max(a[1], r["t1"])
        for step, (t0, t1) in parts.items():
            recs.append({"k": "span", "lane": lane, "name": "sync", "t0": t0, "t1": t1, "step": step, "attrs": {"derived": True}})
    mem_by_step = {(lane, r["step"]): {k: r[k] for k in ("alloc_gb", "reserved_gb", "peak_alloc_gb", "peak_reserved_gb", "retries", "total_gb") if k in r}
                   for lane, recs in trainer.items() for r in recs if r["k"] == "mem"}
    spans_raw = [r for recs in trainer.values() for r in recs if r["k"] == "span"]
    spans_raw += [r for r in rollout if r["k"] == "span"]
    r0 = trainer.get("trainer_r0", [])
    r0_spans = [r for r in r0 if r["k"] == "span"]
    from .sandbox import build_sandbox, ext_window

    ext_only = ext_window(RAW) if not r0_spans else None  # an OpenEnv server profiled alone: its records are the run
    if not r0_spans and ext_only is None:
        raise BuildError(f"{RAW}: no span from trainer rank 0 (trainer_r0.jsonl is missing or empty), so there is no run to build. "
                         "The capture was probably interrupted before the first training step.")  # fmt: skip
    # a part of the build that fails is left out of the bundle and named here (it ends up in the manifest's
    # capture.build_problems); the rest of the run is still built
    problems = {}
    step_spans = sorted((r for r in r0_spans if r["name"] == "step"), key=lambda r: r["step"])
    first = min(r["t0"] for r in r0_spans) if r0_spans else ext_only[0]
    T0 = first - 1.0
    last_step_end = step_spans[-1]["t1"] if step_spans else max(r["t1"] for r in r0_spans) if r0_spans else ext_only[1]
    END = last_step_end + 1.0
    DUR = END - T0

    # the event-loop stalls, from their records and the py-spy dumps they point at (hundreds of MB in a long run), are
    # built in a process of their own while this one builds the rest
    stall_recs = [r for r in rollout if r.get("k") == "stall"]
    loop_stalls = start_build_stalls(stall_recs, T0, END, RAW) if stall_recs else lambda: None


    def rel(t):
        return None if t is None else t - T0


    # ---------------------------------------------------------------------------------------------------------------------
    # Spans
    # ---------------------------------------------------------------------------------------------------------------------
    spans = []
    for r in spans_raw:
        if r["t1"] < T0 or r["t0"] > END:
            continue
        s = {"lane": r["lane"], "name": r["name"], "t0": rnd(rel(r["t0"])), "t1": rnd(rel(r["t1"])), "step": r["step"]}
        if r.get("attrs"):
            s["attrs"] = r["attrs"]
        spans.append(s)

    # vLLM is paused from when the engine acts on /pause until /resume returns. The /pause HTTP call itself can sit in a
    # saturated API server for minutes while the engine keeps generating, so the call's start is not the pause start.
    # The engine logs "setting pause state to PAUSED_ALL" when it acts; at 1 s resolution that lands on the moment the
    # trainer gets the reply, so the reply time (sync_pause t1) is used.
    pauses = sorted((r for r in r0_spans if r["name"] == "sync_pause"), key=lambda r: r["t0"])
    resumes = sorted((r for r in r0_spans if r["name"] == "sync_resume"), key=lambda r: r["t0"])
    paused = []
    for p in pauses:
        i = bisect.bisect_left([x["t0"] for x in resumes], p["t1"])
        if i < len(resumes):
            paused.append((p["t1"], resumes[i]["t1"], p["step"]))
    engines = sorted({int(p["role"].split("_")[-1]) for p in processes if p["role"].startswith("vllm_engine_")}) or [0]
    for a, b, step in paused:
        for e in engines:
            spans.append({"lane": f"vllm_{e}", "name": "paused", "t0": rnd(rel(a)), "t1": rnd(rel(b)), "step": step})
    spans.sort(key=lambda s: (s["lane"], s["t0"]))

    # ---------------------------------------------------------------------------------------------------------------------
    # Requests and their fate
    # ---------------------------------------------------------------------------------------------------------------------
    req0 = {r["id"]: r for r in rollout if r["k"] == "req0"}
    done = {r["id"]: r for r in rollout if r["k"] == "req"}
    groups = [r for r in rollout if r["k"] == "group"]
    samples = [r for r in r0 if r["k"] == "sample" and not r.get("dropped_group")]
    fate = {}
    for g in groups:
        if not g["kept"]:
            for reqs in g["reqs"]:
                for rid in reqs:
                    fate[rid] = 2
    for s in samples:
        if s.get("req", -1) < 0:
            continue
        if s["stale"]:
            fate[s["req"]] = 1
        elif s["t"] <= last_step_end:
            fate[s["req"]] = 0
    # A multi-turn rollout is several requests and one sample; the sample carries its last request's id. The earlier
    # turns of the rollout share that request's fate.
    for g in groups:
        for reqs in g["reqs"]:
            if reqs and reqs[-1] in fate:
                for rid in reqs[:-1]:
                    fate.setdefault(rid, fate[reqs[-1]])
    requests = []
    for rid, a in sorted(req0.items()):
        d = done.get(rid)
        requests.append(
            [
                rnd(rel(a["t0"])),
                None,  # non-streaming requests: the first-token time is not observable from the client
                rnd(rel(d["t1"])) if d else None,
                None,  # the API server load-balances across DP engines and does not report which one served a request
                a["p"],
                d["c"] if d else None,
                a["v"],
                fate.get(rid, 3),
            ]
        )
    requests = [q for q in requests if q[0] is not None and q[0] <= DUR]

    # ---------------------------------------------------------------------------------------------------------------------
    # Steps
    # ---------------------------------------------------------------------------------------------------------------------
    logs = {r["step"]: r["logs"] for r in r0 if r["k"] == "log" and "loss" in r["logs"]}
    prof_steps = set()
    for r in r0_spans:
        if r["name"] == "profiler_window":
            prof_steps = set(range(r["step"], (r.get("attrs") or {}).get("last", r["step"] + 2)))
    pyspy_window = (pyspy["t0"], pyspy["t0"] + pyspy["duration_s"]) if pyspy else None

    by_step = collections.defaultdict(lambda: collections.defaultdict(float))
    for lane, recs in trainer.items():
        for r in recs:
            if r["k"] == "span" and r["step"] is not None:
                by_step[(lane, r["step"])][r["name"]] += r["t1"] - r["t0"]
    stale_by_step = collections.Counter(s["step"] for s in samples if s["stale"])
    pulled_by_step = collections.Counter(s["step"] for s in samples)

    steps = []
    for sp in step_spans:
        k = sp["step"]
        a = by_step[("trainer_r0", k)]
        lg = logs.get(k, {})
        row = {
            "step": k,
            "t0": rnd(rel(sp["t0"])),
            "t1": rnd(rel(sp["t1"])),
            "duration_s": rnd(sp["t1"] - sp["t0"]),
            "fetch_s": rnd(a["fetch"]),
            "wait_data_s": rnd(a["wait_data"]),
            "collate_s": rnd(a["collate"]),
            "forward_s": rnd(a["forward"]),
            "backward_s": rnd(a["backward"]),
            "clip_s": rnd(a["clip"]),
            "optimizer_s": rnd(a["optimizer"]),
            "sync_s": rnd(a["sync"]),
            "sync_pause_s": rnd(a["sync_pause"]),
            "sync_transfer_s": rnd(a["sync_transfer"]),
            "sync_resume_s": rnd(a["sync_resume"]),
            "log_s": rnd(a["log"]),
            "tokens": lg.get("batch/forwarded_tokens_per_step"),
            "trained_tokens": lg.get("batch/trained_tokens_per_step"),
            "samples": lg.get("batch/samples_per_step"),
            "staleness_mean": lg.get("sample/staleness_mean"),
            "staleness_max": lg.get("sample/staleness_max"),
            "reward_mean": lg.get("reward"),
            "dropped_stale": stale_by_step.get(k, 0),
            "pulled": pulled_by_step.get(k, 0),
            "queue_depth": lg.get("rollout/queue_size"),
            "warmup": k <= WARMUP_STEPS,
            "profiled": k in prof_steps,
            "pyspy": bool(pyspy_window and sp["t1"] > pyspy_window[0] and sp["t0"] < pyspy_window[1]),
            "metrics": {kk: (rnd(v) if isinstance(v, float) else v) for kk, v in lg.items()},
        }
        for lane in trainer:
            if lane == "trainer_r0":
                continue
            b = by_step[(lane, k)]
            row[lane] = {n: rnd(b[n]) for n in ("fetch", "wait_data", "forward", "backward", "clip", "optimizer", "sync")}
        # torch allocator numbers per rank at the end of the step (absent in captures made before they were recorded)
        mem = {lane: m for lane in trainer for m in [mem_by_step.get((lane, k))] if m}
        if mem:
            row["gpu_mem"] = mem
        steps.append(row)

    # ---------------------------------------------------------------------------------------------------------------------
    # Series
    # ---------------------------------------------------------------------------------------------------------------------
    tel = [r for r in telemetry if T0 <= r["t"] <= END]

    # With data parallelism each vLLM engine core spawns a GPU worker process that keeps a generic command line; name it
    # after its engine (a spawn child of vllm_engine_k that NVML lists on a GPU) and rename it in the telemetry too.
    _last_role = {}
    for p in processes:
        # a dying process is scanned once more with an empty command line and falls back to "other:<pid>": keep its name
        if p["role"].startswith("other:") and not _last_role.get(p["pid"], ("other:",))[0].startswith("other:"):
            continue
        _last_role[p["pid"]] = (p["role"], p.get("ppid"))
    _gpu_pids = {pid for r in telemetry for d in r["gpu"].values() for pid in d.get("pids", [])}
    rename = {}
    for pid, (role, ppid) in _last_role.items():
        parent = _last_role.get(ppid, (None, None))[0]
        if role.startswith("other:") and parent and parent.startswith("vllm_engine_") and pid in _gpu_pids:
            rename[role] = "vllm_worker_" + parent.split("_")[-1]
    for p in processes:
        if p["role"] in rename:
            p["role"] = rename[p["role"]]
    for r in telemetry:
        for old_key, new_key in rename.items():
            if old_key in r["proc"]:
                r["proc"][new_key] = r["proc"].pop(old_key)
    ts = [r["t"] for r in tel]
    series = {"t": [rnd(rel(t)) for t in ts]}

    # Which GPUs are the run's, and what runs on each, from the pids NVML reports per device. NVML numbers a job's GPUs
    # from 0, so a GPU is its UUID: the sidecar's GPUs, then those of the GPU logs `agprof exec --out` writes from a job
    # of its own (ext/gpu-<host>-<pid>.jsonl, e.g. vLLM on another GPU of the node or on another node), each GPU once.
    # Every source is read at the sidecar's ticks: a log's latest sample, if under 2 s old.
    role_of_pid = {}
    for p in processes:
        role_of_pid[p["pid"]] = p["role"]
    host0 = sampler_status.get("host")
    gpu_srcs = [{"host": host0, "status": sampler_status, "vllm": False, "at": [(r["t"], r["gpu"]) for r in tel]}]
    ext_dir = os.path.join(RAW, "ext")
    for name in sorted(os.listdir(ext_dir)) if os.path.isdir(ext_dir) else []:
        if not re.fullmatch(r"gpu-.+-\d+\.jsonl", name):
            continue
        g_recs = jl(os.path.join("ext", name))
        if not g_recs or g_recs[0].get("k") != "gpus":
            continue
        g_ts = [r["t"] for r in g_recs[1:]]
        at = []
        for t in (r["t"] for r in tel):
            j = bisect.bisect_right(g_ts, t) - 1
            at.append((g_ts[j], g_recs[1 + j]["gpu"]) if j >= 0 and t - g_ts[j] < 2.0 else (t, {}))
        gpu_srcs.append({"host": g_recs[0].get("host"), "status": g_recs[0], "vllm": any("vllm" in a for a in g_recs[0].get("argv", [])), "at": at})
    gpu_hosts = {}
    gpu_found = []  # (source, NVML index, roles)
    gpu_uuids = set()
    for s in gpu_srcs:
        n_eng = 0
        for idx in sorted({i for _, row in s["at"] for i in row}, key=int):
            uuid = s["status"]["gpus"][int(idx)]["uuid"]
            if uuid in gpu_uuids:
                continue
            pids = {pid for _, row in s["at"] for pid in row.get(idx, {}).get("pids", [])}
            # pids name processes only on the sidecar's host
            roles = {role_of_pid[p] for p in pids if s["host"] == host0 and p in role_of_pid}
            roles = {x for x in roles if x.startswith(("trainer_r", "vllm_engine_", "vllm_worker_"))}
            if not roles and s["vllm"] and pids:  # a vLLM on another host: its engines in the order of their GPUs
                roles, n_eng = {f"vllm_engine_{n_eng}"}, n_eng + 1
            if roles:
                gpu_uuids.add(uuid)
                gpu_found.append((s, idx, roles))
                gpu_hosts.setdefault(s["host"], len(gpu_hosts))
    # a GPU the trainer shares with vLLM (both on one device) is the trainer's, and also names the vLLM engine on it
    top_role = lambda rs: min(rs, key=lambda x: (0 if x.startswith("trainer") else 1, x))  # noqa: E731
    gpu_found.sort(key=lambda f: (0 if top_role(f[2]).startswith("trainer") else 1, top_role(f[2])))
    gpus_meta = []
    series["gpu"] = {}
    for job_idx, (s, nv_idx, roles) in enumerate(gpu_found):
        role = top_role(roles)
        info = s["status"]["gpus"][int(nv_idx)]
        g_fields = s["status"].get("fields", {})
        entry = {"index": job_idx, "name": info["name"], "mem_total_gb": round(info["mem_total_gb"])}
        if role.startswith("trainer"):
            entry.update(role="trainer", rank=int(role.split("_r")[1]))
            shared = sorted(int(x.split("_")[-1]) for x in roles if x.startswith("vllm_"))
            if shared:
                entry["vllm_engine"] = shared[0]
        else:
            entry.update(role="vllm", engine=int(role.split("_")[-1]))
        # lanes are sorted by role, so a lane's position is not its GPU: the label names the role and the NVML index
        who = f"trainer r{entry['rank']}" if role.startswith("trainer") else f"vLLM {entry['engine']}"
        entry["label"] = f"{who} · GPU {nv_idx}" + (f" · h{gpu_hosts[s['host']]}" if len(gpu_hosts) > 1 else "")
        if len(gpu_hosts) > 1:
            entry["host"] = gpu_hosts[s["host"]]
        gpus_meta.append(entry)
        g = {k: [] for k in ("util", "mem_gb", "power_w", "sm_clock_mhz")}
        for k in ("nvlink_tx", "nvlink_rx", "pcie_tx", "pcie_rx"):
            if k in g_fields:
                g[f"{k}_gbs"] = []
        prev = None
        for t, row in s["at"]:
            d = row.get(nv_idx, {})
            g["util"].append(d.get("util"))
            g["mem_gb"].append(rnd(d.get("mem_gb"), 2))
            g["power_w"].append(rnd(d.get("power_w"), 2))
            g["sm_clock_mhz"].append(d.get("sm_clock_mhz"))
            for k in ("nvlink_tx", "nvlink_rx", "pcie_tx", "pcie_rx"):
                if k not in g_fields:
                    continue
                v = d.get(k)
                if prev is None or v is None or prev[1].get(k) is None or t <= prev[0]:
                    g[f"{k}_gbs"].append(None)
                else:
                    g[f"{k}_gbs"].append(rnd((v - prev[1][k]) * g_fields[k]["to_bytes"] / (t - prev[0]) / 1e9))
            prev = (t, d)
        series["gpu"][str(job_idx)] = g

    proc_ids = []
    for r in tel:
        for k in r["proc"]:
            if not k.startswith("other:") and k != "py-spy" and k not in proc_ids:
                proc_ids.append(k)
    series["proc"] = {}
    for pid_role in proc_ids:
        p = {"cpu_pct": [], "rss_gb": [], "threads": []}
        for r in tel:
            d = r["proc"].get(pid_role)
            p["cpu_pct"].append(rnd(d["cpu"], 2) if d else None)
            p["rss_gb"].append(rnd(d["rss_gb"], 2) if d else None)
            p["threads"].append(d["thr"] if d else None)
        series["proc"][pid_role] = p

    host = {k: [] for k in ("cpu_pct", "mem_used_gb", "net_lo_tx_mbs", "net_lo_rx_mbs", "net_eth_tx_mbs", "net_eth_rx_mbs")}
    prev = None
    for r in tel:
        h = r.get("host") or {}
        host["cpu_pct"].append(rnd(h.get("cpu"), 2))
        host["mem_used_gb"].append(rnd(h.get("mem_used_gb"), 2))
        for src, dst in (("lo_tx", "net_lo_tx_mbs"), ("lo_rx", "net_lo_rx_mbs"), ("eth_tx", "net_eth_tx_mbs"),
                         ("eth_rx", "net_eth_rx_mbs")):  # fmt: skip
            if prev is None or h.get(src) is None or prev[1].get(src) is None:
                host[dst].append(None)
            else:
                host[dst].append(rnd((h[src] - prev[1][src]) / (r["t"] - prev[0]) / 1e6, 2))
        prev = (r["t"], h)
    series["host"] = host

    series["vllm"] = {}
    scrape_s, scrape_err = [], 0
    # The scrape runs on its own thread (newer runs carry its time in vllm["t"]): a tick takes the latest result, which is
    # null when older than 2.5 s; rates are taken between consecutive distinct scrapes, by their own times.
    MAX_AGE = 2.5
    for e in engines:
        v = {k: [] for k in ("running", "waiting", "kv_usage", "gen_tps", "prompt_tps", "preemptions")}
        prev = None  # (scrape time, values) of the previous distinct scrape
        rate = None  # rates between the last two distinct scrapes
        for r in tel:
            m = r.get("vllm") or {}
            t_scrape = m.get("t", r["t"])
            d = m.get(str(e))
            if d is None or t_scrape is None or r["t"] - t_scrape > MAX_AGE:
                for k in v:
                    v[k].append(None)
                continue
            if prev is None or t_scrape > prev[0]:
                if prev is not None:
                    dt = t_scrape - prev[0]
                    try:
                        rate = (
                            rnd((d["generation_tokens_total"] - prev[1]["generation_tokens_total"]) / dt, 2),
                            rnd((d["prompt_tokens_total"] - prev[1]["prompt_tokens_total"]) / dt, 2),
                            d["num_preemptions_total"] - prev[1]["num_preemptions_total"],
                        )
                    except (KeyError, TypeError):  # a counter this vLLM version does not export
                        rate = None
                        problems["vllm_metrics"] = "a token or preemption counter is missing from /metrics"
                    new_preempt = rate[2] if rate else None
                else:
                    new_preempt = None
                prev = (t_scrape, d)
            else:
                new_preempt = 0  # same scrape as the previous tick: no new preemptions counted twice
            v["running"].append(d.get("num_requests_running"))
            v["waiting"].append(d.get("num_requests_waiting"))
            v["kv_usage"].append(rnd(d.get("kv_cache_usage_perc")))
            v["gen_tps"].append(rate[0] if rate else None)
            v["prompt_tps"].append(rate[1] if rate else None)
            v["preemptions"].append(new_preempt)
        series["vllm"][str(e)] = v
    seen_scrapes = set()
    for r in tel:
        m = r.get("vllm") or {}
        scrape_s.append(rnd(m.get("scrape_s")))
        key = m.get("t", r["t"])
        if key not in seen_scrapes:
            seen_scrapes.add(key)
            scrape_err += "error" in m
    series["vllm_scrape_s"] = scrape_s

    # API-server responsiveness probe (GET /health every 0.5 s, 30 s timeout, each in its own thread; runs that have it).
    # A tick shows the latency of the last probe sent at or before it; a probe still pending then shows how long it has
    # waited so far; a failed probe (timeout) shows null.
    probes = sorted((p for p in jl("health_probe.jsonl") if T0 - 5 <= p["t"] <= END), key=lambda p: p["t"])
    health_probes = None
    if probes:
        pt = [p["t"] for p in probes]
        lat = []
        for t in ts:
            i = bisect.bisect_right(pt, t) - 1
            if i < 0 or t - pt[i] > 2.0:
                lat.append(None)
                continue
            p = probes[i]
            if p["lat"] is None:
                lat.append(None)
            elif p["t_done"] > t:
                lat.append(rnd(t - p["t"]))
            else:
                lat.append(rnd(p["lat"]))
        series["vllm_health"] = {"latency_s": lat}
        for e in engines:  # one HTTP endpoint serves every engine, so the same probe applies to each
            series["vllm"][str(e)]["health_latency_s"] = lat
        health_probes = [[rnd(rel(p["t"])), rnd(p["lat"]) if p["lat"] is not None else None, p["status"]] for p in probes]

    qrecs = sorted((r for r in rollout if r["k"] == "q"), key=lambda r: r["t"])
    qt = [r["t"] for r in qrecs]
    queue = {k: [] for k in ("depth", "in_flight", "score_queue", "kv_cap", "token_allowance_left", "queued_tokens")}
    # event-loop lag of the rollout worker: one `lag` record per late wake-up, covering the time the loop was blocked
    lag_recs = [r for r in rollout if r["k"] == "lag"]
    for t in ts:
        i = bisect.bisect_right(qt, t) - 1
        if i < 0 or t - qt[i] > 2.0:
            for k in queue:
                queue[k].append(None)
            continue
        q = qrecs[i]
        # a field the rollout worker's TRL does not have is missing from the record
        queue["depth"].append(q.get("depth"))
        queue["in_flight"].append(q.get("in_flight"))
        queue["score_queue"].append(q.get("score_q"))
        queue["kv_cap"].append(q.get("kv_cap"))
        left = None if q.get("allowance") is None or q.get("produced_tokens") is None else q["allowance"] - q["produced_tokens"]
        queue["token_allowance_left"].append(left)
        queue["queued_tokens"].append(q.get("queued_tokens"))  # produced minus consumed (TRL with huggingface/trl#8830)
    if lag_recs:
        # every sample inside a blocked interval (at least the first one after its start) shows how long it lasted
        lag = [None if v is None else 0.0 for v in queue["depth"]]
        for r in lag_recs:
            i0 = bisect.bisect_left(ts, r["t0"])
            for i in range(i0, min(len(ts), max(i0 + 1, bisect.bisect_right(ts, r["t1"])))):
                lag[i] = max(lag[i] or 0.0, round(r["t1"] - r["t0"], 4))
        queue["loop_lag_s"] = lag
    series["queue"] = queue

    from .tools import build_http_errors, build_task_samples, build_task_waits, build_tools, build_waits

    auto_summ = next((r for r in reversed(rollout) if r["k"] == "auto"), None)
    waits, http_errors, http_summ, tools, rollouts, tool_series, tool_summ, task_samples = [None] * 8
    task_waits, park_series, task_wait_summ = None, None, None
    # sandboxes, trials and model calls (rollout.jsonl and ext/*.jsonl): their rows join the tool tables
    sbx, tool_rollout, tool_done = None, rollout, done
    try:
        sbx = build_sandbox(RAW, rollout, done, T0, END, ts)
        if sbx is not None:
            tool_rollout, tool_done = sbx["rollout"], sbx["req_done"]
            if sbx["series"]:
                series["sandbox"] = sbx["series"]
    except Exception as e:  # noqa: BLE001
        problems["sandbox"] = repr(e)
        sbx = None
    try:
        task_samples = build_task_samples(rollout, T0, END)
        task_waits, park_series, task_wait_summ = build_task_waits(rollout, done, T0, END, ts)
        waits = build_waits(rollout, T0, END)
        http_errors, http_summ = build_http_errors(rollout, T0, END)
        tools, rollouts, tool_series, tool_summ = build_tools(tool_rollout, tool_done, T0, END, ts)
    except Exception as e:  # noqa: BLE001
        problems["tools"] = repr(e)
    sandboxes = sbcmds = sbprocs = sbstacks = None
    if sbx is not None:
        try:
            sbx["annotate"](rollouts)
            sandboxes, sbcmds, sbprocs, sbstacks = sbx["sandboxes"], sbx["sbcmds"], sbx["sbprocs"], sbx["sbstacks"]
        except Exception as e:  # noqa: BLE001
            problems["sandbox"] = repr(e)
    if tool_series:
        series["tools"] = tool_series
    if park_series:
        series.setdefault("tools", {})["parked"] = park_series

    # ---------------------------------------------------------------------------------------------------------------------
    # Flames (py-spy raw/collapsed)
    # ---------------------------------------------------------------------------------------------------------------------
    flames = {}
    flame_status = {}
    tool_frames = [f for f in (cap.get("tool_frames") or []) if f]
    try:
        # Discover every flame_<lane>.txt (all trainer ranks, rollout + workers/children, all DP vLLM engines/workers/API/coordinator)
        discovered = {
            f[6:-4]
            for f in os.listdir(RAW)
            if f.startswith("flame_") and f.endswith(".txt") and not f.startswith("flame_envsrv-")
        }
        discovered |= {
            f[6:-4]
            for f in os.listdir(RAW)
            if f.startswith("pyspy_") and f.endswith(".log")
        }
        base_lanes = ("trainer_r0", "rollout", "vllm_api_0", "vllm_engine_0")
        for b in base_lanes:
            discovered.add(b)
        def _lane_order(name):
            for idx, pfx in enumerate(("trainer_r", "rollout", "vllm_api_", "vllm_coordinator", "vllm_engine_", "vllm_worker_")):
                if name.startswith(pfx):
                    return (idx, len(name), name)
            return (99, len(name), name)
        for lane in sorted(discovered, key=_lane_order):
            path = os.path.join(RAW, f"flame_{lane}.txt")
            if lane == "rollout_native" and not os.path.exists(path) and not os.path.exists(os.path.join(RAW, f"pyspy_{lane}.log")):
                continue
            log_path = os.path.join(RAW, f"pyspy_{lane}.log")
            log_tail = open(log_path).read()[-400:] if os.path.exists(log_path) else ""
            if not os.path.exists(path) or os.path.getsize(path) == 0:
                flame_status[lane] = {"ok": False, "log": log_tail}
                continue
            stacks = collections.Counter()
            for line in open(path, encoding="utf-8", errors="replace"):
                line = line.rstrip("\n")
                if not line:
                    continue
                stack, _, n = line.rpartition(" ")
                if not n.isdigit():
                    continue
                frames = [clean_frame(f) for f in stack.split(";")]
                frames = [re.sub(r"^thread \(0x[0-9A-Fa-f]+\)", "thread", f) for f in frames]
                stacks[";".join(frames)] += int(n)
            total = sum(stacks.values())
            # stacks through tool code are kept down to a tenth of the usual cut: they are what the Tools tab filters on
            kept = {s: n for s, n in stacks.items() if n >= 0.002 * total or (tool_frames and n >= 0.0002 * total and any(f in s for f in tool_frames))}
            flames[lane] = {
                "window": [rnd(rel(pyspy["t0"])), rnd(rel(pyspy["t0"] + pyspy["duration_s"]))],
                "rate_hz": (pyspy.get("rates") or {}).get(lane, pyspy["rate_hz"]),
                "total_samples": total,
                "kept_samples": sum(kept.values()),
                "stacks": kept,
            }
            flame_status[lane] = {"ok": True, "samples": total}
    except Exception as e:  # noqa: BLE001
        problems["flames"] = repr(e)
    if sbx is not None:  # the OpenEnv servers' own py-spy runs (the event loop's thread)
        flames.update(sbx["flames"])
        flame_status.update(sbx["flame_status"])

    # ---------------------------------------------------------------------------------------------------------------------
    # GPU kernels (torch.profiler chrome trace of trainer rank 0)
    # ---------------------------------------------------------------------------------------------------------------------
    kernels = None
    trace_path = os.path.join(RAW, "torch_trace_r0.json.gz")


    def kernel_category(name, cat, phase):
        n = name.lower()
        if cat in ("gpu_memcpy", "gpu_memset") or "memcpy" in n or "memset" in n:
            return "memcpy"
        if "nccl" in n:
            return "nccl"
        if phase == "optimizer":
            return "optimizer"
        if "flash" in n or "fmha" in n or "attn" in n or "attention" in n:
            return "attention"
        if any(x in n for x in ("gemm", "nvjet", "xmma", "cublas", "matmul", "cutlass", "sm100_", "sm90_", "wgmma")):
            return "gemm"
        if any(x in n for x in ("multi_tensor_apply", "adam", "foreach")):
            return "optimizer"
        if any(x in n for x in ("elementwise", "vectorized", "reduce", "unrolled", "triton", "index", "fill", "cat",
                                "copy", "scatter", "gather", "norm", "softmax", "loss", "where", "masked")):  # fmt: skip
            return "elementwise"
        return "other"


    def short_kernel(name):
        n = re.sub(r"<.*", "", name)
        n = re.sub(r"\(.*", "", n)
        n = n.replace("void ", "").strip()
        return n[:80]


    try:
        if os.path.exists(trace_path):
            with gzip.open(trace_path, "rt") as f:
                trace = json.load(f)
            events = trace["traceEvents"]
            anchors = []
            for e in events:
                if e.get("ph") == "X" and str(e.get("name", "")).startswith("pm_anchor::"):
                    anchors.append((float(e["name"].split("::")[1]), e["ts"]))
            anchors.sort()
            offset = anchors[0][0] - anchors[0][1] / 1e6  # unix seconds = ts/1e6 + offset
            win = (anchors[0][0], anchors[-1][0])

            def to_unix(ts_us):
                return ts_us / 1e6 + offset

            # The rank-0 spans (forward, backward, ...) give each launch its phase, by launch time.
            phase_spans = sorted(
                (r["t0"], r["t1"], r["name"])
                for r in r0_spans
                if r["name"] in ("forward", "backward", "optimizer", "clip", "sync", "collate", "fetch", "log")
            )
            phase_starts = [p[0] for p in phase_spans]

            def phase_at(t):
                i = bisect.bisect_right(phase_starts, t) - 1
                # spans can nest (collate inside fetch): take the innermost that contains t
                best = None
                while i >= 0 and phase_spans[i][0] >= t - 600:
                    a, b, n = phase_spans[i]
                    if a <= t <= b:
                        if best is None or (b - a) < (best[1] - best[0]):
                            best = (a, b, n)
                    i -= 1
                return best[2] if best else "other"

            def phase_span_at(t):
                i = bisect.bisect_right(phase_starts, t) - 1
                while i >= 0 and phase_spans[i][0] >= t - 600:
                    if phase_spans[i][0] <= t <= phase_spans[i][1]:
                        return phase_spans[i]
                    i -= 1
                return None

            # CPU ranges per thread, to find each launch's enclosing ops and module ranges
            ranges = collections.defaultdict(list)
            launches = collections.defaultdict(list)
            kern = []
            for e in events:
                if e.get("ph") != "X":
                    continue
                cat = e.get("cat", "")
                args = e.get("args", {})
                if cat in ("cpu_op", "user_annotation"):
                    ranges[(e["pid"], e["tid"])].append((e["ts"], e["ts"] + e.get("dur", 0), e["name"], args.get("Sequence number")))
                elif cat in ("cuda_runtime", "cuda_driver"):
                    if "correlation" in args:
                        launches[(e["pid"], e["tid"])].append((e["ts"], args["correlation"]))
                elif cat in ("kernel", "gpu_memcpy", "gpu_memset"):
                    kern.append(e)
            mod_clip_count = [0]
            # The module ranges come from forward pre/post hooks that shared one Python stack of record_function contexts, so a
            # module whose post-hook did not fire left its range open and shifted the closes of its ancestors (ranges of
            # seconds). Their starts are exact; their ends are clipped to the next start of a module that is not a descendant,
            # since the forward runs one module at a time on a thread.
            for key, rs in ranges.items():
                mods_idx = sorted((i for i, r in enumerate(rs) if r[2].startswith("mod::")), key=lambda i: rs[i][0])
                clipped = 0
                for n, i in enumerate(mods_idx):
                    a, b, name, seq = rs[i]
                    prefix = name + "."
                    for j in mods_idx[n + 1 :]:
                        if rs[j][0] >= b:
                            break
                        if not rs[j][2].startswith(prefix):
                            rs[i] = (a, rs[j][0], name, seq)
                            clipped += 1
                            break
                mod_clip_count[0] += clipped
            # Sweep each thread: stack of open ranges at each launch
            launch_ctx = {}  # correlation -> (stack names, seq numbers on stack)
            launch_ts = {}  # correlation -> launch time (trace us)
            launch_tid = {}  # correlation -> launching thread
            layer_starts = {
                key: sorted((r[0], r[2][5:]) for r in rs if re.fullmatch(r"mod::.*layers\.\d+", r[2]))
                for key, rs in ranges.items()
            }
            seq_module = {}  # forward op sequence number -> deepest module path
            for key in set(ranges) | set(launches):
                rs = sorted(ranges.get(key, []), key=lambda x: (x[0], -x[1]))
                ls = sorted(launches.get(key, []))
                stack = []
                ri = 0
                for ts_l, corr in ls + [(math.inf, None)]:
                    while ri < len(rs) and rs[ri][0] <= ts_l:
                        a, b, name, seq = rs[ri]
                        while stack and stack[-1][1] <= a:
                            stack.pop()
                        stack.append((a, b, name, seq))
                        if seq is not None and not name.startswith("autograd::"):
                            mods = [s[2] for s in stack if s[2].startswith("mod::")]
                            if mods and seq not in seq_module:
                                seq_module[seq] = mods[-1][5:]
                        ri += 1
                    if corr is None:
                        break
                    while stack and stack[-1][1] < ts_l:
                        stack.pop()
                    launch_ctx[corr] = [(s[2], s[3], s[0]) for s in stack]
                    launch_ts[corr] = ts_l
                    launch_tid[corr] = key

            def module_chain(path):
                parts = path.split(".")
                out = []
                for p in parts:
                    if p.isdigit() and out:
                        out[-1] = f"{out[-1]}.{p}"
                    else:
                        out.append(p)
                return out

            by_cat = collections.Counter()
            top = collections.defaultdict(lambda: [0.0, 0, None])
            stacks = collections.Counter()
            intervals = []
            per_cat_intervals = collections.defaultdict(list)
            comm_by_name = collections.defaultdict(list)  # NCCL kernel name -> its intervals
            wa, wb = win
            for e in kern:
                t0 = to_unix(e["ts"])
                t1 = t0 + e.get("dur", 0) / 1e6
                if t1 < wa or t0 > wb:
                    continue
                corr = e.get("args", {}).get("correlation")
                ctx = launch_ctx.get(corr, [])
                # phase by launch time (CPU side), falling back to the kernel's own start
                phase = phase_at(to_unix(launch_ts[corr]) if corr in launch_ts else t0)
                name = e["name"]
                cat = kernel_category(name, e.get("cat", ""), phase)
                ms = e.get("dur", 0) / 1000.0
                by_cat[cat] += ms
                top[name][0] += ms
                top[name][1] += 1
                top[name][2] = cat
                intervals.append((t0, t1))
                per_cat_intervals[cat].append((t0, t1))
                if cat == "nccl":
                    comm_by_name[name].append((t0, t1))
                mods = [n[5:] for n, _, _ in ctx if n.startswith("mod::")]
                label = phase
                # A module range opened after the innermost autograd node started is gradient checkpointing re-running that
                # layer's forward inside the backward (its saved-tensor unpack hook); module ranges opened earlier are stale.
                evals = [a for n, _, a in ctx if n.startswith("autograd::engine::evaluate_function")]
                recompute = [n[5:] for n, _, a in ctx if n.startswith("mod::") and evals and a > evals[-1]]
                if phase == "backward" and recompute:
                    # gradient checkpointing re-runs the layer's forward on the autograd thread
                    label = "backward;recompute"
                    chain = module_chain(recompute[-1])
                elif phase == "backward" and corr in launch_ts:
                    # Backward kernels carry no module range. With checkpointing each layer's gradient runs right after its
                    # recompute, so the layer is the last one recomputed on this thread within this backward span.
                    lt = launch_ts[corr]
                    span = phase_span_at(to_unix(lt))
                    starts = layer_starts.get(launch_tid.get(corr), [])
                    i = bisect.bisect_right(starts, (lt, "~")) - 1
                    if i >= 0 and span and to_unix(starts[i][0]) >= span[0]:
                        chain = module_chain(starts[i][1])
                    else:
                        chain = ["head_and_loss"]  # before the first recompute: lm head, loss, final norm
                elif mods:
                    chain = module_chain(mods[-1])
                else:
                    ann = [n for n, _, _ in ctx if not n.startswith("aten::") and not n.startswith("autograd::")]
                    chain = [ann[-1][:60]] if ann else []
                stacks[";".join([label, *chain, short_kernel(name)])] += ms
            busy = union_len(intervals)
            window_ms = (wb - wa) * 1000
            by_cat_ms = {c: round(by_cat.get(c, 0.0), 2) for c in ("gemm", "attention", "nccl", "elementwise", "optimizer", "memcpy", "other")}
            by_cat_ms["idle"] = round(window_ms - busy * 1000, 2)
            timeline = []
            for cat, iv in per_cat_intervals.items():
                for a, b in merge(iv, gap=50e-6):
                    timeline.append([round(a - T0, 6), round(b - T0, 6), cat])
            # Communication kernels run on their own stream, so they can run while compute kernels run. Split their time
            # in two: alone on the GPU (nothing else was running: the step waits for the communication) and overlapped
            # with compute (removing the communication would save little).
            compute = [tuple(x) for x in merge([iv for cat, ivs in per_cat_intervals.items() if cat != "nccl" for iv in ivs])]
            span = lambda ivs: sum(b - a for a, b in ivs)  # noqa: E731
            nccl = [tuple(x) for x in merge(per_cat_intervals.get("nccl", []))]
            alone = subtract(nccl, compute)
            comm = {
                "wall_ms": round(span(nccl) * 1000, 2),
                "alone_ms": round(span(alone) * 1000, 2),
                "overlapped_ms": round((span(nccl) - span(alone)) * 1000, 2),
                "kernels": {},
            }
            for name, ivs in comm_by_name.items():
                m = [tuple(x) for x in merge(ivs)]
                a = span(subtract(m, compute))
                comm["kernels"][name[:160]] = {"wall_ms": round(span(m) * 1000, 2), "alone_ms": round(a * 1000, 2), "calls": len(ivs)}
            for a, b in merge(alone, gap=50e-6):
                timeline.append([round(a - T0, 6), round(b - T0, 6), "nccl_alone"])
            timeline.sort()
            kernels = {
                "window": [rnd(rel(wa)), rnd(rel(wb))],
                "steps": sorted(prof_steps),
                "window_ms": round(window_ms, 2),
                "busy_ms": round(busy * 1000, 2),
                "by_category": by_cat_ms,
                "top": [
                    {"name": n[:160], "category": c, "cuda_ms": round(ms, 3), "calls": k}
                    for n, (ms, k, c) in sorted(top.items(), key=lambda x: -x[1][0])[:40]
                ],
                "timeline": timeline,
                "comm": comm,
                "stacks": {k: round(v, 3) for k, v in stacks.items() if v >= 0.01},
                "kernel_count": len(intervals),
                "module_ranges_clipped": mod_clip_count[0],
            }
    except Exception as e:  # noqa: BLE001
        problems["kernels"] = repr(e)
        kernels = None

    # ---------------------------------------------------------------------------------------------------------------------
    # Meta
    # ---------------------------------------------------------------------------------------------------------------------
    proc_meta = []
    labels = {
        "trainer_r0": "Trainer rank 0 (also owns the rollout queue)",
        "trainer_r1": "Trainer rank 1",
        "rollout": "Rollout worker (spawned child of rank 0)",
        "vllm_coordinator": "vLLM DP coordinator",
        "vllm_launcher": "vLLM launcher (vllm serve)",
        "accelerate_launcher": "accelerate launch",
        "sampler": "Telemetry sampler",
    }
    seen = set()
    for p in processes:
        role = p["role"]
        if role.startswith("other:") or role in seen or role == "py-spy":
            continue
        seen.add(role)
        label = labels.get(role)
        if label is None and role.startswith("vllm_api_"):
            label = f"vLLM API server {role.split('_')[-1]}"
        if label is None and role.startswith("vllm_worker_"):
            label = f"vLLM GPU worker DP{role.split('_')[-1]}"
        if label is None and role.startswith("rollout_w"):
            label = f"Rollout session worker {role[9:]}"
        if label is None and role.startswith("rollout_child_"):
            label = f"Rollout child {role[14:]}"
        if label is None and role.startswith("envsrv_child_"):
            label = f"OpenEnv server child {role[13:]}"
        if label is None and role.startswith("envsrv_"):
            label = f"OpenEnv server {role[7:]}"
        if label is None and role.startswith("vllm_engine_"):
            label = f"vLLM engine core DP{role.split('_')[-1]}"
        kind = "trainer" if role.startswith("trainer") else "rollout" if role.startswith("rollout") else "vllm" if role.startswith("vllm") else "aux"
        proc_meta.append({"id": role, "label": label or role, "pid": p["pid"], "role": kind})

    trl_sha = (cap.get("versions") or {}).get("trl")
    vllm_args = open(os.path.join(RAW, "vllm_args.txt")).read().strip() if os.path.exists(os.path.join(RAW, "vllm_args.txt")) else ""
    vllm_args = re.sub(r"--port \d+ ", "", vllm_args)
    # the value of any flag that names a secret never goes into a bundle
    # (the flag's name must end with the word, so --max-num-batched-tokens and --tokenizer-mode are left alone,
    # and everything up to the next flag goes: --api-key takes several values, and a value can hold a space)
    vllm_args = re.sub(r"(--[\w-]*(?:key|token|secret|password))[ =](?!--)\S+(?: (?!--)\S+)*", r"\1 <redacted>", vllm_args, flags=re.I)
    attention = open(os.path.join(RAW, "vllm_attention")).read().strip() if os.path.exists(os.path.join(RAW, "vllm_attention")) else None
    config = public_config(cap.get("config_non_default") or {})
    config["vllm_serve"] = vllm_args
    config["vllm_attention_backend"] = attention
    config["token_budget"] = cap.get("token_budget")
    config["max_concurrent_rollouts"] = cap.get("max_concurrent_rollouts")
    config["score_centering"] = cap.get("score_centering")
    config["num_sampler_logprobs"] = cap.get("num_sampler_logprobs")
    config["accelerate"] = {"distributed_type": cap.get("fsdp"), "mixed_precision": cap.get("mixed_precision"),
                            "num_processes": cap.get("world_size"), "fsdp_version": cap.get("fsdp_version")}  # fmt: skip
    # how the trainer ranks share the model, from accelerate's distributed type ("DistributedType.FSDP", "MULTI_GPU", "NO")
    dist = str(cap.get("fsdp") or "").upper()
    dist_label = (" FSDP" + str(cap.get("fsdp_version") or "")) if "FSDP" in dist else " DDP" if "MULTI_GPU" in dist else ""

    overhead = {}
    for lane, recs in [*trainer.items(), ("rollout", rollout)]:
        o = [r for r in recs if r["k"] == "overhead"]
        if o:
            overhead[lane] = {"span_logging_s": round(o[-1]["cost_s"], 3), "records": o[-1]["records"]}
    sampler_cost = [r.get("cost_s", 0) for r in tel]

    ver = cap.get("versions", {})
    gpu_name = gpus_meta[0]["name"] if gpus_meta else cap.get("gpu")
    meta = {
        "name": NAME,
        "t0_unix": round(T0, 3),
        "duration_s": rnd(DUR),
        "model": cap.get("model"),
        "dataset": cap.get("dataset"),
        "hardware": f"{max(len(gpu_hosts), 1)} node{'s' if len(gpu_hosts) > 1 else ''}, {len(gpus_meta)} x {gpu_name} ({sum(g['role'] == 'trainer' for g in gpus_meta)} trainer{dist_label}, {'vLLM on the same GPU' if any('vllm_engine' in g for g in gpus_meta) else str(sum(g['role'] == 'vllm' for g in gpus_meta)) + ' vLLM'})",
        "versions": {"trl": trl_sha, "vllm": ver.get("vllm"), "torch": ver.get("torch"), "cuda": ver.get("cuda"),
                     "transformers": ver.get("transformers"), "nvidia_driver": sampler_status.get("driver")},  # fmt: skip
        "config": config,
        "gpus": gpus_meta,
        # how the weights reach vLLM. TRL's adapter-only LoRA sync (`_sync_weight_lora`: /pause, adapter files, then
        # /v1/load_lora_adapter and /resume) has no weight transfer object on rank 0; full weights and a LoRA merged
        # into them go through it (/pause, NCCL transfer, /resume)
        "weight_sync": "lora_adapter" if str((cap.get("hooks") or {}).get("sync_pause", "")).startswith("off: no weight transfer") else "full",
        "processes": proc_meta,
        "warmup_steps": WARMUP_STEPS,
        "profiled_steps": sorted(prof_steps),
        "pyspy_window": [rnd(rel(pyspy_window[0])), rnd(rel(pyspy_window[1]))] if pyspy_window else None,
        "profiling": {
            "flames": flame_status,
            "ptrace_scope": sampler_status.get("ptrace_scope"),
            "nvml_fields": sampler_status.get("fields"),
            "span_logging_overhead": overhead,
            "sampler_tick_cost_s_mean": round(sum(sampler_cost) / max(len(sampler_cost), 1), 4),
            "vllm_scrape_errors": scrape_err,
            "torch_profiler": kernels is not None,
        },
        # how much of each trainer GPU the training used: the largest peak any rank reported, against the device size
        "trainer_gpu_mem": (lambda v: {"peak_alloc_gb": max(m["peak_alloc_gb"] for m in v), "peak_reserved_gb": max(m["peak_reserved_gb"] for m in v),
                                       "total_gb": max(m.get("total_gb") or 0 for m in v), "alloc_retries": max(m.get("retries") or 0 for m in v)} if v else None)(list(mem_by_step.values())),
        "notes": list(cap.get("notes") or []),
    }

    meta["tool_frames"] = tool_frames

    teams = None
    try:  # teams of agents on a shared board (capture/teams.py) or pi-swarm subagent teams (capture/subagents.py)
        from .subagents import build_swarm_teams
        from .teams import build_teams

        teams = build_teams(RAW, rollout, done, T0, END, ts, series.get("proc"))
        if teams is None:
            teams = build_swarm_teams(sbx, rollout, T0, END)
        un = teams["summary"]["unattributed"] if teams else None
        if un is not None and un > 0.2 and (teams.get("mode") != "swarm"):  # model calls, renders or execs not joined to their agent
            problems["teams"] = f"{100 * un:.0f}% of the agents' time outside barrier waits is unattributed (capture gap)"
    except Exception as e:  # noqa: BLE001
        problems["teams"] = repr(e)

    run = {"teams": teams, "build_problems": problems, "loop_stalls": loop_stalls(), "envsrv": sbx["envsrv"] if sbx is not None else None, "sandboxes": sandboxes, "sbcmds": sbcmds, "sbprocs": sbprocs, "sbstacks": sbstacks, "task_samples": task_samples, "task_waits": task_waits, "waits": waits, "http_errors": http_errors, "tools": tools, "rollouts": rollouts, "meta": meta, "health_probes": health_probes, "spans": spans, "requests": requests, "steps": steps, "series": series, "flames": flames, "kernels": kernels}

    # ---------------------------------------------------------------------------------------------------------------------
    # Summary
    # ---------------------------------------------------------------------------------------------------------------------
    steady = [s for s in steps if not s["warmup"] and not s["profiled"]]
    summ = {"steps_total": len(steps), "steady_steps": len(steady)}
    if steady:
        tot = sum(s["duration_s"] for s in steady)
        parts = ("wait_data_s", "collate_s", "forward_s", "backward_s", "clip_s", "optimizer_s", "sync_s", "log_s")
        summ["mean_step_s"] = round(tot / len(steady), 3)
        summ["mean_split_s"] = {p: round(sum(s[p] or 0 for s in steady) / len(steady), 3) for p in parts}
        accounted = sum(summ["mean_split_s"].values())
        summ["mean_split_s"]["unaccounted"] = round(summ["mean_step_s"] - accounted, 3)
        summ["trainer_wait_data_pct"] = round(100 * sum(s["wait_data_s"] for s in steady) / tot, 1)
        a, b = steady[0]["t0"] + T0, steady[-1]["t1"] + T0
        paused_in = sum(max(0.0, min(y, b) - max(x, a)) for x, y, _ in paused)
        summ["vllm_paused_pct"] = round(100 * paused_in / (b - a), 1)
        gen = [r for r in done.values() if a <= r["t1"] <= b]
        summ["generated_tok_per_s"] = round(sum(r["c"] for r in gen) / (b - a), 1)
        rewarded = [s["reward_mean"] for s in steady if s["reward_mean"] is not None]  # no group scored -> no reward logged
        summ["rewards_mean_steady"] = round(sum(rewarded) / len(rewarded), 4) if rewarded else None
        summ["steps_without_reward_logged"] = len(steady) - len(rewarded)
        ticks = [b - a for a, b in zip(ts, ts[1:])]
        summ["sampler_mean_interval_s"] = round(sum(ticks) / len(ticks), 2) if ticks else None
    pulled = len(samples)
    summ["samples_pulled"] = pulled
    summ["stale_dropped"] = sum(1 for s in samples if s["stale"])
    summ["stale_drop_rate_pct"] = round(100 * summ["stale_dropped"] / max(pulled, 1), 1)
    fates = collections.Counter(q[7] for q in requests)
    summ["request_fates"] = {"trained": fates[0], "dropped_stale": fates[1], "dropped_other": fates[2], "unfinished": fates[3]}
    summ["groups_zero_std_dropped_pct"] = round(100 * sum(not g["kept"] for g in groups) / max(len(groups), 1), 1)
    if kernels:
        summ["kernel_by_category_ms"] = kernels["by_category"]
        summ["top5_kernels"] = [(k["name"][:90], k["category"], k["cuda_ms"]) for k in kernels["top"][:5]]
    summ["flames"] = flame_status
    # the rollout side's CPU in cores: the rollout child and its session worker processes (capture/workers.py), summed
    ro = {p: [x / 100 if x is not None else None for x in v["cpu_pct"]] for p, v in series["proc"].items() if p.startswith("rollout")}
    tot = [sum(x or 0 for x in xs) for xs in zip(*ro.values()) if any(x is not None for x in xs)]
    if tot:
        summ["rollout_cpu_cores"] = {"mean": round(statistics.mean(tot), 2), "peak": round(max(tot), 2),
                                     "by_process_mean": {p: round(statistics.mean(x for x in v if x is not None), 2) for p, v in ro.items() if any(x is not None for x in v)}}  # fmt: skip
    if probes:
        def _lat_in(a, b):
            v = [p["lat"] if p["lat"] is not None else 30.0 for p in probes if a <= p["t"] <= b]
            return v
        long_p = [p for p in pauses if p["t1"] - p["t0"] > 5]
        short_p = [p for p in pauses if p["t1"] - p["t0"] <= 5]
        lv = [x for p in long_p for x in _lat_in(p["t0"], p["t1"])]
        sv = [x for p in short_p for x in _lat_in(p["t0"] - 5, p["t1"] + 5)]
        allv = sorted(p["lat"] if p["lat"] is not None else 30.0 for p in probes)
        summ["health_probe"] = {
            "count": len(probes), "failed": sum(p["lat"] is None for p in probes),
            "all_median_s": quantile(allv, 0.5), "all_p99_s": quantile(allv, 0.99), "all_max_s": allv[-1],
            "long_pauses": len(long_p), "during_long_pause_median_s": quantile(lv, 0.5), "during_long_pause_max_s": max(lv, default=None),
            "around_short_pause_median_s": quantile(sv, 0.5), "around_short_pause_max_s": max(sv, default=None),
        }
    summ["series_last_t"] = series["t"][-1] if series["t"] else None
    summ["series_points"] = len(series["t"])


    def _null_frac(obj, prefix=""):
        out = {}
        if isinstance(obj, dict):
            for k, v in obj.items():
                out.update(_null_frac(v, f"{prefix}{k}/"))
        elif isinstance(obj, list) and obj:
            out[prefix.rstrip("/")] = round(sum(x is None for x in obj) / len(obj), 3)
        return out


    summ["series_null_frac"] = {k: v for k, v in _null_frac({k: v for k, v in series.items() if k != "t"}).items()}
    if http_summ:
        summ["http_errors"] = http_summ
    if waits:
        summ["waits"] = {"count": waits["count"], "total_s": waits["total_s"], "top": waits["groups"][:5]}
    if task_wait_summ:
        summ["task_waits"] = task_wait_summ
    if auto_summ:
        summ["auto_capture"] = {k: v for k, v in auto_summ.items() if k != "k"}
    if lag_recs:
        lags = [v for v in queue["loop_lag_s"] if v is not None]
        summ["loop_lag_s"] = {"max": max(lags, default=None), "p99": sorted(lags)[int(0.99 * (len(lags) - 1))] if lags else None}
    if tool_summ:
        summ["tools"] = tool_summ
    if sbx is not None:
        summ["sandbox"] = sbx["summary"]
    meta["summary"] = summ

    if cap:
        meta["capture"] = {"hooks": cap.get("hooks"), "collectors": cap.get("collectors"), "complete": os.path.exists(os.path.join(RAW, "end.json")),
                           "loop_hooks": next((r["status"] for r in rollout if r["k"] == "hooks"), None),
                           "hook_errors": sum(r.get("hook_errors") or 0 for recs in [*trainer.values(), rollout] for r in recs if r["k"] == "overhead")}
    return run, summ

