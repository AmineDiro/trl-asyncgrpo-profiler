# PSEUDOCODE. capture/sidecar.py and build/build.py


# ---------------------------------------------------------------------------------------------------------- sidecar
def sidecar_main(out, parent_pid, vllm_url, pyspy: "Steps | None", diag: bool):
    """One process next to the trainer. Samples everything that is not inside a Python process we hook."""
    nvml = init_nvml()                                  # GPU telemetry is skipped (and reported) if this fails
    tel = open_rotating(f"{out}/telemetry.jsonl")
    start_thread(health_probe, vllm_url, f"{out}/health.jsonl")       # /health on a new connection every 0.5 s
    start_thread(scrape_vllm_metrics, vllm_url)                       # own thread: a slow scrape must not delay sampling
    if diag: start_thread(api_server_diag, vllm_url, out)             # keep-alive probes, accept queue, conns per server

    spies = {}
    while pid_alive(parent_pid) and not exists(f"{out}/stop"):
        tick = time.time()
        procs = classify_processes(out)                 # lanes' pid records + command lines -> trainer_r0, rollout,
                                                        # vllm_api_<i>, vllm_engine_<i>; written to processes.jsonl on change
        tel.write(json_line({
            "t": tick,
            "gpu": sample_gpus(nvml),                   # util, mem, power, nvlink/pcie throughput, pids on each GPU
            "proc": sample_procs(procs),                # cpu %, rss, threads
            "host": sample_host(),                      # cpu, mem, net
            "vllm": latest_scrape_or_none(),            # None when the scrape missed: the builder writes NaN, not 0
        }))
        step = current_step(out)                        # last step marker written by rank 0's callback
        if pyspy and step is not None and pyspy.first <= step < pyspy.last and not spies:
            for lane in ("trainer_r0", "rollout", "vllm_api_0", "vllm_engine_0"):
                spies[lane] = start_pyspy(procs.get(lane), f"{out}/flame_{lane}.txt")   # logs "no permission" and moves on
        if spies and step is not None and step >= pyspy.last:
            stop_pyspy(spies)
        sleep_until(tick + 0.5)
    stop_pyspy(spies); tel.close()


# ------------------------------------------------------------------------------------------------------------ build
def build_bundle(capture_dir, bundle_path, also_json=False):
    """capture dir -> .agprof. Every section is built alone: one that fails is left out and named in the manifest."""
    cap = read_json(f"{capture_dir}/capture.json")
    t0 = cap["t0_unix"]
    records = {lane: read_jsonl_tolerant(files) for lane, files in rotated_files(capture_dir)}   # drops a broken last line

    built, problems = {}, {}
    for name, fn in [("spans", build_spans), ("requests", build_requests), ("series", build_series),
                     ("steps", build_steps), ("flames", build_flames), ("kernels", build_kernels)]:
        try:
            built[name] = fn(capture_dir, records, t0)      # tables as numpy column dicts, or None if nothing captured
        except Exception as e:
            problems[name] = repr(e)

    duration = max_time(built)
    chunk_s = pick_chunk_seconds(built, target_bytes=2 << 20)
    with ZipWriter(bundle_path + ".tmp") as z:              # written to .tmp then renamed: no half-written bundle
        sections = {}
        for name in ("spans", "requests", "series"):
            if built.get(name) is None: continue
            chunks = []
            for i, (a, b, table) in enumerate(split_by_time(built[name], chunk_s)):
                entry = f"{name}/{i:04d}.bin"
                z.write(entry, pack_columns(table))         # little-endian typed arrays end to end, deflate
                chunks.append({"entry": entry, "t0": a, "t1": b, "rows": len(table)})
            sections[name] = {"chunk_s": chunk_s, "chunks": chunks, "cols": schema_of(built[name]),
                              "max_span_s": longest(built[name])}
        z.write("overview.bin", pack_columns(make_overview(built, duration, buckets=4096)))
        sections["overview"] = {"entry": "overview.bin", "buckets": 4096, "cols": overview_schema(built)}
        z.write_json("steps.json", built.get("steps") or [])
        for proc, flame in (built.get("flames") or {}).items():
            z.write_json(f"flames/{proc}.json", flame)
        if built.get("kernels"): z.write_json("kernels.json", built["kernels"])
        if exists(f"{capture_dir}/findings.json"): z.copy(f"{capture_dir}/findings.json", "findings.json")

        z.write_json("manifest.json", {
            "format": 1,
            "meta": make_meta(cap, records, duration),
            "summary": summarize(built, exclude_steps=profiled_steps(cap)),
            "capture": {
                "complete": exists(f"{capture_dir}/end.json"),
                "collectors": collector_status(cap, built, problems),
                "hooks": {k: v for k, v in all_hook_status(cap, records).items() if v != "ok"},
                "hook_errors": sum_hook_errors(records),
                "overhead": overhead_of(records),
                "profiled_steps": profiled_steps(cap),
            },
            "dict": dictionaries(built),
            "sections": sections,
        })
    rename(bundle_path + ".tmp", bundle_path)


def make_overview(built, duration, buckets):
    """Fixed-size picture of the run. Lanes: fraction of each bucket per state. Series: min, max, mean per bucket."""
    edges = linspace(0, duration, buckets + 1)
    out = {}
    for lane, spans in group_by_lane(built["spans"]):
        for state in states_of(lane):
            out[f"lane.{lane}.{state}"] = to_u8(overlap_fraction(spans[state], edges))
    for sig, (t, v) in signals(built["series"]):
        out[f"{sig}.min"], out[f"{sig}.max"], out[f"{sig}.mean"] = bucket_min_max_mean(t, v, edges)   # NaN if no sample
    out["req.started"], out["req.done"], out["req.tokens"] = bucket_requests(built["requests"], edges)
    return out
