# Formats

Two formats: the capture directory that processes write during training, and the `.agprof` bundle the viewer reads.

## Capture directory

Written during the run. Built for one property: whatever happens to the job, what was written so far can still be built.

```
profiles/qwen-4gpu/
  capture.json            written once on enter: name, t0, config, versions, GPUs, hook status, collector settings
  trainer_r0.jsonl        one file per process, append only
  trainer_r1.jsonl
  rollout.jsonl
  telemetry.jsonl         sidecar: GPU, process, host, vLLM samples
  health.jsonl            sidecar: /health probe
  processes.jsonl         sidecar: pid -> role, each time the process set changes
  flame_<proc>.txt        py-spy collapsed stacks
  torch_trace_r0.json.gz  torch.profiler trace
  sidecar.log, pyspy_<proc>.log
  end.json                written on a clean exit; missing means the run was interrupted
```

Rules:

- One writer per file. No locks between processes.
- Each line is one JSON object with a kind `k` and wall-clock times: `span`, `req0`, `req`, `group`, `sample`, `q`, `log`, `pid`, `overhead`. Same records as the prototype.
- Writers buffer and flush at least every 2 s. A crash loses at most the last 2 s of one process.
- The builder ignores a last line that does not parse, and any file that is missing.
- Long runs: a file is closed and a new one opened (`rollout.0003.jsonl`) every 64 MB. Closed files are compressed by the sidecar. The builder reads them in order.

Measured on one 60-step run (4 GPUs, about 5,400 requests, 11 minutes): the trainer log grows about 25 KB per step, the rollout log 28 KB per step, telemetry 7 KB per second. The torch.profiler trace of two steps is 25 MB and is the largest file by far. It is read by the builder and not copied into the bundle.

## Bundle: `.agprof`

A zip file. One file per run, so it can be attached, uploaded and dropped on a page. A zip because its directory is at the end of the file and each entry can be read alone: the viewer never has to read the whole file, whether it comes from disk (`File.slice`) or over HTTP (Range requests). Browsers inflate entries natively (`DecompressionStream("deflate-raw")`), so the viewer needs no zip library.

```
manifest.json             small, read first
overview.bin              the whole run, downsampled
steps.json                per-step summary table
spans/0000.bin ...        detail, one entry per time chunk
requests/0000.bin ...
series/0000.bin ...
flames/<proc>.json        collapsed stacks
kernels.json              GPU kernel view
findings.json             optional, written by hand or by `agprof annotate`
```

No zip64, no encryption, no entry over 64 MB. `agprof check` verifies this.

### manifest.json

Everything the run index and the first screen need. Target size: under 50 KB.

```jsonc
{
  "format": 1,                       // the viewer refuses a higher major version with a clear message
  "meta": {                          // same content as the prototype's meta
    "name": "qwen-4gpu", "t0_unix": 1764500000.0, "duration_s": 685.1,
    "model": "...", "hardware": "...", "versions": {"trl": "...", "vllm": "...", "torch": "..."},
    "config": {...}, "gpus": [...], "processes": [...]
  },
  "summary": {                       // headline numbers for the index card, computed by the builder
    "steps": 60, "step_s_mean": 9.5, "samples_per_min": 425, "stale_frac": 0.05,
    "trainer_computing": 0.47, "trainer_waiting": 0.44, "gen_tps": 52000, "worst_pause_s": 0.11
  },
  "capture": {
    "complete": true,                // false when end.json is missing
    "collectors": {"spans": "ok", "pyspy": "off", "kernels": "ok", "vllm_metrics": "ok", "diag": "off"},
    "hooks": {"clip": "missing: AsyncGRPOTrainer._clip_grad_norm"},   // only hooks that did not attach
    "hook_errors": 0,
    "overhead": {"trainer_r0": {"span_logging_s": 0.41, "records": 9120}, ...},
    "profiled_steps": [30, 31]       // steps slowed by torch.profiler, excluded from the summary
  },
  "dict": {"lanes": ["trainer_r0", "trainer_r1", "rollout", "vllm_0"], "names": ["wait_data", "forward", ...]},
  "sections": {
    "overview": {"entry": "overview.bin", "buckets": 4096, "cols": [...]},
    "spans":    {"chunk_s": 600, "chunks": [{"entry": "spans/0000.bin", "t0": 0, "t1": 600, "rows": 5310}, ...], "cols": [...]},
    "requests": {...}, "series": {...},
    "flames":   {"trainer_r0": {"entry": "flames/trainer_r0.json", "window": [212.0, 371.5], "rate_hz": 100}},
    "kernels":  {"entry": "kernels.json", "window": [300.1, 318.9]}
  }
}
```

A section that was not captured is absent from `sections`. The viewer treats absence as "not captured".

### Column entries (`.bin`)

Spans, requests and series are tables of numbers. Each entry is the columns laid end to end as little-endian typed arrays. The manifest gives each column's name and dtype; with the chunk's `rows` that fixes every offset. The viewer wraps the inflated buffer in typed arrays without parsing anything.

| Section | Columns |
|---|---|
| spans | `t0` f64, `t1` f64, `lane` u8, `name` u8 (both index into `dict`), `step` i32 (-1 = none), `attr` u32 (index into a small JSON side table in the same entry, 0 = none) |
| requests | `t0` f64, `t_done` f64, `server` u8, `prompt_tokens` u32, `completion_tokens` u32, `version` u32, `fate` u8 (0 trained, 1 dropped stale, 2 dropped other, 3 unfinished), `group` u32 |
| series | `t` f64, then one f32 column per signal (`gpu.0.util`, `proc.rollout.cpu_pct`, `vllm.0.running`, `queue.depth`, ...) |

Missing samples are `NaN`. They are never written as 0. A missed `/metrics` scrape drawn as zero looked like vLLM stopping in the prototype.

Times are seconds since `meta.t0_unix`.

### overview.bin

The whole run in a fixed number of buckets (4,096), whatever its length. This is what makes a long run open as fast as a short one.

- For each lane and bucket: the fraction of the bucket spent in each of that lane's states (u8, 0 to 255). The timeline colours a pixel by the largest fraction and can show the mix on hover.
- For each series and bucket: min, max, mean (f32). Drawing min and max keeps spikes visible after downsampling, which a plain mean would hide.
- For requests: count started, count done, tokens generated per bucket.

### Chunks

Detail sections are split by time. The builder picks one `chunk_s` for the run so that the largest chunk stays under about 2 MB compressed. The runs captured so far (about 11 minutes, 6,100 spans, 5,400 requests, 1,370 samples) fit in one chunk per section, so short runs cost one read per section, as today.

A span that crosses a chunk boundary is stored in the chunk where it starts; the manifest gives each section the length of its longest span (`max_span_s`) so the viewer knows how far back to look.

### Why not keep one `run.json`

It works at the current size (3 MB for 60 steps) and stops working with run length: it has to be downloaded and parsed whole before anything draws, and a run index over ten runs loads ten of them or needs a second, separately built index file. The bundle keeps the same content, and the manifest doubles as the index entry.

`agprof build --json` still writes the old `run.json` during the port, so both viewers can be compared on the same capture.

## Versioning

`format` is an integer. New optional sections and columns do not change it: the viewer ignores what it does not know and reports what is absent. A change that makes old viewers draw wrong data bumps it. `agprof build` can always be rerun on a kept capture directory to produce the newest format.
