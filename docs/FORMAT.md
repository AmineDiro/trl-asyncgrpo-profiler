# Formats

Two formats: the capture directory that processes write during training, and the `.agprof` bundle the viewer reads.

## Capture directory

Written during the run. Built for one property: whatever happens to the job, what was written so far can still be built.

```
profiles/qwen-4gpu/
  run_id                  written by the first process to arrive: which run this directory belongs to. A directory
                          that holds another run is never reused; the next run goes to profiles/qwen-4gpu.1
  capture.json            written once on enter by rank 0: name, model, config, versions, hook status, collector settings
  trainer_r0.jsonl        one file per process, append only (plus a .pid file each, used to name processes)
  trainer_r1.jsonl
  rollout.jsonl
  rollout_w<k>.jsonl      a session worker process the rollout child spawned (TRL's `session_processes`): its sessions'
                          records, `ro` = `ep:<episode id>`, the rollout whose `rollout` record has that `rid`
  <lane>.<pid>.<n>.pyspy  py-spy dumps of event-loop stalls, appended by each process's companion (an OpenEnv
                          server's go under ext/)
  ext/envsrv-<host>-<pid>.jsonl  an OpenEnv server under `agprof exec --out`: sandboxes, trials, model calls, and what its
                          sandboxes' in-box kit read back (commands, processes, clock brackets) (docs/SANDBOX.md)
  ext/gpu-<host>-<pid>.jsonl  any command under `agprof exec --out` on a GPU host: its job's GPUs (UUID, NVML
                          samples, pids), for a vLLM in a job of its own whose GPU the trainer's sidecar cannot see
  ext/stacks/*.txt        py-spy chunks of sampled sandboxes (AGPROF_SANDBOX_STACKS), named by the `istk` records
  telemetry.jsonl         sidecar: GPU, process, host, vLLM samples
  health_probe.jsonl      sidecar: /health probe
  processes.jsonl         sidecar: pid -> role, each time the process set changes
  sampler_status.json     sidecar: GPUs, driver, which NVML counters work, ptrace scope, py-spy binary
  vllm_args.txt           sidecar: the `vllm serve` command line it found
  pyspy.json, flame_<proc>.txt, pyspy_<proc>.log   py-spy window and collapsed stacks
  torch_trace_r0.json.gz  torch.profiler trace
  sidecar.log, build.log
  end.json                written on a clean exit; missing means the run was interrupted
```

Rules:

- One writer per file. No locks between processes.
- Each line is one JSON object with a kind `k` and wall-clock times: `span`, `req0`, `req`, `group`, `sample`, `q`, `log`, `pid`, `hooks`, `overhead`. Same records as the prototype, plus `hooks` (which hook points were found).
- The rollout log also holds what rollouts do between requests:
  - `rollout`: one per `generate_one`: `id`, `g` (group), `t0`, `t1`, `reqs` (its request ids), `ok`.
  - `tool`: one call: `name`, `tq` (asked for), `t0` (started running), `t1` (done), `ok`, `ro` (rollout id), `g`, `turn`, `a` (attributes or null). Attributes set by the capture: `src` (`tool` for a stock tool call, `thread`, `http`, `subprocess`, `reward`, `env`; absent on a manual span), `pool` and `slots` (the semaphore held during a thread call), `error`, `tool` (the stock tool call the record was made inside), `nested` (an automatic record inside a wrapped call, or a span inside a span), `outer` (a wrapper whose call a manual span describes), `inner` and `inner_wait_s` (on a wrapper: how many records were made inside, and how long they waited). A record marked `nested` or `outer` adds to no total; `inner_wait_s` of a wrapper counts as waiting.
  - `tool_limit`: `pool`, `n`: the size of a pool, written when a call first uses it (`auto: true`) or by `set_tool_limit`.
  - `wait`: one wait of 5 ms or more inside a rollout: `what` (`Semaphore`, `Lock`, `Condition`, `Queue.get`, `Queue.put`), `site`, `n` (initial permits), `t0`, `t1`, `waiters`, `ro`, `g`, `turn`.
  - `lag`: `t0`, `t1`: the event loop was blocked for this long.
  - `stall`: the same stall as a `lag`, from the heartbeat's watchdog thread: the loop thread's stacks and running task during the stall and how the thread spent it. Fields in [Stall records](#stall-records).
  - The log of the OpenEnv server ([SANDBOX.md](SANDBOX.md#the-openenv-server)), `ext/envsrv-<host>-<pid>.jsonl`, has `lag` and `stall` too, `lcpu` (`t0`, `t1`, `cpu`: CPU seconds of the loop's thread, once a second) and `srvstk` (its own py-spy run).
  - `auto`: every 2 s, the automatic capture's layer status and counters (`records`, `dropped_rate_cap`, `dropped_global_cap`, `skipped_under_manual_span`, `skipped_trl_tool`, `hook_errors`, `not_restored`, ...) and `cost_s`, the time spent in its hooks. The builder keeps the last one.
  - `http_err`: one failed attempt inside TRL's `_retry`.
- Writers buffer and flush at least every 2 s. A crash loses at most the last 2 s of one process.
- The builder ignores a last line that does not parse, and any file that is missing. A part of the build that fails (the kernel trace, the CPU stacks, the tool tables) is left out and named in the manifest's `capture.build_problems` (`agprof check` lists it as a note); a directory with no span from trainer rank 0 is an error.
- When the bundle is written, every string value is scrubbed: absolute paths under the usual roots and the home directory's root become `<path>`, the host name becomes `node`, the user name is replaced where it is a path component. `meta.config` holds the non-default training arguments that are numbers or booleans, plus text for a short list of keys (`optim`, `lr_scheduler_type`, ...); the values after a `vllm serve` flag whose name ends in key, token, secret or password are replaced by `<redacted>`. Paths inside `http://` URLs are kept. This is a filter for the common cases, not a guarantee: read a bundle before publishing it.
- Not built yet: rotation for long runs (close a file and open `rollout.0003.jsonl` every 64 MB, compress closed files). Today each process writes one file for the whole run.

Measured on one 60-step run (4 GPUs, about 5,400 requests, 11 minutes): the trainer log grows about 25 KB per step, the rollout log 28 KB per step, telemetry 7 KB per second. The torch.profiler trace of two steps is 25 MB and is the largest file by far. It is read by the builder and not copied into the bundle.

### Stall records

| field | what |
|---|---|
| `t0`, `t1` | the stall, as in its `lag` record |
| `loop` | `asyncio` or `uvloop` |
| `win`, `cpu`, `rq` | the window the counters cover, and the loop thread's seconds on a CPU and waiting for a core in it; the rest of `win` is off CPU (sleep, blocking I/O, the GIL or a lock) |
| `oth` | CPU seconds the process's other threads used in the window |
| `busy` | [thread name, seconds on CPU] of the busiest other thread, from the first sample to the end |
| `n`, `stacks` | samples, and [stack, b, f, samples] per distinct stack: frames `name (path:line)` root to leaf, `;`-separated; `b` how many outer frames are the loop's own (the frames the heartbeat runs under), so the running callback is the rest; `f` the index of the callback's innermost frame outside the standard library and this package (-1: none) |
| `tasks` | [label, samples]: the running task's name and its coroutine chain, outermost first (`Task-12: Trial.run > Env.exec`), or `no task` for a plain callback |
| `spy` | [py-spy file, beat]: where the companion's dump of this stall is, if it took one |
| `lt` | the loop thread as [native id, Python ident]: py-spy prints one or the other |
| `gc` | the garbage collector's collections per generation, from the last `due` the watchdog reached on time to the record |

## Bundle: `.agprof`

A zip file. One file per run, so it can be attached, uploaded and dropped on a page. A zip because its directory is at the end of the file and each entry can be read alone: the viewer never has to read the whole file, whether it comes from disk (`File.slice`) or over HTTP (Range requests). Browsers inflate entries natively (`DecompressionStream("deflate-raw")`), so the viewer needs no zip library.

```
manifest.json             small, read first
overview.bin              the whole run, downsampled
steps.json                per-step summary table
spans/0000.bin ...        detail, one entry per chunk
spans/attrs.json          the spans' extra attributes (tokens, bytes, ...), indexed from the `attr` column
requests/0000.bin ...
series/0000.bin ...
series/extra.json         anything under series that is not a per-sample list of numbers
flames/<proc>.json        collapsed stacks
kernels.json              GPU kernel view
extra/<key>.json          other parts of the run, e.g. extra/health_probes.json, extra/tools.json, extra/rollouts.json,
                          extra/waits.json (waits grouped by what was waited on), extra/http_errors.json,
                          extra/task_waits.json, extra/task_samples.json (columns of each: docs/TOOLS.md, "In the bundle"),
                          extra/sandboxes.json, extra/sbcmds.json, extra/sbprocs.json, extra/sbstacks.json (docs/SANDBOX.md, "In the bundle"),
                          extra/loop_stalls.json (the rollout worker's `stall` records, each with `dump` (every thread from the py-spy dump,
                          loop thread first), `pd` (seconds from the stall's start to py-spy's start, and how long it
                          took), `gil` and `gst` (the thread holding the GIL when it isn't the loop thread, and its
                          stack); the OpenEnv server's are in extra/envsrv.json)
extra/<key>/part-NNNN.json an extra over 48 MB of JSON, in parts: its `extras` entry is then {"parts": [...]}; every list
                          is cut into one slice per part, in order, the other keys are in the first part, and joining
                          the lists of the parts end to end gives the extra back (bundlefile.split_parts / join_parts)
extra/teams/detail-NNNN.json the teams' per-call detail (build/teams.py: split_teams), a few MB each: `extra/teams.json` is
                          the index the viewer loads with the run (team rows, summary, CPU, stacks, `detail`: each chunk's
                          entry and team range [t0, t1)); a chunk holds `seg`, `calls`, `toks`, `execs`, `cmds`, `board`
                          and `box_spy` for its teams, its indexes local to it. A bundle built before the split has all of
                          it in `extra/teams.json`, with no `detail`
extra/teams/rows-NNNN.json each team's `rounds`, `agents` and `boxes` (its boxes' CPU), one list per team of detail chunk
                          NNNN's range, named by the chunk's `rows`: read with the chunk when a team is opened
extra/teams/{cpu,stacks}.json the CPU samples and the rollout worker's stacks, named in the index's `more`: read by the
                          views that draw them; extra/teams/stacks_all.json, the worker's stacks summed over the
                          capture for the overview's flame (`more.stacks_all`). With these out (build/teams.py: lean_teams) the index keeps per team the
                          counts the overview shows (`n_rounds`, `n_agents`, `n_model`, `tails`) and `box_cpu` (the CPU
                          sampler's clock), so the All teams overview opens from the index alone (dp3: 2,318 teams,
                          ~380 KB). A bundle built before has them in the index, with no `more`
extra/tools/NNNN.bin      the tool table's number columns (`tq`, `t0`, `t1`, `name`, `ro`, ...: every column that is a list of
                          plain numbers), laid out like a section's `.bin` chunk; the rest of the table (`names`, `attrs`,
                          `limits`, and any column with a null) stays in `extra/tools.json`. Its `extras` entry is then
                          {"json": "extra/tools.json", "cols": [{"name", "dtype"}], "chunks": [{"entry", "rows"}]}: the viewer
                          lays typed arrays over the chunks, so a million calls cost no parsing. `attrs` holds each distinct
                          attribute object once, `attr` indexes it (bundlefile.write_extra)
extra/tools_overview.json what the Tools view's Overview draws when the page opens, so it opens without the call table
                          (build/tools_overview.py, the same numbers the viewer computes): for the steady window
                          (`window`), the by-tool table, the rollouts' time shares, the 15 longest waits with what each
                          waited behind, the slowest rollouts; with the table's `names`, `limits`, size `n` and the calls
                          that take every slot (`excl`). Any other window, the slot rows and the other tabs read the table
extra/loop_stalls/dump-NNNN.json each loop stall's py-spy dump of every thread, `dump_rows` stalls per chunk, named in the
                          extra's `dumps`: read when a stall's dump is opened. A stall keeps the dump's first row (the
                          loop thread) and its length `nd`
extra/sandbox_overview.json what the Sandboxes view's All rollouts list draws when it opens, so it opens without the call
                          table (build/sandbox_overview.py, the viewer's numbers, for sandboxes seen from outside: no
                          `sbcmds`): the list's `head` with the phases summed for the page's finding (`head.sum`); per
                          rollout its phases in seconds, phase extents, agent-run split, command and model-call counts
                          (extra/sandbox_overview/rows.json, named by `ros`, read when the view opens); the sandboxes
                          lane sampled at 2,048 instants
                          (`lane`) and the lane's steps in time chunks (`steps`: [{"entry", "t0"}], each
                          extra/sandbox_overview/steps-NNNN.json, read for a zoomed window). One rollout and the details
                          read the tables
extra/page_overview.json  what the page draws when it opens, so it opens without the full series and the requests
                          (build/page_overview.py): `samples`, the series in about 2,048 buckets of consecutive samples,
                          each the highest of its samples; and for the window the page opens on and for the whole run
                          (`wins`) each series' mean and peak, each vLLM engine's idle seconds, the queue's empty share and
                          the request stats (count, tokens, fates, latency quantiles, by engine); requests in flight at
                          each bucket (`infl`); for the Requests view, a sample of the opening window's requests, all and
                          by engine (extra/page_overview/requests.json, named by `reqv`). Any other window, a zoom, and
                          the views of samples read the full series and requests
findings.json             optional, hand-written findings (a findings.json in the capture dir is picked up by the build)
```

The viewer reads an extra only when a view needs it, never ahead, so over a slow link nothing queues in front of what is
on screen. A teams run paints its All teams overview from the manifest and the teams index alone, then reads the
spans, the page overview and the small extras for the rest of the page (dp3: about 1 MB); any other run opens at the
cost of those plus its first view's extra. `agprof view` serves a bundle written
in an older layout (one large `extra/teams.json`, a teams index with no `more`, an extra over 48 MB in one member, a
tool table all JSON, no tools, sandbox or page overview) after
rewriting it once to the current one (bundlefile.upgrade_bundle), cached in `~/.cache/agprof/upgraded/` by path, size and
modification time; the bundle itself is never changed.

Capture records behind the tool and task tables, in `rollout.jsonl`: `tool` (a call: `tq`, `t0`, `t1`, `ro`, `g`, `turn`, `sub`, `a`), `twait` (a task wait: `site`, `t0`, `t1`, `ro`, `g`, `sub`, `src` span or sampled, `tn` the task's name when it has no index), `tname` (`ro`, `sub`, `name`: the asyncio task name the user gave a rollout task, or the agent named with `actor(name)`, which has one index in the rollout whatever task or thread its records come from; written once per index), `tool_limit` (`pool`, `n`, `auto`), `tasks` (the sampler's counts per place). `extra/rollouts.json` carries the names as `names`, one `{task index: name}` object or null per rollout, and `gen_sub`, the index of each generation request; `extra/sandboxes.json` carries `sub`, the index of the agent a sandbox was tracked for (`track(..., actor=)`), null when none. A reader must accept bundles without these fields.

No zip64, no encryption, no entry over 64 MB. `agprof check` verifies the entry sizes, that every entry named in the manifest exists and passes its CRC (the viewer does not check CRCs: a corrupt entry fails to inflate or parse), that rows are sorted by time, and lists series with many missing samples.

### manifest.json

Everything the run index and the first screen need. Target size: under 50 KB (the series section lists one column per signal, which is most of it).

```jsonc
{
  "format": 1,                       // the viewer refuses a higher version with a clear message
  "meta": {                          // name, t0_unix, duration_s, model, dataset, hardware, versions, config, gpus,
    ...                              // processes, notes, the builder's summary numbers, optional findings
  },
  "summary": {                       // the run's row in the index, over the steady window
    "name": "...", "label": "...", "date": "2026-12-01 10:02", "trl": "39a92dee8+pr8677", "steps": 60, "wall_s": 685,
    "step_mean": 9.5, "step_median": 8.6, "busy": 0.47, "wait": 0.44, "pause_wait": 0.004, "pause_max": 0.11,
    "stale_tok": 0.05, "tok_s": 52000, "samples_min": 425, "sync": "full"
    // "sync": "lora_adapter" when the adapter is synced alone: pause_wait and pause_max then cover the whole sync
  },
  "capture": {
    "complete": true,                // false when end.json is missing
    "collectors": {"spans": "ok", "requests": "ok", "telemetry": "ok", "kernels": "ok", "health_probe": "ok",
                   "flames": {"trainer_r0": {"ok": true, "samples": 31000}, "vllm_api_0": {"ok": false, "log": "..."}}},
    "hooks": {"clip": "missing: _clip_grad_norm"},    // only hooks that did not attach
    "hooks_ok": ["backward", "fetch", "forward", "loop.requests", ...],
    "hook_errors": 0,
    "overhead": {"trainer_r0": {"span_logging_s": 0.41, "records": 9120}},
    "profiled_steps": [45, 46],      // steps slowed by torch.profiler, excluded from the summary
    "build_problems": {}             // section -> error, for a section the builder could not write
  },
  "dict": {"lanes": ["rollout", "trainer_r0", "trainer_r1", "vllm_0"], "names": ["backpressure", "backward", ...]},
  "sections": {
    "overview": {"entry": "overview.bin", "buckets": 4096, "cols": [{"name": "lane/trainer_r0/forward", "dtype": "u8"}, ...]},
    "spans":    {"cols": [...], "chunks": [{"entry": "spans/0000.bin", "rows": 6108, "t0": 0.9, "t1": 684.0}],
                 "attrs": "spans/attrs.json", "max_span_s": 21.3},
    "requests": {"cols": [...], "chunks": [...]},
    "series":   {"cols": [...], "chunks": [...], "extra": "series/extra.json"},
    "steps":    {"entry": "steps.json", "rows": 60},
    "flames":   {"trainer_r0": {"entry": "flames/trainer_r0.json", "window": [212.0, 271.5], "rate_hz": 100}},
    "kernels":  {"entry": "kernels.json", "window": [300.1, 318.9]}
  },
  "extras": {"health_probes": "extra/health_probes.json"}
}
```

`agprof view` and the Hub index add `sandboxes`, `rollouts` and `commands`, counted from the bundle's extras, to the row of a run with sandboxes.

A section that was not captured is absent from `sections`. The viewer treats absence as "not captured".

### Column entries (`.bin`)

Spans, requests and series are tables of numbers. Each entry is the columns laid end to end as little-endian typed arrays, each column padded to a multiple of 8 bytes. The manifest gives each column's name and dtype; with the chunk's `rows` that fixes every offset, and the padding lets the viewer lay typed arrays straight over the inflated buffer.

| Section | Columns |
|---|---|
| spans | `t0` f64, `t1` f64, `lane` u8, `name` u8 (both index into `dict`), `step` i32, `attr` u32 (1-based index into `spans/attrs.json`, 0 = none) |
| requests | `t0` f64, `t_first` f64, `t_done` f64, `server` i32, `prompt_tokens` i32, `completion_tokens` i32, `version` i32, `fate` i32 (0 trained, 1 dropped stale, 2 dropped other, 3 unfinished) |
| series | `t` f64, then one f32 column per signal, named by its path (`gpu/0/util`, `proc/rollout/cpu_pct`, `vllm/0/running`, `queue/depth`, ...) |

A missing integer is -2^31. Missing samples are `NaN`. They are never written as 0. A missed `/metrics` scrape drawn as zero looked like vLLM stopping in the prototype.

Times are seconds since `meta.t0_unix`.

### overview.bin

The whole run in a fixed number of buckets (4,096), whatever its length. This is what makes a long run open as fast as a short one.

- For each lane and bucket: the fraction of the bucket spent in each of that lane's states (u8, 0 to 255), columns `lane/<lane>/<state>`.
- For each series and bucket: min, max, mean (f32), columns `series/<signal>/min|max|mean`. Drawing min and max keeps spikes visible after downsampling, which a plain mean would hide.
- For requests: count started, count done, tokens generated per bucket.

The builder writes the overview today; the viewer does not draw from it yet (see VIEWER.md).

### Chunks

Detail sections are split into chunks of consecutive rows (rows are sorted by start time): at most 250,000 spans or requests, or 40,000 samples, per chunk. Each chunk records its first and last start time. The runs captured so far (about 11 minutes, 6,100 spans, 5,400 requests, 1,370 samples) fit in one chunk per section.

A span that crosses a chunk boundary is stored in the chunk where it starts; `max_span_s` in the manifest is the longest span, so a reader knows how far back to look.

## Versioning

`format` is an integer. New optional sections and columns do not change it: the viewer ignores what it does not know and reports what is absent. A change that makes old viewers draw wrong data bumps it. `agprof build` can always be rerun on a kept capture directory to produce the newest format.
