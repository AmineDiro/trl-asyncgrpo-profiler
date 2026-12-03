# Roadmap

Written on 2026-12-01 from two independent code reviews of the library (one of `main`, one of the automatic-capture branch). It lists what has to be fixed before other people use the library, what comes next, and what should be deleted to keep it small. It also has a map of the code for new contributors.

## Where the library stands

The shape is sound: a base install with no dependencies, an import that loads no ML package, trainer-side hooks that are guarded and undone on exit, a bundle format with a stdlib reader, and a static viewer. It has been run on one cluster, by one user, with `logging_steps=1`, into a new output directory each time. Several things only worked under those conditions; the "Now" table says which are fixed. There is a CPU test suite (`tests/unit.sbatch`) and no CI.

## Where things are

| Area | Open first | What it does |
|---|---|---|
| Public API | `src/trl_asyncgrpo_profile/__init__.py` | Exports `tool_span` and friends (stdlib only) and, lazily, `profile` and `Steps` |
| Context | `capture/context.py` | `profile()`: probe, attach, swap the loop class, write `capture.json`, start the sidecar, build on exit |
| Trainer hooks | `capture/trainer_hooks.py` | Wraps on the trainer instance, the queue proxy, the step callback, torch.profiler start and stop |
| Rollout hooks | `capture/loop_hooks.py` | The `LoopHooks` mixin built in the spawned rollout worker, and the gauges thread |
| Tool spans | `capture/tools.py` | `tool_span`, `record_tool`, the context variables that tie a call to its rollout |
| TRL names | `capture/compat.py` | The table of TRL names the hooks touch, and `probe` |
| Record writer | `capture/spanlog.py` | Append-only JSONL writer that times itself |
| Sidecar | `capture/sidecar.py` | Separate process: NVML, psutil, vLLM `/metrics` and `/health`, py-spy |
| ptrace opt-in | `capture/ptrace.py`, `capture/inject/sitecustomize.py` | Lets py-spy attach; the second file is what `agprof exec` injects |
| Builder | `build/legacy.py` | Capture directory to run dict. One 930-line function ported from a one-off script |
| Tool tables | `build/tools.py` | Tool and rollout tables, tool summary |
| Automatic capture | `capture/auto.py` | The layers patched in the rollout child (threads, waits, lag, http, subprocess, tasks, wrap, sandbox) |
| Event-loop stalls | `capture/stalls.py`, `build/stalls.py` | Heartbeat watchdog, py-spy companion, stall records; joining dumps to stalls |
| `agprof exec --out` | `capture/exec_trainer.py`, `capture/inject/sitecustomize.py` | Wraps `Trainer.__init__` so each `train()` runs inside `profile()` |
| Sandboxes | `capture/sandbox*.py`, `capture/sandbox_kit/`, `build/sandbox.py` | Harbor/OpenEnv hooks, the in-box kit, box stacks, sandbox tables |
| Bundle writer | `build/bundle.py` | Run dict to zip: columns, chunks, overview, manifest, scrub, index row (needs numpy) |
| Bundle reader | `bundlefile.py` | Stdlib read, check, annotate |
| CLI | `cli.py` | All commands and the `view` HTTP server, with lazy imports |
| Hub | `hub.py` | Dataset repo push and pull, static Space push |
| Viewer data layer | `viewer/reader.js` | Zip reader and the bundle-to-run-object step |
| Viewer page | `viewer/core.js`, `story.js`, then `timeline.js`, `drill.js`, `tools.js`, `map.js`, `wire.js` | Drawing code, currently synced from the prototype by `tools/port_viewer.py` |
| Formats | `docs/FORMAT.md` | Capture directory and bundle layout |

## Now: before telling people to use it

| # | Item | Why | Size | Status on 2026-12-01 |
|---|---|---|---|---|
| 1 | Refuse or rotate an existing capture directory on enter | A second run or a Slurm requeue into the same directory mixes two runs into one bundle with wrong numbers | S | Done: a directory that holds another run is never reused, the run goes to `<out>.1` (one node only). Tested on CPU. |
| 2 | Write step spans and stop torch.profiler from `on_step_end`, not from the `log` wrap | With `logging_steps` above 1 the bundle has a fraction of the steps, and the kernel profiler keeps recording | S | Done in code, not yet run on a GPU: needs one run with `logging_steps` above 1. |
| 3 | Replace the text-level `scrub()` with a walk over string values; redact secret-like vLLM flags; build `meta.config` from an allow-list | A short user name or a quoted path can corrupt a bundle's JSON; an API key on the vLLM command line would be published | M | Done. Tested on CPU. |
| 4 | Make `SpanLog.rec` never raise; guard the remaining unguarded hook bodies; attach hooks inside the `try` of `profile()` | A full disk must not be able to stop training | S | Done. Tested on CPU for the record writer and the automatic hooks; the trainer-side changes need a GPU run. |
| 5 | Pass rollout, group and turn explicitly to `record_tool` from the tool wrapper | Stock sync tools run in a pool thread that does not inherit the context, so their calls are not attributed to rollouts | S | Done: the tool wrapper runs sync tools inside a copy of the rollout's context. Tested on CPU with a copy of TRL's dispatch. |
| 6 | Isolate builder sections; a clear error when there are no rank-0 spans | One truncated trace or one missing field loses the whole bundle, including for interrupted runs | S | Done for the kernel trace, the CPU stacks, the tool tables, missing vLLM counters and telemetry ticks without `host`. Tested on CPU. |
| 7 | Fix tooltip double-decoding in the viewer; restrict `?run=` to the same origin or ask | A crafted bundle link can run script in a Space's origin | S | Tooltip text is escaped again and `?run=` from another origin asks first. Not covered by a browser test. The same two changes are still to be made in the prototype. |
| 8 | Probe the user's loop class before mixing in hooks; attach only what resolved; pass-through signatures | A TRL rename is reported as "ok" with no data; a signature change crashes the rollout worker | M | Done. The probe is tested on CPU; the pass-through signatures need a GPU run. |
| 9 | Automatic capture: fix the blockers found in review (process-pool executors, async callable rewards, failure isolation, double counting); default to the layers that have run under TRL | With automatic capture on by default these break training that works without the profiler | M | Done. `auto=True` is threads, waits and lag; http, subprocess and wrap are opt-in. Tested on CPU. |
| 10 | Capture fixtures and a pytest suite on CPU, run on every push | Nothing can be checked by a contributor today | M | Started: `tests/test_auto.py` and `tests/test_build.py` (36 tests, `tests/unit.sbatch`). No fixtures of real captures, no CI. |
| 11 | LICENSE, license field and classifiers, one place for the version, writer version in the manifest | Cannot be adopted without a license; a bundle should say what wrote it | S | Open. No license has been chosen. |
| 12 | Cut the docs to what exists; remove cluster paths and personal ids from tracked files | Plans read as features; the repo is public | S | Cluster paths and personal ids are out of the tracked files; the docs of the automatic capture and of the examples say what has run. The rest of the docs is not cut yet. |

Done already: every weight sync is recorded, not only the first (the per-step sync is a callback holding the original method), and the builder rebuilds missing sync spans from their parts.

## Next

| # | Item | Why | Size | Depends on |
|---|---|---|---|---|
| 13 | Rewrite `build/legacy.py` as small pure functions (spans, requests, steps, series, flames, kernels, meta); delete `tools/port_builder.py` | A 930-line generated function cannot be tested or reviewed; this is the largest maintenance cost | L | 10 |
| 14 | Delete prototype-only inputs and labels from the builder (`vllm.log`, `job.json`, `train_meta.json`, hard-coded model, dataset and "FSDP2" strings) | Dead code and wrong labels on other setups, for example a LoRA run labelled FSDP2 | S | 13 |
| 15 | One definition of the steady window and one summary, computed in the builder and read by `ls`, the index and the viewer | Three copies with two warm-up rules | S | 13 |
| 16 | Make the viewer owned by this repo: stop syncing from the prototype, delete `tools/port_viewer.py` | Edits here are overwritten by the next sync | M | |
| 17 | Tiny-model smoke test on one GPU with a real vLLM server, asserting every hook wrote a record; nightly against TRL main and the latest release | The only test that detects a TRL change | M | 10 |
| 18 | Move every TRL attribute the hooks read into `compat.py`; stop writing a profiler field into `sample.metrics` | The table is incomplete, and the injected field can leak into the user's logged metrics | M | 8 |
| 19 | Tool and blocking capture without user declarations: pools and limits discovered from the executors and semaphores observed (TRL's own tool pool named), an asyncio task sampler that shows what each rollout is waiting on, neutral attribute names (`resource`, `shape`, `detail`) and a `kind` for calls, named phases, a cap on attribute size | Users should not need to know what a pool is or where it lives; the viewer's columns are SQL-shaped today | L | 9 |
| 20 | Capture window and file rotation | Telemetry grows steadily and the builder loads everything in memory; long runs do not work today | M | 13 |
| 21 | Non-blocking exit: background build or a timeout | The context holds the GPU allocation while a CPU-only build runs | S | |
| 22 | Capture options as arguments; environment variables only for paths | Options are split between arguments and five environment variables | S | |
| 23 | Sidecar finds vLLM by the process tree of the URL's listening pid | Wrong attribution when one user runs two jobs on a node | M | |

### Item 19 after the multi-agent run (2026-12-02)

TRL's `async_grpo_s3_aggregation` example (a team of four agents per rollout, tools that are plain Python methods called on the event loop) was profiled on the branch `tools-s3`. With the default layers the capture wrote no tool record and no wait: nothing it patches is used there. What that run adds to item 19:

- Done on the branch: each second of a rollout counted once when requests overlap; a per-rollout task index (`sub`) on requests and calls, with one lane per task in the One rollout view; a first task sampler (`tasks` layer, opt-in, Python 3.12) that says where rollout tasks wait.
- Tool calls in a custom loop: the loop hooks only see TRL's `_execute_tool_calls`. A custom `generate_one` that parses and runs tools itself needs a declaration-free signal. Candidate: time the gap between a task's request ending and its next request starting and name it after the task sampler's innermost user frame, so the gap is a "call" even when nothing was patched.
- The task sampler should carry the rollout id and task index per sampled task (it writes counts per place today), so the One rollout view can draw waits it sampled and a wait can be tied to a turn.
- Shares for multi-task rollouts need a second denominator: task-seconds (an agent that idles while its teammates generate is invisible in wall-time shares, 21% of agent time in that run).
- Viewer wording that assumes a pool: "waiting for a tool slot", the slot view and "calls held the slots during the wait" are shown for waits that have no pool (an agent waiting for a message). `kind` on a call (tool, wait, grade) would let the viewer pick the words; `turn` should count the turns of the task, not of the rollout.
- Builder memory: the kernel trace of two steps (41 MB gzipped, 212k kernels) needed more than 25 GB to build; a rebuild on a 24 GB CPU node was killed after 12 minutes.

## Later

| # | Item | Why | Size |
|---|---|---|---|
| 24 | Viewer draws from the overview and fetches chunks on zoom | Written by the builder and unused; needed for runs of thousands of steps | L |
| 25 | Self-host the fonts or use system fonts | The page calls Google Fonts | S |
| 26 | Upstream the gauges and a per-step hook for sample fates into TRL | Removes most private-attribute reads | M |
| 27 | PyPI release with a changelog and a stated support window | Install from git is fine for early users only | S |
| 28 | Multi-node capture | Only when someone needs it | L |

## What to delete or simplify

- `tools/port_builder.py`, `tools/port_viewer.py` and `docs/sketch/`, once the builder and viewer are owned here.
- `record_tool`, `set_tool_limit` and `capture_active` from the public API, and the `tool_frames` argument.
- Prototype-only inputs and labels in the builder, and `agprof build --json`.
- The `--private` flag of `agprof push`, which does nothing.
- `tests/*.sbatch` as the test entry point: keep the browser check scripts, give them path arguments, and call them from pytest.

## Testing strategy

- **CPU, every push.** Two or three small capture directories committed as fixtures: a complete short run with tools, an interrupted run, and a minimal run with only rank-0 spans. On these: the build produces a bundle that `agprof check` accepts with a pinned summary; building twice gives identical bytes; a short user name and a quoted path in a tool attribute still give valid JSON; a reused directory is refused; `annotate`, `ls` and `view` work; a base install imports no ML package; the wheel contains the viewer and the injected `sitecustomize.py`.
- **CPU, every push, headless browser.** The existing viewer check against the fixture bundles, failing on any console error.
- **CPU, capture code without vLLM.** `tool_span` and the automatic layers against real asyncio and thread pools with a real log file. The rollout-loop hooks cannot be tested this way without a stand-in for the loop, which would only test the stand-in.
- **One GPU, nightly.** Tiny model, real vLLM, TRL main and the latest release. Fails when any hook wrote nothing.
- **Cluster, before a release.** The multi-GPU run and the LoRA tool run described in the README, plus one run with `logging_steps=10` and one into a reused directory. Documented manual jobs, not CI.

## Public API for tool and blocking profiling

Three names: `profile`, `Steps`, `tool_span`.

- Capture is automatic. A tool call is recorded with its name, when it was asked for, when it started running and when it ended, tied to its rollout, group and turn. The user declares nothing.
- Waiting and running are measured, not declared.
- Pool sizes are observed, not declared.
- One optional way to add detail: `with tool_span("name", **attrs) as sp: ...`. Inside an automatically captured call it adds detail to that call; outside one it records a call of its own. It does nothing when no capture is active.
- Arguments and results are never recorded unless the user passes them as attributes. Bundles get published.
