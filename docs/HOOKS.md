# Hooks

## The context

```python
with profile(trainer, "profiles/qwen-4gpu", pyspy=Steps(20, 40), kernels=Steps(30, 32)):
    trainer.train()
```

`profile(trainer, out, *, vllm_url=None, pyspy=None, kernels=None, cuda_sync=True, sidecar=True, build=True, name=None, notes=None, meta=None, pyspy_bin=None, tool_frames=None, auto=True)`

- `out`: capture directory. The bundle is written next to it as `<out>.agprof`. All ranks must run on one node, and one `profile()` block is one `trainer.train()` call. A directory that already holds the capture of another run (a second run, a requeued job) is never reused: the run is captured into `<out>.1`, `<out>.2`, ... with one warning. Refusing instead would cost a requeued job its profile, and raising would cost it its training. The context yields its config; `cfg.out` is the directory used.
- `auto`: automatic capture in the rollout child, see below.
- `tool_frames`: see [TOOLS.md](TOOLS.md).
- `vllm_url`: defaults to the URL the trainer was configured with.
- `pyspy=Steps(a, b)`, `kernels=Steps(a, b)`: optimizer steps `a` to `b - 1`. Both off by default.
- `meta`: extra fields for the run's metadata, for example `{"dataset": "..."}` (the trainer does not know its dataset's name).
- `pyspy_bin`: path of the py-spy binary when it is not on `PATH` (or the `AGPROF_PYSPY` environment variable).
- Under `accelerate launch` every rank runs the same script and enters the same context. Each rank hooks itself. Rank 0 also owns the sidecar and the build.
- Nothing is subclassed. The user keeps their own trainer class and their own `loop_cls`.

### Why the context works after the trainer is built

`AsyncGRPOTrainer.__init__` creates the `AsyncRolloutWorker` and gives it `loop_cls`, but the child process only starts in `on_train_begin`, and it is spawned, not forked. So between construction and `train()` the context can still decide what the child builds.

The child calls `loop_cls(**kwargs)`; it does not need a class, only a picklable callable. The context replaces the worker's loop class with:

```python
functools.partial(build_profiled_loop, user_loop_cls, capture_config)
```

`build_profiled_loop` is a module-level function, so the spawned child imports it by name. Inside the child it makes `type("Profiled" + base.__name__, (LoopHooks, base), {})` and instantiates that. A user's custom loop keeps working because the hooks are a mixin on top of it and call `super()`.

If the context is entered after the child has started, it raises: half a capture is worse than a clear error.

### Enter and exit

Enter, on every rank:

1. Pick the capture directory (see `out` above). `compat.probe(trainer)`: check every name in the table below. A missing one disables that hook and is recorded; it does not raise.
2. Open this rank's span log. Allow py-spy to attach to this process.
3. Wrap the instance attributes listed below, remembering the originals.
4. Rank 0: swap the loop class on the worker, write `capture.json` (config, versions, GPUs, hook status), start the sidecar.

If step 3 or 4 fails, everything attached so far is put back before the error is raised.

Exit, on every rank, also on exception or `KeyboardInterrupt`:

1. Restore every wrapped attribute.
2. Close the span log (writes the overhead record).
3. Rank 0: stop the sidecar (which stops py-spy and waits for its output), wait up to 15 s for the other ranks and the rollout child to close their logs, write `end.json`, run the build in a separate process unless `build=False`.

A failure inside a hook must never fail training. Each hook body is `try: record() except Exception: count the error`, the wrapped call always runs, and the record writer itself never raises. The error count goes into the manifest.

## Without the context: `agprof exec --out`

```bash
agprof exec --out profiles/my-run --pyspy-steps 20:40 --kernel-steps 30:32 --meta dataset=gsm8k -- python train.py ...
```

The training script is not changed. Every `transformers.Trainer` the command builds, subclasses included (TRL's `AsyncGRPOTrainer`, `GRPOTrainer`, `SFTTrainer`, ...), has its `train()` run inside `profile(trainer, DIR, pyspy=..., kernels=..., meta=...)`.

- How: the `sitecustomize` that `agprof exec` puts on `PYTHONPATH` arms a post-import hook on `transformers.trainer`. When that module loads, `Trainer.__init__` is wrapped, and each new trainer gets `train` replaced on the instance by one that enters `profile()`, calls the original (the subclass's own `train()` if it has one), and exits `profile()` when it returns or raises. Nothing is imported in processes that never import transformers.
- Why not a `TrainerCallback`: `AsyncGRPOTrainer` starts its rollout child in its own `on_train_begin` callback, and `train()` hands `trainer.rollout_queue` to the dataset in `get_train_dataloader` before any callback runs. A callback added at construction fires after TRL's, so the child would already be running, and the queue would not be timed. Wrapping `train()` enters the context where the script would have.
- Options: `--pyspy-steps FIRST:LAST`, `--kernel-steps FIRST:LAST` and `--meta KEY=VALUE` (repeatable) set `AGPROF_PYSPY_STEPS`, `AGPROF_KERNEL_STEPS` and `AGPROF_META` (a JSON object), which can also be set by hand. Everything else takes `profile()`'s defaults.
- Every `train()` call is profiled, each as its own run: the first into `DIR`, the next ones into `DIR.1`, `DIR.2`, ... (the rule for `out` above). A script that calls `profile()` itself keeps its own capture: a `train()` inside an open `profile()` block is not profiled again, with one status line.
- The rollout child, the sidecar and the build are the context's own, as with `profile()` in the script. They inherit `PYTHONPATH`, so the hook is armed in them too, but they build no trainer.
- A failure in the hook never stops training: the trainer trains unprofiled after one `agprof: ...` line on stderr.
- `--out` on an OpenEnv server (`openenv harbor serve`) records its sandboxes into `DIR/ext/` ([SANDBOX.md](SANDBOX.md)). Give the trainer and the OpenEnv server the same `DIR`. The OpenEnv server log opens only in a process that imports Harbor itself (`harbor.*`), so a trainer, which imports only the `harbor_env` client, does not write one.

## Hook points

Names as of TRL main at `39a92dee8`. "Private" means the name starts with an underscore or is an internal attribute, so it can change without notice.

### Trainer (each rank)

| What is recorded | How it attaches | Private |
|---|---|---|
| step boundaries, `optimizer` | a `TrainerCallback`: `on_pre_optimizer_step`, `on_optimizer_step`, `on_step_end` (one `step` span per optimizer step, whatever `logging_steps` is; it runs from the step's `get_batch_samples` to its `on_step_end`, or to the end of its `trainer.log` call when there is one) | no |
| `wait_data`, `fetch` | wrap `trainer.get_batch_samples`; replace `trainer.rollout_queue` with a proxy that times each blocking `get` (`get_train_dataloader`, called inside `train()`, hands that attribute to the dataset) | queue attribute |
| sample fates | same queue proxy, comparing each sample's model version with `trainer.model_version` and `args.max_staleness` | yes |
| `collate` | patch `DataCollatorForRollout.torch_call` on the class (the collator instance is only created inside `train()`), restored on exit | no |
| `forward` | wrap `trainer.compute_loss` | no |
| `backward` | wrap `trainer.accelerator.backward` | no |
| `clip` | wrap `trainer._clip_grad_norm` | yes |
| `sync_pause`, `sync_transfer`, `sync_resume` | wrap `pause`, `send_weights`, `resume` on `trainer.weight_transfer` | no |
| `sync`, `sync_gather` | wrap `trainer._sync_weight` and `trainer._streaming_iter` | yes |
| logged metrics | wrap `trainer.log` | no |
| GPU kernels | start `torch.profiler` in the `get_batch_samples` wrap of the first step, stop it in `on_step_end` of the last | no |

### Rollout loop (child process, mixin over the user's `loop_cls`)

| What is recorded | How it attaches | Private |
|---|---|---|
| requests | override `generate_one_turn`; `generate_one` sets the group id in a context variable | no (documented override points) |
| stock tool calls | override `_execute_tool_calls`, wrapping each tool callable for the call | yes |
| `score`, groups kept or dropped | override `_score_group` | yes |
| `backpressure`, `score_block` | override `_push_metrics`, reading `rollout/backpressure_s` and `rollout/score_block_s` | yes |
| gauges | a thread reading `rollout_buffer.qsize()`, `_concurrency`, `_groups_to_score`, `_kv_cap`, `_rollouts_unqueued`, `_produced_tokens`, `_token_allowance`, `_tokens_per_rollout`, `model_version` | mostly yes |
| close on stop | a thread watching `_stop_event` | yes |

### Outside the trainer (sidecar)

| What is recorded | How | Needs |
|---|---|---|
| GPU telemetry | NVML | nothing |
| process CPU and memory | psutil; trainer ranks and the rollout child are named from the pid files their span logs write, vLLM's processes from their process titles (`VLLM::APIServer_0`, `VLLM::EngineCore_DP0`) when they sit under the `vllm serve` launcher whose `--port` matches the URL | same node, same user |
| vLLM load | `GET /metrics` | reachable URL |
| health probe | `GET /health` on a new connection every 0.5 s | reachable URL |
| CPU stacks | `py-spy record` on trainer rank 0, the child, API server 0, engine 0; started when the trainer reaches the first step of the window, stopped with SIGINT at the last (10 minutes at most) | permission to attach, see below |

## py-spy and permissions

On most Linux hosts (`ptrace_scope=1`) a process can only be traced by its parent. The trainer and the rollout child opt in by themselves when the context is entered: they call `prctl(PR_SET_PTRACER, PR_SET_PTRACER_ANY)`, which lets a same-user process attach.

vLLM is started by the user, so it has to opt in at launch:

```bash
agprof exec -- vllm serve deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B --port 8000 ...
```

`agprof exec` only prepends a directory with a `sitecustomize.py` to `PYTHONPATH` and execs the command. That file makes the same `prctl` call in every Python process of the server (API servers and engines), re-applies it after a fork, and then loads the user's own `sitecustomize` if there is one.

Without `agprof exec`, everything else still works and the vLLM flames show "not captured: no permission to attach". When vLLM runs on another host only `/metrics` and the health probe are captured, plus its GPU with `--out`.

**vLLM in a job of its own.** The sidecar samples the GPUs NVML shows the trainer's job, and under Slurm that is only the job's own GPUs, numbered from 0. A vLLM started in another job (on another GPU of the node, or on another node) is not on that list. Start it with `agprof exec --out DIR`, DIR being the trainer's capture directory on a shared filesystem: a sampler then logs the vLLM job's GPUs to `DIR/ext/gpu-<host>-<pid>.jsonl` until the command exits. The builder keys GPUs by UUID, so each physical GPU is one lane however many jobs saw it, and when the GPUs come from several jobs each lane is named after what runs on it: `trainer r0 GPU`, `vLLM 0 GPU`, with `· h1` when they are on different hosts (hosts are numbered, never named, in a bundle).

## Automatic capture in the rollout child

`profile(..., auto=True)` (the default) records what rollouts do between generation requests with no call to the profiler in the user's code. It runs in the rollout child only; the trainer processes are not patched. `tool_span` stays available to add detail (see [TOOLS.md](TOOLS.md)).

### Layers

`auto=True` turns on `threads`, `waits` and `lag`: the layers that have run under TRL (one text-to-SQL run with a custom loop), and `sandbox`, which does nothing unless Harbor, OpenEnv or `harbor_env` is imported ([SANDBOX.md](SANDBOX.md)). `http`, `subprocess` and `wrap` have only run in the unit tests, so they are opt-in by name: `auto=["threads", "waits", "lag", "http"]`. `tasks` has run under TRL once (a multi-agent run) and is opt-in too. `auto=False` turns everything off. An unknown layer name raises.

| Layer | Default | What is patched | What it records |
|---|---|---|---|
| (always) | on | the loop hooks on `generate_one`, `generate_one_turn`, `_post`, `_execute_tool_calls` | per rollout: wall time, time inside generation requests, and the gaps before the first request, between requests and after the last one; one record per stock tool call |
| `threads` | on | `asyncio.base_events.BaseEventLoop.run_in_executor` (so also `asyncio.to_thread`) | one tool record per call: `module.qualname` of the function (looking through `functools.partial` and `Context.run`), time queued for a worker thread, time running (it ends in the worker, so a busy event loop does not stretch it), the exception's type on failure. An executor that is not a `ThreadPoolExecutor` (a process pool) gets the function unchanged and one record from submit to done, with no queued/running split. |
| `waits` | on | `asyncio.Semaphore.__init__/acquire/release`, `asyncio.Lock.__init__/acquire`, `asyncio.Condition.wait`, `asyncio.Queue.get/put` | a `wait` record for each wait of 5 ms or more inside a rollout: what was waited on, where it was created (`file:line`), its initial permits, the number of waiters. Each task's held permits are tracked: a thread call started while holding permits gets that semaphore as its `pool`, the number held as `slots`, and the wait for those permits as its waiting time. The semaphore's initial value becomes the pool size. |
| `lag` | on | a heartbeat task started in `setup()`, and its watchdog thread | a `lag` record each time the event loop wakes a task that sleeps 0.1 s more than 50 ms late, covering the time the loop was blocked by code that did not yield; and a `stall` record for the same stall with the loop thread's stacks, the running task and how the thread spent the stall ([Event-loop stalls](#event-loop-stalls)) |
| `http` | off | `aiohttp.ClientSession._request`, `httpx.AsyncClient.send` (if httpx is already imported when the loop is built) | one tool record per request to a host other than the vLLM server, named `http METHOD host:port`; the path, with ids replaced by `{id}`, and the status are attributes. With aiohttp the record ends when the response headers arrive. |
| `subprocess` | off | `asyncio.create_subprocess_exec/shell` (the attributes of the `asyncio` package) | one tool record per subprocess, from just before it is started until it exits, with its return code |
| `tasks` | off | a sampler task started in `setup()` (Python 3.12 or newer: it reads `Task.get_context`) | one `tasks` record a second: for every asyncio task that belongs to a running rollout, `generating` when it is inside a generation request, else the innermost frame of its coroutine chain that is not library code (standard library, installed packages), as `Board.idle (team.py:207)`. It sees what no patch can: a task parked on a future, an event, a sleep, or the result of another task. It sees nothing shorter than its period and nothing that runs without awaiting. |
| `wrap` | off | the loop's `reward_funcs` list and `environment_factories` (each environment's `reset` and `get_reward`) | one tool record per call |
| `sandbox` | on | when imported: Harbor's environment factory and `Trial.run`, `huggingface_hub.Sandbox.run`, `HarborSession.wait_for_completion`; in the OpenEnv server (`openenv harbor serve`, the process that runs the Harbor sandboxes and the capture proxy) under `agprof exec --out`, also the capture proxy's model calls | sandbox phases, sandbox life, trial events, model calls, the rollout-to-trial join ([SANDBOX.md](SANDBOX.md)) |

The patches are installed at the top of the profiled loop's `__init__`, before TRL builds its own semaphores and sessions, and removed when the loop stops or fails to build. `auto.restore()` puts back every attribute that is still the one it installed; one that another library replaced in the meantime is left alone and counted (`not_restored`). The `wrap` layer changes objects, not attributes: the wrapped reward functions and environment methods stay in place and pass straight through once the capture has ended.

### What a hook may do

The wrapped call runs exactly once, with its own arguments, return value and exceptions. The bookkeeping around it sits in `try/except` and can only add to a counter (`hook_errors`). The record writer never raises: after a write error (a full disk) it stops writing. With no capture active the wrappers pass straight through.

### Attribution and naming

Records carry the rollout, the group, the number of generation turns done so far in the rollout, and `sub`, the index of the asyncio task among the rollout's tasks (a team of agents in one rollout gets one index per agent), read from context variables in the event-loop thread at the moment of the call. Tasks copy the context when they are created and `asyncio.to_thread` copies it into the thread, so this follows `create_task` and `gather`. The `threads` layer runs each thread-pool call inside a copy of the caller's context, so code inside a `run_in_executor` thread (TRL's `harness-session` pool, for one) sees its rollout too. A call the layer does not record (no capture, or TRL's own tool pool) gets no copy. TRL's tool pool: the tool wrapper runs each sync tool inside a copy of the rollout's context, so a `tool_span` inside a tool is attributed.

Names come from code. A function defined in the training script is named `__mp_main__.get_stock` (the rollout worker is a spawned process, which imports the script under that name); one from a package is `mypkg.grading.grade`. A pool is named after its semaphore: `Semaphore(3) created at train.py:36`.

### No double counting

- A record made while a manual `tool_span` is open in the same context is skipped and counted (`skipped_under_manual_span`). A task created inside a span stops being under it when the span closes.
- When TRL runs a tool, the wrapper around the tool always writes the call's record. An automatic record made inside it (a thread-pool call) is marked `nested`: it is listed with the calls and adds to no total. If the tool opens a `tool_span`, the span is the record that counts and the wrapper's record is marked `outer`; the tool's time outside the span is then in no total.
- TRL handing a sync tool to its thread pool is not recorded a second time as a thread call (`skipped_trl_tool`).
- With the `wrap` layer, a sync reward function or environment method that TRL runs in a thread is recorded once, by the thread layer, under the wrapped name.

### Limits on volume

- Waits shorter than 5 ms are not recorded. Waits outside a rollout (idle worker loops waiting on a queue) are not recorded.
- At most 500 automatic records per second per name (function, wait site, or host) and 2,000 per second overall. The rest are dropped and counted (`dropped_rate_cap`, `dropped_global_cap`).
- The counters and the time spent in the hooks are written to the rollout log every 2 s; the last one ends up in the bundle as `meta.summary.auto_capture`. The Tools tab says when records were dropped.

Cost per call: `tests/test_auto.py::test_overhead_per_call` prints it. On a CPU node with Python 3.12, one run: an uncontended `async with semaphore` took 0.80 µs unpatched, 1.34 µs with the patch installed and no capture, 2.86 µs while recording; a `run_in_executor` round trip took 46 to 63 µs in all three cases.

### What it cannot see

- A semaphore or lock created before the patches are installed has no creation site and no size: it shows as `Semaphore(?) created at ?`, with no pool size. This includes one created at module level in the training script or in a tool module. Create it in the loop's `setup()` or in the object that owns it.
- Semaphores created on the same line (one per database, one per host) share one label, so they show as one pool of the size of one of them.
- A permit released by another task than the one that acquired it stays counted as held by the acquirer, whose later thread calls are then shown in that semaphore's pool.
- Outside the `threads` layer nothing has a waiting phase or a pool: an HTTP request made under a semaphore is recorded with zero waiting, and the wait shows only in the waits table.
- Awaiting another task or a future (for example a result another rollout is computing), `asyncio.Event`, `asyncio.sleep`: not recorded waits. They show up as a gap in the rollout's phases and, with the `tasks` layer, in the table of where rollout tasks wait.
- A tool that is a plain Python function called on the event loop (no thread, no await) outside TRL's stock tool calling: nothing is patched around it, so it has no record. If it is slow it shows as loop lag; if it is fast it is invisible. Wrap it in `tool_span` to count it.
- `threading` locks and semaphores, and waits inside worker threads.
- A C extension or any synchronous code that blocks the event loop without a thread has no record of its own. It shows as loop lag on the timeline and as frames in the rollout worker's CPU stacks.
- Sync HTTP clients (`requests`, `httpx.Client`), `subprocess.run`, and `asyncio.subprocess.create_subprocess_*` called through the submodule.
- Details only the code knows: which database, the query text, rows returned. Add them with `tool_span`.
- An event loop that is not asyncio's own (uvloop): `run_in_executor` cannot be patched there. Not tested. The `lag` heartbeat and its stall records work on uvloop (tests/test_stalls.py).

A thread-pool call that holds no semaphore permit gets its executor as its pool, named `thread pool <thread name prefix> (<max_workers> threads)`, so each executor is a pool of its own. Not done: TRL's own tool pool (stock tool calls are recorded by the tool wrapper, which does not name the pool). The task sampler writes counts per place and one wait per stretch a task stayed parked at one place, with its rollout and task index.

## When TRL changes

The hooks reach into private names, so they will break. The design makes that visible and limited:

- **One table, not complete yet.** `compat.py` lists the names the trainer and loop hooks probe, and the hook that needs each. Still named outside it: the attributes the hook bodies read (`trainer.state`, `args.max_staleness`, fields of samples and groups, the callback that holds `_sync_weight`), and, in `capture/auto.py`, `reward_funcs`, `environment_factories`, `_environment_pool` and the environment method names used by the opt-in `wrap` layer.
- **Probe on enter.** A missing name turns off one hook, logs one warning line naming it, and lands in `capture.hooks` in the manifest. The methods the loop hooks override are probed on the user's loop class before the hooks are mixed in (the mixin defines the same names, so probing the mixed class would always find them). The loop hooks pass extra arguments through, so a new parameter in TRL does not break them.
- **Version stamp.** The TRL version and commit are in every bundle.
- **No automatic check yet.** Nothing runs the hooks against new TRL versions. A nightly run of a tiny real model with a real vLLM server, failing when a hook wrote no record, is on the [roadmap](ROADMAP.md).

### What would make this stable (later, in TRL)

Not part of this library. Listed so the dependency is known. The rollout loop already reports `rollout/backpressure_s` and `rollout/score_block_s` through `_push_metrics`; if the gauges the loop keeps for its own gate (`_concurrency`, `_rollouts_unqueued`, `_produced_tokens`, the token allowance) were reported the same way, the gauge thread would need no private attribute. Request timing uses `generate_one_turn`, which is already a documented override point.

## Event-loop stalls

The `lag` heartbeat runs a watchdog thread per event loop (`capture/stalls.py`), in the rollout worker and in each OpenEnv server. Before each 0.1 s sleep the heartbeat tells the watchdog when it should wake. The watchdog sleeps until then and reads the loop thread's `/proc/self/task/<tid>/schedstat` (ns on CPU, ns runnable but waiting for a core) and the process's CPU time. If the heartbeat is still asleep 50 ms later, the loop is stalled: every 20 ms until the heartbeat wakes, the watchdog takes the loop thread's Python stack (`sys._current_frames()`) and the loop's running task (asyncio's own table of current tasks, which uvloop fills too). The heartbeat reads the counters again when it wakes.

The watchdog needs the GIL, so a stall where C code or another thread holds it gets few samples or none. For those, every stall also gets one snapshot of every thread taken from outside the process. The first watchdog of a process starts a companion process (`capture/stalls.py` run with `python -I -S`: standard library only, it starts in tens of milliseconds). The heartbeat writes its beat number and `due` time into a 24-byte shared mmap before each sleep: a memory store, no syscall, nothing that lets go of the GIL. The companion polls it every 10 ms. When the heartbeat is 50 ms late it runs `py-spy dump --pid <process> --nonblocking`, at most once per beat and once every 0.5 s, and appends the output to `<lane>.<pid>.<n>.pyspy` next to the log. py-spy reads the process's memory without stopping it: a stack can come out garbled, but the process cannot crash. It also marks the thread that holds the GIL (`active+gil`). The process must allow the companion to ptrace it under Yama's `ptrace_scope=1`; the watchdog calls `prctl(PR_SET_PTRACER)` as the rest of the capture does. With no py-spy (`AGPROF_PYSPY`, `PATH`, or next to the Python), or in a second loop of the same process (an OpenEnv server's capture proxy), there are no dumps; `stall_dumps` in the capture's layer status says which.

An earlier design used `faulthandler.dump_traceback_later`, whose C thread walks every thread's frames without the GIL. Under threads that push and pop frames it crashed the process: every stress run on Python 3.10, and on 3.12 once it dumped often enough. It was dropped.

One `stall` record per stall:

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

Nothing in the loop is patched, so the same code works on asyncio and uvloop. asyncio's debug mode (`loop.slow_callback_duration`) names a slow handle only after it returns, captures a stack on every handle and future it creates, and uvloop's handles cannot be wrapped from Python, so it is not used.

The builder (`build/stalls.py`) adds to each stall its `dump` (every thread with py-spy's status, the loop thread first), `pd` (seconds from the stall's start to py-spy's start, and how long py-spy took), and `gil` / `gst` (the thread py-spy saw holding the GIL, when it isn't the loop thread, and its stack). The viewer's stall view shows the dump, names the GIL holder, and "Blocked time by function" counts a stall with another thread holding the GIL under `[thread] its innermost frame`; a stall with no sample, under the loop thread's frame in the dump.

Late wake-ups are kept per beat until the watchdog writes their record, so a watchdog that was short of the GIL while several stalls went by still writes one record for each (without samples), and those still pending when the heartbeat stops are written before the watchdog exits.

Limits. The watchdog needs the GIL. While C code holds the GIL (in the loop thread or in another thread), it samples only once the GIL is let go, and a stall it never got to run in has `n` 0 and its window starts at the heartbeat's sleep instead of the stall's start (so `win` also covers up to 0.1 s before the stall). A GIL held by another thread shows as the loop thread off CPU with `oth` near the stall's length. Without schedstat (not Linux), `win`, `cpu` and `rq` are missing.

Cost, from `tests/test_stalls.py::test_overhead_with_no_stall` on hopper-cpu nodes over four runs (Python 3.12.12 and 3.10.19): on an idle loop the watchdog thread uses 0.7 to 1.2 ms of CPU a second (about 0.1 % of a core), and the loop thread 1.1 to 1.7 ms a second with the heartbeat included. A loop running 40 µs CPU-bound callbacks ran 0.2 % to 1.5 % fewer of them a second with the heartbeat and its watchdog than without (13,915 against 13,723 a second in one 3.12 run). During a stall the watchdog's samples take the GIL from the loop thread for well under a millisecond each, 50 times a second.

The py-spy companion, from the same test and `test_a_sleeping_callback_is_off_cpu_and_named` (hopper-cpu, Python 3.12.12 and 3.10.19, asyncio and uvloop): 3.3 ms of CPU a second while nothing stalls (its 10 ms poll), and nothing more in the profiled process (one memory store per beat). A dump starts 51 to 58 ms after the stall begins (the 50 ms threshold plus the poll) and takes 30 to 52 ms; py-spy's own CPU is spent outside the process.
