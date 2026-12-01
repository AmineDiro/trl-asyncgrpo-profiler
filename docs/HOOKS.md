# Hooks

## The context

```python
with profile(trainer, "profiles/qwen-4gpu", pyspy=Steps(20, 40), kernels=Steps(30, 32)):
    trainer.train()
```

`profile(trainer, out, *, vllm_url=None, pyspy=None, kernels=None, cuda_sync=True, sidecar=True, build=True, name=None, notes=None, meta=None, pyspy_bin=None)`

- `out`: capture directory. The bundle is written next to it as `<out>.agprof`.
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

1. `compat.probe(trainer)`: check every name in the table below. A missing one disables that hook and is recorded; it does not raise.
2. Open this rank's span log. Allow py-spy to attach to this process.
3. Wrap the instance attributes listed below, remembering the originals.
4. Rank 0: swap the loop class on the worker, write `capture.json` (config, versions, GPUs, hook status), start the sidecar.

Exit, on every rank, also on exception or `KeyboardInterrupt`:

1. Restore every wrapped attribute.
2. Close the span log (writes the overhead record).
3. Rank 0: stop the sidecar (which stops py-spy and waits for its output), wait up to 15 s for the other ranks and the rollout child to close their logs, write `end.json`, run the build in a separate process unless `build=False`.

A failure inside a hook must never fail training. Each hook body is `try: record() except Exception: count the error`, and the wrapped call always runs. The error count goes into the manifest.

## Hook points

Names as of TRL main at `39a92dee8`. "Private" means the name starts with an underscore or is an internal attribute, so it can change without notice.

### Trainer (each rank)

| What is recorded | How it attaches | Private |
|---|---|---|
| step boundaries, `optimizer` | a `TrainerCallback`: `on_pre_optimizer_step`, `on_optimizer_step`, `on_step_end` | no |
| `wait_data`, `fetch` | wrap `trainer.get_batch_samples`; replace `trainer.rollout_queue` with a proxy that times each blocking `get` (`get_train_dataloader`, called inside `train()`, hands that attribute to the dataset) | queue attribute |
| sample fates | same queue proxy, comparing each sample's model version with `trainer.model_version` and `args.max_staleness` | yes |
| `collate` | patch `DataCollatorForRollout.torch_call` on the class (the collator instance is only created inside `train()`), restored on exit | no |
| `forward` | wrap `trainer.compute_loss` | no |
| `backward` | wrap `trainer.accelerator.backward` | no |
| `clip` | wrap `trainer._clip_grad_norm` | yes |
| `sync_pause`, `sync_transfer`, `sync_resume` | wrap `pause`, `send_weights`, `resume` on `trainer.weight_transfer` | no |
| `sync`, `sync_gather` | wrap `trainer._sync_weight` and `trainer._streaming_iter` | yes |
| logged metrics | wrap `trainer.log` | no |
| GPU kernels | start `torch.profiler` in the `get_batch_samples` wrap of the first step, stop it in the `log` wrap of the last | no |

### Rollout loop (child process, mixin over the user's `loop_cls`)

| What is recorded | How it attaches | Private |
|---|---|---|
| requests | override `generate_one_turn`; `generate_one` sets the group id in a context variable | no (documented override points) |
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

Without `agprof exec`, everything else still works and the vLLM flames show "not captured: no permission to attach". When vLLM runs on another host only `/metrics` and the health probe are captured.

## When TRL changes

The hooks reach into private names, so they will break. The design makes that visible and limited:

- **One table.** `compat.py` lists every name the hooks touch, the hook that needs it, and the TRL versions it was seen in. Nothing else in the package names a TRL internal.
- **Probe on enter.** A missing name turns off one hook, logs one warning line naming it, and lands in `capture.hooks` in the manifest. The viewer greys out what depends on it and says why.
- **Version stamp.** The TRL version and commit are in every bundle.
- **Nightly check.** CI runs a few steps of a tiny real model (`trl-internal-testing`) with a real vLLM server against TRL main and the latest release, and fails if any hook wrote zero records. No mocks: a mock of the trainer would keep passing after the trainer changed.

### What would make this stable (later, in TRL)

Not part of this library. Listed so the dependency is known. The rollout loop already reports `rollout/backpressure_s` and `rollout/score_block_s` through `_push_metrics`; if the gauges the loop keeps for its own gate (`_concurrency`, `_rollouts_unqueued`, `_produced_tokens`, the token allowance) were reported the same way, the gauge thread would need no private attribute. Request timing uses `generate_one_turn`, which is already a documented override point.
