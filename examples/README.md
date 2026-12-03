# Examples

Each example is one script that builds a trainer and runs it inside `with profile(trainer, out): trainer.train()`. The profiler's automatic capture is on by default, so none of them needs a profiler call in the tool or environment code. `tools_detail` shows what `tool_span` adds on top.

None of the three small examples has completed a run yet. Four jobs were tried on one cluster and all failed before training produced a profile: a launcher that started in a directory that no longer existed, a metrics dashboard that could not be reached in offline mode, and two cancelled jobs. Treat them as code to read, not as tested recipes. What they exercise that has never run under TRL: the stock tool wrapper (`tools=`), `traced`, and a semaphore pool around `asyncio.to_thread` inside a TRL tool. The unit tests cover those paths without TRL.

`tools_auto/run.sh` is the launcher for the three small examples: it starts vLLM through `agprof exec` on the first visible GPU, waits for it, and runs `train.py` on the second. They use Qwen/Qwen3.5-9B with a LoRA adapter (a model whose chat template supports tool calls), 12 steps, 2 GPUs.

| Example | What it is meant to show | Status |
|---|---|---|
| [tools_auto](tools_auto/) | A stock `AsyncGRPOTrainer` with three plain Python tools passed through `tools=`: a fast one, a slow one (`time.sleep`), and one that waits on an `asyncio.Semaphore(4)` and calls `asyncio.to_thread`. No profiler call in the tools. The profile should get the tool calls and the wait for the semaphore. The semaphore is created at module level, before the profiler patches anything, so it shows as a pool of unknown size (see "What it cannot see" in [HOOKS.md](../docs/HOOKS.md)). | not run |
| [tools_detail](tools_detail/) | The same task with `tool_span` in three places, one per form: `record_tool` for code that has its own timestamps, the `@traced` decorator, and the context manager with a waiting phase. The spans attach a resource (`db`), a call shape (`fp`) and a description (`q`), which the viewer shows in its Database column, the flame's lower levels and the Query column. | not run |
| [custom_loop](custom_loop/) | A custom `loop_cls` that overrides `generate_one` and talks to an environment-style object between two generation turns, with no profiler call. The profile should get the rollout's phases, the thread-pool calls (`Shop.lookup`, `Shop.grade`) and the shop's semaphore, created in `setup()`, as a pool of 3 slots. | not run |
| [harbor_sandbox](harbor_sandbox/) | TRL's `async_grpo_harbor` example on one GPU with vLLM, the OpenEnv server (`openenv harbor serve`, the process that runs the Harbor sandboxes and the capture proxy) under `agprof exec --out` and a local sandbox per rollout, the trainer inside `profile()` through a wrapper that leaves the example unchanged. See [docs/SANDBOX_QUICKSTART.md](../docs/SANDBOX_QUICKSTART.md). | the same layout ran on one H100 from its own launcher; this `run.sh` only parse-checked |
| [train_r1d.py](train_r1d.py), [job.sbatch](job.sbatch) | The first real run: DeepSeek-R1-Distill-Qwen-1.5B, 4 GPUs, no tools. The sbatch file takes its site settings from the environment (see its header). | run (see the main README) |

To try one of the small examples:

```bash
uv pip install "trl-asyncgrpo-profile[capture,flames] @ git+https://github.com/AmineDiro/trl-asyncgrpo-profiler"
cd examples/tools_auto            # or tools_detail, custom_loop
CUDA_VISIBLE_DEVICES=0,1 ../tools_auto/run.sh
agprof view profiles/
```
