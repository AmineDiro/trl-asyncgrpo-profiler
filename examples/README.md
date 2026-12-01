# Examples

Each example is one script that builds a trainer and runs it inside `with profile(trainer, out): trainer.train()`. The profiler's automatic capture is on by default, so none of them needs a profiler call in the tool or environment code. `tools_detail` shows what `tool_span` adds on top.

`tools_auto/run.sh` is the launcher for the three small examples: it starts vLLM through `agprof exec` on the first visible GPU, waits for it, and runs `train.py` on the second. They use Qwen/Qwen3.5-9B with a LoRA adapter (a model whose chat template supports tool calls, on the stack the profiler was tested with), 12 steps, 2 GPUs.

| Example | What it shows | Status |
|---|---|---|
| [tools_auto](tools_auto/) | A stock `AsyncGRPOTrainer` with three plain Python tools passed through `tools=`: a fast one, a slow one (`time.sleep`), and one that waits on an `asyncio.Semaphore(4)` and calls `asyncio.to_thread`. No profiler call in the tools. The profile gets the tool calls, the semaphore as a pool of 4 slots, and the wait for it. | written, not run yet |
| [tools_detail](tools_detail/) | The same task with `tool_span` in three places, one per form: `record_tool` for code that has its own timestamps, the `@traced` decorator, and the context manager with a waiting phase. The spans attach a resource (`db`), a call shape (`fp`) and a description (`q`), which become the Database column, the flame's lower levels and the Query column. Manual and automatic records do not double count: what a span covers is skipped by the automatic capture. | written, not run yet |
| [custom_loop](custom_loop/) | A custom `loop_cls` that overrides `generate_one` and talks to an environment-style object between two generation turns, with no profiler call. The profile gets the rollout's phases, the thread-pool calls (`Shop.lookup`, `Shop.grade`) and the shop's semaphore as a pool of 3 slots. | written, not run yet |
| [text2sql](text2sql/) | Notes on the real text-to-SQL runs (BIRD databases, Qwen3.5-9B and Qwen3.6-35B-A3B): what the stall looked like in the profile and what was tried. No code from the recipe is included. | real runs, see its README |
| [train_r1d.py](train_r1d.py), [job.sbatch](job.sbatch) | The first real run: DeepSeek-R1-Distill-Qwen-1.5B, 4 GPUs, no tools. | run (see the main README) |

To run one of the small examples:

```bash
pip install "trl-asyncgrpo-profile[flames] @ git+https://github.com/AmineDiro/trl-asyncgrpo-profiler"
cd examples/tools_auto            # or tools_detail, custom_loop
CUDA_VISIBLE_DEVICES=0,1 ../tools_auto/run.sh
agprof view profiles/
```
