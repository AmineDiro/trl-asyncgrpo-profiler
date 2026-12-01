# Tool calls

What a rollout does between generation requests (tool calls, environment steps, grading) is recorded as tool spans, so the profile shows where rollouts wait on tools and what the tools do while they run.

## Recording

Stock TRL tool calling needs nothing: the loop hooks wrap every tool passed to `_execute_tool_calls` and record one span per call.

Code that runs its own episode (a custom `generate_one`, an environment, a grader) records spans itself:

```python
from trl_asyncgrpo_profile import tool_span, set_tool_limit

set_tool_limit(16, pool="sql")                  # optional: how many calls can run at once

with tool_span("execute_sql_query", db="bike_share_1", fp=fingerprint(sql), q=sql) as sp:
    async with pool_slot:                       # before started(): waiting for a slot
        sp.started()
        rows = await run(sql)                   # after started(): running
    sp.set(ok=True, rows=len(rows), outcome="ok")
```

- `tool_span(name, **attrs)`: a context manager for sync and async code. An exception marks the call as failed and is re-raised. Without `started()` the whole span counts as running.
- `record_tool(name, t_queued, t_start, t_end, ok=True, **attrs)`: the same record from times you already have.
- `set_tool_limit(n, pool=...)`: the size of the pool the calls share. The viewer draws it as the lane's ceiling.
- When no capture is active all three return at once (measured: under 1 µs per `tool_span`), so the calls can stay in the code.
- Each record carries the rollout, the group and the number of generation turns done so far. They come from context variables set by the loop hooks, and they follow the call into `asyncio.to_thread` and tasks created inside the rollout.
- The module imports nothing heavy. `from trl_asyncgrpo_profile import tool_span` does not import torch.

Attributes are free-form. The viewer gives a meaning to a few of them:

| Attribute | Used for |
|---|---|
| `db` | third level of the tool flame, Database column |
| `fp` | query shape (literals removed): last level of the tool flame |
| `q` | full text shown in the calls table |
| `rows` | Rows column |
| `outcome` | `ok`, `error`, `timeout`, ...; defaults to ok / error from `ok` |
| `slots` | pool slots the call holds while it runs (default 1). An exclusive call that drains a 16-slot pool passes 16 |

Three more records come from the loop hooks: one `rollout` per `generate_one` (its start, end and generation requests); one request per `_post` to a completions endpoint made outside `generate_one_turn`, so a custom loop that samples by itself still gets its requests recorded; and one `http_err` per failed attempt inside TRL's `_retry`, which otherwise hides transport errors from every other hook.

## CPU stacks under tool code

`profile(..., tool_frames=[...])` lists substrings of stack frames that belong to tool code (module or function names). py-spy already samples every thread of the rollout worker; the builder keeps stacks through tool code down to 0.02% of samples (0.2% for the rest), and the viewer can cut each stack at its first tool frame.

`AGPROF_PYSPY_NATIVE=1` adds a second py-spy on the rollout worker with `--native`, so time inside C code (sqlite, for example) shows as C frames. Native unwinding stops the process for each sample, so it runs at 20 Hz (`AGPROF_PYSPY_NATIVE_RATE`) next to the 100 Hz Python-only sampler.

## In the bundle

`extra/tools.json`: column arrays `tq` (asked for), `t0` (started running), `t1` (done), `name` (index into `names`), `ok`, `ro` (rollout id), `g` (group), `turn`, `attr` (index + 1 into `attrs`, 0 = none), plus `names`, `attrs` and `limits`.

`extra/rollouts.json`: per rollout `id`, `g`, `t0`, `t1`, `gen_s`, `n_req`, `n_tools`, `wait_s`, `run_s`, `gen` (its generation turns as flat `[t0, t1, ...]`) and `split` (per tool: seconds waiting and running).

`series/tools/{waiting,running,slots_held}`: counts on the telemetry time base.

`extra/http_errors.json`: `rows` of `[t, error index, label index]` with `errors` and `labels`.

`meta.summary.tools`: calls per rollout, share of rollout wall time in generation / waiting for a slot / running tools / other, per-tool wait and run percentiles, worst waits, slowest runs.

Full query texts are kept (cut at 1,500 characters by the instrumented code in the text-to-SQL example).

## In the viewer

- **Timeline lane "tool calls"**: calls running (bottom band, scaled to the pool size) and calls waiting for a slot (band above, own scale), with a strip marking a call that takes every slot. Hover gives exact counts, per tool.
- **Timeline lane "failed requests"**: one tick per HTTP attempt to vLLM that failed and was retried.
- **Rollout worker → Tools**:
  - *Overview*: where rollout time goes, per-tool wait and run percentiles, the slot view (waiting by tool above, one row per slot below, zoomable), the 15 longest waits with what each waited behind, slowest rollouts.
  - *Tool time flame*: tool → waiting or running → database → query shape, width = wall seconds.
  - *CPU stacks in tool code*: the rollout worker's sampled stacks cut down to tool code, with a switch to the whole process and to native frames when captured.
  - *Calls*: sortable, filterable, paged table of individual calls; a click on a row moves the timeline to the call.
  - *One rollout*: one episode turn by turn.
- **Finding**: listed among the bottlenecks when rollouts spend more than 5% of their wall time on tools.
