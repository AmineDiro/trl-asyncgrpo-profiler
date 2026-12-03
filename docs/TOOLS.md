# Tool calls

What a rollout does between generation requests (tool calls, environment steps, grading) is recorded as tool spans, so the profile shows where rollouts wait on tools and what the tools do while they run.

## What is recorded without any code

With `profile(...)` the rollout worker records, by itself: every rollout's phases, TRL's stock tool calls, every thread-pool call (`asyncio.to_thread`, `run_in_executor`) named after its function, waits on asyncio semaphores, locks, conditions and queues, and event-loop lag, with a stall record and the loop thread's stacks for each lag ([HOOKS.md](HOOKS.md#event-loop-stalls)). A semaphore that tasks hold while they run thread calls becomes a pool, with its initial value as the pool size, and a task that holds every permit shows as a call taking the whole pool. HTTP requests, subprocesses, reward functions and environment methods can be recorded too, but those layers are off by default: `profile(..., auto=["threads", "waits", "lag", "http", "subprocess", "wrap"])`. The `tasks` layer, also off by default, samples once a second where the tasks of running rollouts wait, which is the only automatic view of a wait on a future, an event or a sleep. What is patched and its limits are in [HOOKS.md](HOOKS.md#automatic-capture-in-the-rollout-child).

What has run where: the thread, wait and lag layers ran in a text-to-SQL training run with a custom loop. The `tasks` layer and the per-task index ran in one multi-agent run (TRL's `async_grpo_s3_aggregation` example). The stock tool wrapper and the `http`, `subprocess` and `wrap` layers have only run in the unit tests (`tests/test_auto.py`).

Automatic records are named from code (`mypkg.grading.grade`) and know nothing about what a call was for.

## Adding detail with tool_span

```python
from trl_asyncgrpo_profile import tool_span, traced, record_tool

# context manager: sync or async code; before started() the call is waiting, after it is running
with tool_span("execute_sql_query", db="bike_share_1", fp=fingerprint(sql), q=sql) as sp:
    async with pool_slot:
        sp.started()
        rows = await run(sql)
    sp.set(ok=True, rows=len(rows), outcome="ok")

# decorator: one span per call of the function, with or without arguments
@traced(db="inventory")
def get_stock(item): ...

# code that already has its own timestamps (time.time() values)
record_tool("get_price", t_asked, t_started, t_finished, ok=True, db="price list")
```

- `tool_span("name", kind="wait")` marks a span that is not a call: the task is parked until something else happens (a teammate's message, an event, the result of another task). It is recorded as a task wait, see below. The default is `kind="call"`.
- An exception inside a span marks the call as failed and is re-raised. Without `started()` the whole span counts as running.
- A span covers what happens inside it: automatic records made while it is open are skipped, so nothing is counted twice. Under TRL's stock tool calling, a tool that opens a span is described by the span: the tool's own record is kept, marked `outer`, and adds to no total. A span opened inside another span is marked `nested` in the same way.
- When no capture is active all of these return at once, so they can stay in the code. `from trl_asyncgrpo_profile import tool_span` does not import torch.
- Each record carries the rollout, the group and the number of generation turns done so far, from context variables that follow the call into tasks and `asyncio.to_thread`.

Attributes are free-form. The viewer gives a meaning to a few of them:

| Attribute | Used for |
|---|---|
| `db` | third level of the tool flame, Database column (shown when a call has it) |
| `fp` | call shape (for SQL: the query with its literals removed): last level of the tool flame |
| `q` | full text shown in the calls table |
| `rows` | Rows column (shown when a call has it) |
| `outcome` | `ok`, `error`, `timeout`, ...; defaults to ok / error from `ok` |
| `pool` | which pool the call used, when there are several |
| `slots` | pool slots the call holds while it runs (default 1). 0: the call held no slot (the text-to-SQL runs use it for a call that waited for a result another rollout was computing) |
| `nested`, `outer`, `inner`, `inner_wait_s` | set by the capture, see [FORMAT.md](FORMAT.md): a record marked `nested` or `outer` is listed but adds to no total |

Any other attribute is shown as `key=value` in the last column of the Calls table and of the One rollout list. These names come from the text-to-SQL runs the Tools tab was built on. Neutral names are on the [roadmap](ROADMAP.md).

A pool size the capture cannot see can be given with `set_tool_limit(n, pool="name")`; calls name their pool in the `pool` attribute.

Size: attributes are stored once per call as JSON. Keep them short: in the text-to-SQL runs the query text, cut at 1,500 characters, made `tools.json` 1.5 MB compressed for 38,000 calls, half of the bundle. A fingerprint (`fp`) costs little because it repeats. There is no hard limit; `agprof check` reports entry sizes.

Three more records come from the loop hooks: one `rollout` per `generate_one` (its start, end and generation requests); one request per `_post` to a completions endpoint made outside `generate_one_turn`, so a custom loop that samples by itself still gets its requests recorded; and one `http_err` per failed attempt inside TRL's `_retry`, which otherwise hides transport errors from every other hook.

## Limits, slots and task waits

Three different things used to be drawn as "waiting for a slot". They are kept apart:

- **A limit** exists only when one was declared (`set_tool_limit`) or found by the capture on something the calls went through: an asyncio semaphore's value, or the `max_workers` of the thread pool a call ran in (when it held no semaphore). Nothing is inferred from how many calls happened to run at once. A tool that is a plain function called on the event loop runs one at a time because the loop does, and that is not a pool of one.
- **A slot** is one unit of such a limit. The slot view, "calls waiting for a slot" and "who holds the slots" are shown only for a run that has a limit. Without one, calls are drawn as running, and time before a call started is plain "waiting".
- **A task wait** is a task of a rollout parked on something that is not a call. It comes from `tool_span(kind="wait")` or from the `tasks` layer, which samples once a second where rollout tasks are parked and writes one wait per stretch a task stayed at one place. Task waits hold no slot, are in no tool total and are never counted as calls waiting. A sampled wait that a hand-written wait span of the same task covers is dropped.

Totals are shares of **task time**: the sum, over the tasks of every rollout, of the rollout's wall time (four agents in a 60 s rollout are 240 task-seconds). The Tools tab splits it into generating, parked, calls waiting, calls running, done (after the task's last activity) and other, and lists each wait site with its count, median, longest wait and share. A sum of task-seconds is never shown as a duration.

Why `kind=` on `tool_span` and not a new function: the public API stays `profile`, `Steps`, `tool_span`, and a wait is the same act for the user (time this block, name it, attach attributes), with one word saying it is not a call.

## Tasks inside a rollout, and their names

A rollout shows several lanes ("sub-tasks") only when its `generate_one` runs several asyncio tasks, for example one per agent of a team. A rollout that does everything in the task TRL started for it has one lane and no label.

Each task that makes a record (a generation request, a `tool_span`) gets an index inside its rollout, in order of its first record. It is shown as "task 1", "task 2", ... unless the task has a name. Naming is asyncio's own API, with no profiler import:

```python
async with asyncio.TaskGroup() as tg:
    tasks = [tg.create_task(agent.run(), name=f"agent {i + 1}") for i, agent in enumerate(agents)]
```

or, from inside the coroutine, `asyncio.current_task().set_name("planner")`. The name is read with `Task.get_name()` each time the task makes a record and when the sampler ends one of its waits, so a name set after the task started is picked up; it is written once per rollout task (again only if it changes) and cut at 60 characters. A default name (`Task-12`) counts as no name.

One rule: only the task name names a lane. An attribute on a span (`agent="..."`) is shown as an attribute and never used as a label, so two sources cannot disagree. With names, the Tools tab also splits task time per name over all rollouts ("agent 1" of every team together), so use role names that repeat across rollouts rather than unique ids.

What is covered: any way of starting concurrent work that creates asyncio tasks inside the rollout, since tasks copy the context of the code that creates them: `asyncio.TaskGroup`, `asyncio.create_task` / `ensure_future`, `asyncio.gather` and `asyncio.wait` on coroutines (they wrap each in a task, unnamed unless you create the task yourself), `asyncio.wait_for` and `asyncio.timeout` (the same task goes on, no new lane). What is not:

- Threads (`asyncio.to_thread`, `run_in_executor`): the call is attributed to the task that made it, the thread is not a lane.
- Processes: nothing inside them is seen.
- Tasks created outside the rollout's context: a pool of worker tasks started in `setup()` that rollouts hand work to through a queue has no rollout in its context, so its records carry no rollout and no lane.
- A task that makes no request and no span has no index. The sampler still sees it parked, and writes its name on that wait when it has one; it gets no lane. The rollout's own task waiting for the tasks it started is the usual case.

## CPU stacks under tool code

`profile(..., tool_frames=[...])` lists substrings of stack frames that belong to tool code (module or function names); `_execute_tool_calls` is always in the list. py-spy already samples every thread of the rollout worker; the builder keeps stacks through tool code down to 0.02% of samples (0.2% for the rest), and the viewer can cut each stack at its first tool frame.

`AGPROF_PYSPY_NATIVE=1` adds a second py-spy on the rollout worker with `--native`, so time inside C code shows as C frames. Native unwinding stops the process for each sample, so it runs at 20 Hz (`AGPROF_PYSPY_NATIVE_RATE`) next to the 100 Hz Python-only sampler.

## In the bundle

`extra/tools.json`: column arrays `tq` (asked for), `t0` (started running), `t1` (done), `name` (index into `names`), `ok`, `ro` (rollout id), `g` (group), `turn`, `sub` (which of the rollout's tasks made the call, -1 = unknown), `attr` (index + 1 into `attrs`, 0 = none), plus `names`, `attrs` and `limits`.

`extra/rollouts.json`: per rollout `id`, `g`, `t0`, `t1`, `gen_s`, `req_s`, `n_req`, `n_tools`, `wait_s`, `run_s`, `gen` (its generation turns as flat `[t0, t1, ...]`), `gen_sub` (the task of each turn), `gen_tok` (each turn's prompt and completion tokens as flat `[p, c, ...]`, null where not recorded), `gen_st` (each turn's HTTP status where the sandbox proxy recorded one, else null; both absent in bundles written before them), `names` (`{task index: name}` for the tasks the user named, null when none is; absent in bundles written before names existed) and `split` (per tool: call seconds waiting and running).

A rollout may run several requests at once (a team of agents, each in its own asyncio task). Every second of a rollout is counted once: `gen_s` is the time with at least one request in flight, `run_s` the rest of the time with a call running, `wait_s` the rest of the time with a call waiting. `req_s` is the sum of the request durations, so `req_s / gen_s` is the number of requests in flight. For a rollout that does one thing at a time these are the plain sums. Each record carries `sub`: the index of its asyncio task among the tasks of the rollout that made a record, in order of their first one. The One rollout view draws one lane per task when there are several.

`extra/task_waits.json`: column arrays `t0`, `t1`, `site` (index into `sites`), `ro`, `g`, `sub`, `src` (0 = wait span, 1 = sampled), `attr`, plus `rows` (per site and source: `count`, `share` of task time, `p50_s`, `p90_s`, `max_s`, `own_task`), `tasks`, `task_s`, `time` (the split of task time) and `by_name` (the same split per task name, null without names). `extra/tools.json` also has `limits_auto`: the pools the capture found by itself. `series/tools/parked`: tasks parked.

`extra/task_samples.json` (with the `tasks` layer): `samples`, `mean_tasks` and `rows` of `where`, `share`, `mean_tasks`.

`series/tools/{waiting,running,slots_held}`: counts on the telemetry time base.

`extra/http_errors.json`: `rows` of `[t, error index, label index]` with `errors` and `labels`.

`meta.summary.tools`: calls per rollout, share of rollout wall time in generation / waiting for a slot / running tools / other, per-tool wait and run percentiles, worst waits, slowest runs.

Full query texts are kept (cut at 1,500 characters by the instrumented code in the text-to-SQL example).

## In the viewer

- **Timeline lane "tool calls"**: up to three bands, each labelled: tasks parked (task waits, not calls), calls waiting, calls running. Only a run with a limit shows the pool size (dashed line), "waiting for a slot" and the strip marking a call that takes every slot. Hover gives exact counts, calls per tool and parked tasks per wait site.
- **Timeline lane "failed requests"**: one tick per HTTP attempt to vLLM that failed and was retried.
- **Rollout worker → Tools**:
  - *Overview*: where rollout time goes, per-tool wait and run percentiles, the slot view (waiting by tool above, one row per slot below, zoomable), the 15 longest waits with what each waited behind, slowest rollouts.
  - *Tool time flame*: tool → waiting or running → database → query shape, width = wall seconds.
  - *CPU stacks in tool code*: the rollout worker's sampled stacks cut down to tool code, with a switch to the whole process and to native frames when captured.
  - *Calls*: sortable, filterable, paged table of individual calls; a click on a row moves the timeline to the call.
  - *One rollout*: one episode turn by turn.
- **Finding**: listed among the bottlenecks when rollouts spend more than 5% of their wall time on tools.
