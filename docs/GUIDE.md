# Reading a profile

This guide goes through the viewer from top to bottom. For each part: what it shows, where the numbers come from, how to read it, and what a problem looks like there. Terms are defined in the [glossary](#glossary) at the end. Where the data is captured is in [HOOKS.md](HOOKS.md); how it is stored is in [FORMAT.md](FORMAT.md).

The screenshots are from a real run: DeepSeek-R1-Distill-Qwen-1.5B, 4 GPUs (2 trainer ranks, 2 vLLM engines behind 8 API servers), 60 steps. They are taken in the dark theme and regenerated with `sbatch tools/figures.sbatch`.

Two things hold everywhere on the page:

- **The window.** Most numbers are computed over a time window, shown in each card's title (for example `2m 30s → 11m 6s`). The page opens on the *steady window*: from the start of the step after the first 15% of steps (at least 2 steps are skipped) to the end of the last step. This leaves out warm-up. Zooming the timeline changes the window, and the time budget, findings, map and drilldown all follow.
- **Missing is not zero.** A sample that was not taken is drawn as a gap, and hovering it says "no sample here". A whole section that was not captured (py-spy off, a hook that did not attach, an interrupted run) is listed in a note under the header.

## Header and run index

![Header, run index, time budget and ranked bottlenecks](../figures/overview.png)

The line under the title reads the window in one sentence: the share of time trainer rank 0 computed (forward + backward + optimizer), the share it waited for rollouts if above 3%, the share stuck in `/pause` if above 3%, and the share of generated tokens never trained on if above 5%. The chips give model, dataset, steps, wall time, number of generation requests, and versions.

The **Runs** table has one row per bundle the page knows about: those next to the page (`agprof view`, or a Space published with `agprof push --space`), and files you added (tagged *local*). Click a row to open that run. The page does not reload.

![Run index](../figures/runs.png)

Each number is computed when the bundle is built, over that run's steady window (`summary` in the manifest):

| Column | What it is |
|---|---|
| Mean step | Mean duration of the optimizer steps in the window, on rank 0. A step runs from the moment the trainer asks for its batch to the end of its logging. |
| Trainer computing | Time rank 0 spent in `forward`, `backward` and `optimizer`, divided by the window. |
| Starved for rollouts | Time rank 0 spent in `waiting for data` (blocked reading the rollout queue), divided by the window. |
| Stuck in weight sync | Time rank 0 spent held by weight syncs, divided by the window. With full weights (or a LoRA merged into them): the wait for vLLM's reply to `/pause`. With adapter-only LoRA sync, which has no weight transfer on rank 0: the whole sync (pause, adapter files, `/v1/load_lora_adapter`, resume), and the cell is tagged "LoRA adapter". |
| Worst weight sync | The longest single one of those in the window. |
| Tokens dropped stale | Completion tokens of requests whose sample the trainer dropped as stale, divided by the completion tokens of all requests that finished in the window. |
| Generated tok/s | Completion tokens of requests that finished in the window, per second. With agents in sandboxes, which call vLLM through the OpenEnv server's capture proxy, the completion tokens of those calls; "Tokens dropped stale" is then empty. |
| Trained samples/min | Samples the steps in the window trained on, per minute. |

A run with fewer than two steps has no steady window. Its Trainer computing, Starved for rollouts and Generated tok/s are taken over the whole run when the page lists it (with no request records, from the model calls recorded per rollout), and the columns that need steps show one "no steps" cell, with the reason when the bundle tells it (for example: the score hook was attached and no rollout group was scored).

A run with sandboxes adds three columns: Sandboxes, Rollouts, Commands. Commands counts the commands run inside the sandboxes; for a run without the in-box kit (capture level `host`) it counts the host's exec calls into them, tagged "host exec calls". A run of an OpenEnv server profiled on its own (no trainer) has only those.

Red bars are "lower is better", blue bars "higher is better". Bars are scaled to the largest value in the column, so they compare runs, not columns.

What a problem looks like: a run whose mean step is fine but with a large "Tokens dropped stale" is generating work it throws away.

## Time budget

![Time budget](../figures/budget.png)

Trainer rank 0's wall time in the window, as three rows of blocks. Top row: **Blocked**, **Working**, **Weight transfer**, **Untracked**. Second row: the stages in each group. Third row, under `waiting for data` only: why it was waiting (the same four causes as the timeline's "waiting because" strip, see below).

- Blocked = `waiting for data` + `stuck in /pause`.
- Working = `backward`, `forward`, `optimizer`, `pack + collate`, `logging`.
- Weight transfer = the NCCL transfer and the resume call of each weight sync.
- Untracked = time in the window not covered by any recorded stage.

The widths come from the trainer spans ([HOOKS.md](HOOKS.md#trainer-each-rank)). With `cuda_sync=True` (the default) `forward` and `backward` include the GPU work they launched; with it off they only measure the time to launch it.

Click a group header to zoom into it. Click a stage to pin its longest instance in the window on the timeline. Hover for exact times.

How to read it: a healthy run is mostly Working. A wide `waiting for data` means generation is the limit; look at its third row to see which kind. A visible `stuck in /pause` block means weight syncs wait on vLLM's API servers.

## Bottlenecks, ranked

![Ranked bottlenecks and the collapsed system map](../figures/findings.png)

Two kinds of content can appear here:

- **Written findings.** If the bundle has a `findings.json` (attached with `agprof annotate`, or placed in the capture directory before the build), its items are shown in the order written. Each has a heading, a paragraph and a button that moves the page to the evidence: a layer, a component, optionally a range of steps and a drilldown tab. Its `intro` appears in "About this run", its `label` and `tag` in the run index.
- **Automatic findings.** Without written findings, the page ranks three numbers for the current window and shows those above 5%, largest first: the share of time the trainer is starved for rollouts, the share it spends in `/pause`, and the share of generated tokens dropped as stale. They are recomputed when the window changes.

The automatic text "The rollout worker holds new rollouts back N% of the time" is the share of the window covered by the rollout worker's *on hold* periods; "vLLM is paused" is the mean over engines of the share of the window between a `/pause` reply and the matching `/resume` reply.

Below the findings sits the system map's bar. The map is collapsed by default (see [System map](#system-map)).

## Timeline

![Timeline](../figures/timeline.png)

Every lane shares one time axis. The strip at the top is the whole run with the current view as a box; the lanes below show the view.

**How to move.** Drag to pan. Wheel to zoom. Shift-drag, or drag on the ruler, to zoom to a clip. Double-click a span to fit it. `W` `A` `S` `D` zoom and pan, `0` shows the whole run. "Whole run" and "Steady state" jump to those windows; "◀ step" and "step ▶" move by one step. Click a span to pin it: the strip under the lanes then says what every other lane was doing during that span. Hover any lane for a card that names the colour under the cursor and gives its numbers at that moment.

### The lanes

**steps.** One box per optimizer step, numbered. Hover: step duration, samples trained on, samples dropped as stale.

**trainer r0, r1, ...** One lane per trainer rank, coloured by stage. A step is not one block: it is a wait for data, then one forward and one backward per micro-batch, and with a large `gradient_accumulation_steps` those are thinner than a pixel. Each pixel column takes the colour of the stage that covers most of its time and stays empty when stages cover less than half of it, so a step that mostly waited reads as waiting. Hovering the lane or the steps lane gives the step's time waiting for data, its number of micro-batches, and its forward and backward time. Stages:

| Colour label | Meaning |
|---|---|
| waiting for data | Blocked reading the rollout queue: nothing to train on yet. Only on rank 0, which owns the queue. |
| waiting for its batch (rank > 0) | The other ranks waiting for rank 0 to hand over their share of the batch. |
| pack + collate | Packing samples into rows on the CPU. |
| forward, backward | The passes on the GPU. |
| grad clip, optimizer | Gradient clipping and the optimizer step. |
| sync: /pause request | Asked vLLM to pause and waiting for its reply. |
| sync: NCCL transfer | Sending the new weights to vLLM. |
| sync: resume vLLM | Telling vLLM to resume generating. |
| logging | Logging metrics. |
| other / untracked | Time between the recorded stages. |

**↳ waiting because.** Coloured only while rank 0 is `waiting for data`. The colour says what the rest of the system was doing at that moment, decided in this order:

1. *vLLM is paused for a weight sync*: an engine is between pause and resume, so nothing new can arrive.
2. *new rollouts are on hold, running ones not done*: the rollout worker is not starting new rollouts (see "rollouts running" below) and the trainer has to wait for the running ones to finish.
3. *only a few rollouts are still running*: every engine has fewer than 35% of its run-average running requests. Most rollouts have finished and the last long ones hold up the next batch.
4. *vLLM is at full load*: none of the above. Rollouts are running; they take longer than the trainer needs to consume them.

**vLLM 0, 1, ...** One lane per engine. The orange area is the number of requests the engine is decoding (from vLLM's `/metrics`, sampled twice a second); the thin darker marks are the periods it is paused for a weight sync. A gap in the area is a scrape that got no answer, not an idle engine.

**rollouts running.** The height of the lane is how many rollouts may run at once (the dashed line, labelled "N rollouts allowed at once": the KV-cache cap when the worker reports one, otherwise `max_concurrent_rollouts`). Orange is how many are running. Hatching marks the periods when new rollouts are *on hold*: there is room for more, but the worker does not start them, because queued and running rollouts already cover `max_staleness` training steps. Running rollouts keep generating while new ones are on hold, so orange and hatching show together. The thin green strip under the lane is reward scoring.

**queue depth.** Samples waiting in the queue between the rollout worker and trainer rank 0.

**TRL rollout worker event loop.** The moments the rollout worker's asyncio loop was blocked by code that did not yield, darker the longer (1 s and more is full). The rollout worker's **Event loop stalls** and **Event loop flame** tabs in the drilldown say what blocked it ([Rollout worker](#rollout-worker)).

**OpenEnv server event loop.** With the OpenEnv server ([SANDBOX.md](SANDBOX.md#the-openenv-server)) under `agprof exec --out`: the moments its one event loop was blocked, darker the longer, and a line for the CPU of the loop's thread. With several servers it is one summary row that a click opens into one row per server. A click on a server's row opens its view in the drilldown, with the same **Event loop stalls** and **Event loop flame** tabs as the rollout worker ([Rollout worker](#rollout-worker)).

**sandboxes.** With sandboxed rollouts: how many sandboxes are alive, stacked by state (busy, idle, starting, stopping), counted from the sandboxes table, so a capture without telemetry has it too. A dashed line at the cap and the part of starting spent waiting for a start slot appear only when the server had `MAX_CONCURRENT_ENVS` or `OPENENV_HARBOR_MAX_SANDBOX_STARTS` set; with several servers the line is their sum (`sandbox cap: 8 servers × 48 = 384`). A click lists the rollouts alive at that moment. With Harbor in the rollout child there is no OpenEnv server lane: sandbox calls run on the rollout worker's loop, so their stalls show in its lane.

**API reply delay.** How long a `GET /health` on a new connection took to be answered, probed every 0.5 s. Darker is slower; the scale tops out at 10 s. It measures how responsive vLLM's API servers are, independently of the trainer.

**Resource lanes.** Chosen with the buttons above the timeline: GPU utilization per GPU (default), CPU per process (100% = one core), GPU memory, or NVLink and loopback traffic. From NVML and psutil, sampled twice a second. There is one GPU lane per physical GPU that runs a trainer rank or a vLLM engine, matched by UUID, so a GPU seen by two jobs is one lane. When the GPUs come from more than one job (vLLM started in its own job with `agprof exec --out`, see [HOOKS.md](HOOKS.md#outside-the-trainer-sidecar)), each lane is named after what runs on it, `trainer r0 GPU` or `vLLM 0 GPU`, with `· h0`, `· h1` when the hosts differ. Hosts are numbered, never named.

### What problems look like here

- **Generation is the limit.** Long red `waiting for data` blocks on r0, queue depth at zero while they last, and the strip under r0 saying *on hold* or *full load*. If it says *on hold* while "rollouts running" is far below its cap, the staleness budget, not vLLM, is limiting throughput: more engines will not help, a larger `max_staleness` or more tokens per step might.
- **A slow `/pause`.** A long `sync: /pause request` block on r0 with the API reply delay lane dark over the same seconds, while the vLLM lanes keep generating. The request is waiting in the API servers, not in the engine. One fix that worked: `VLLM_V1_OUTPUT_PROC_CHUNK_SIZE=1`.
- **Stale-drop oscillation.** "rollouts running" swings between its cap and near zero every few steps, the queue fills in bursts, and the steps lane shows large "dropped as stale" counts right after each burst.
- **A stalled rank.** One trainer lane in `forward` or `backward` much longer than the other for the same step.

## System map

![System map, time layer](../figures/map.png)

Collapsed by default; "▸ System map" opens it. It draws the components (vLLM engines, API servers, rollout worker, queue, trainer ranks, weight sync) and the flows between them, with numbers for the current window. Click a component to open it in the drilldown. "Replay" animates the window.

The layer buttons change what the map shows, and also which resource lanes the timeline shows:

| Layer | Shows |
|---|---|
| Time | Where each component's wall time went in the window. |
| Blocking | Who waits on whom. Red arrows run from the waiter to what it waits on. |
| Waste | What became of the generated tokens: trained on, dropped as stale, or dropped for equal rewards. Edge width = share of tokens. |
| CPU | CPU per process (1 core = 100%) with the hottest frame from py-spy. |
| GPU | GPU utilization and power. The trainer bar is GPU time by kernel category from torch.profiler. |
| Memory | GPU memory, KV cache and host memory per process. |
| Network | NVLink during the weight transfer, loopback HTTP between the processes. |

![Blocking layer](../figures/map-blocking.png)

![Waste layer](../figures/map-waste.png)

## Drilldown

The row of buttons at the top picks a component; the tabs under its name pick a view. Everything is computed over the current window, except CPU stacks and GPU kernels, which cover the steps they were captured on (stated at the top of each).

### Trainer rank N

**Wall-time flame.** The rank's wall time in the window as nested blocks: stage, then sub-stage. Width = wall time. Hatched red blocks are time blocked on another component. Click to zoom, click the top bar to zoom out.

![Trainer wall-time flame](../figures/drill-wall.png)

**Per step.** One bar per optimizer step on rank 0, split into waiting for data, collate, forward, backward, optimizer and weight sync. Hover for numbers; click a bar to make that step the window. A few tall bars among short ones point at single slow steps, which the mean hides.

![Per step](../figures/drill-steps.png)

**GPU kernels**: see [GPU kernels](#gpu-kernels) below. It has its own button in the component row.

**CPU stacks** (with `--pyspy-steps` on `agprof exec --out`, or `pyspy=Steps(...)` in the script). A flame graph of py-spy samples (100 per second) of that process over the profiled steps, with a table of the frames with the most self time. Frame colours:

| Kind | Frames |
|---|---|
| blocking | Waits, locks, sleeps, socket reads, queue gets, CUDA syncs. Hatched red. |
| torch / CUDA | torch, CUDA, NCCL, Triton. |
| vLLM | vLLM code. |
| TRL | TRL code. |
| asyncio / HTTP / IPC | asyncio, aiohttp, httpx, uvicorn, zmq, sockets. |
| other Python | Any other Python frame. |
| native | Frames with no Python file. |

On a trainer profiled with `cuda_sync=True`, `torch.cuda.synchronize` and the hook wrappers (`attach.<locals>...`) appear as frames: that is the profiler waiting for the GPU so stage times are right, not training code.

**Resources.** GPU utilization, memory, power, NVLink and PCIe throughput for the rank's GPU, and CPU and RSS of its process, over the window. Periods vLLM is paused are shaded.

![Resources](../figures/drill-resources.png)

### GPU kernels

Present when the run was profiled with `--kernel-steps` (or `kernels=Steps(...)`). Opened from the "GPU kernels" button in the component row, or the tab of the same name under Trainer rank 0. Everything here comes from torch.profiler on rank 0 over the profiled steps (two by default), not from the current window. Those steps run slower than the others and are left out of the summary numbers.

![GPU kernels: categories, stream activity](../figures/kernels.png)

From the top:

- **Category bar.** GPU time of the profiled window by kind of kernel, with idle time. Hover a segment or its legend entry for what the category covers. The strip under it is the GPU stream over time; gaps are moments with no kernel running.

  | Category | Kernels |
  |---|---|
  | gemm | Matrix multiplies (cuBLAS, CUTLASS and similar). |
  | attention | Attention kernels (flash attention and similar). |
  | elementwise | Elementwise, reductions, indexing, norms, softmax, loss. |
  | optimizer | Kernels run during the optimizer step. |
  | nccl | NCCL communication between ranks. |
  | memcpy | GPU memory copies and fills. |
  | other | Anything not matched above. |
  | idle | The GPU stream had nothing running. |

- **Model map.** One block per part of the model in execution order: what runs before the layers ("embed + glue"), each transformer layer by number, then what runs after (head and loss, NCCL collectives, the rest). Each block shows its GPU kernel time and is coloured by it: darker is more time. The buttons above switch the number between Total, Forward, Recompute (with gradient checkpointing the backward pass reruns each layer's forward before computing its gradients) and Gradients. Hover a block for the three-way split, its share of all kernel time, and its time per step.

  Click a layer to open it under the map: its submodules as blocks coloured by time (`self_attn` with its projections inside, `mlp` with its projections, the two norms, and one block for the layer's gradients), and the layer's top kernels with their phase and category. "‹ layer N" and "layer N ›" move to the neighbours; "Close" closes it.

  The map shows time only. Memory per block is not captured: torch.profiler runs without memory profiling here.

![Model map with layer 5 open](../figures/kernels-map.png)

- **Kernel time tables.** The same data as rows, with `forward`, `recompute` and `gradients` columns. Hover a row for its split; in the per-layer table, click a row to open that layer in the map.
  - *By module, summed over layers*: one row per submodule of a transformer layer (`self_attn`, `mlp.down_proj`, ...), added up over all layers.
  - *Per layer*: one row per transformer layer. A layer that costs more than its neighbours stands out here.
  - *Outside the layers*: embedding, final norm, head and loss, NCCL collectives, optimizer and weight sync.

![GPU kernel time per module and per layer](../figures/kernels-layers.png)

- **GPU time flame.** The same kernel time as a flame: phase, then module, then kernel. Click to zoom.
- **Top kernels.** The most expensive kernels by name, with their category and call count.

One limit to keep in mind: forward and recompute kernels are attributed to the submodule that launched them, because the profiler sees them inside that module's call. Gradient kernels are launched by autograd outside any module call, so they are attributed to a layer (the last one recomputed before them) but not to a submodule. In the "By module" table they all sit in one row, "(whole layer: backward kernels carry no module)"; in the run shown that row is half of all kernel time. In an open layer they are the block "gradients (whole layer)". To see which layer the gradient time belongs to, use the model map or the "Per layer" table.

How to read it: a large idle share in the category bar means the GPU waits on the CPU between kernels (look at the trainer's CPU stacks). Per-layer rows should be nearly equal for a uniform model; `recompute` close to `forward` is the cost of gradient checkpointing.

### Rollout worker

**Requests.** Every generation request that finished in the window. Left: latency (dispatch to last token) against completion length, one dot per request. Right: each request as a bar from dispatch to done, sorted by dispatch. Colour is what became of the request:

| Fate | Meaning |
|---|---|
| trained | Its sample was pulled by the trainer and used in a step. |
| dropped stale | The trainer pulled its sample and dropped it: the policy that generated it was more than `max_staleness` versions behind. |
| dropped other | Its group was dropped before the queue (for example all rewards equal). |
| unfinished | Still running, or not yet consumed, when the run ended. |

A vertical band of the same colour in the right chart is a wave of requests that shared a fate; a band of "dropped stale" is generation that was wasted.

![Requests](../figures/drill-requests.png)

**Wall-time flame**, **CPU stacks**, **Resources**: as for the trainer, for the rollout child process. The Resources tab adds loopback traffic.

**CPU stacks (native frames)**: with AGPROF_PYSPY_NATIVE=1, a second py-spy at 20 Hz that also unwinds C code ([TOOLS.md](TOOLS.md#cpu-stacks-under-tool-code)).

**Event loop stalls** (with `stall` records; each OpenEnv server's view has the same tab). A stall is a wake-up of the loop's 100 ms heartbeat that came 50 ms or more late: nothing else on the loop ran meanwhile. The top line gives the stalls in the window, the time they blocked the loop and the longest, and a bar splits that time into on CPU, waiting for a core and off CPU (sleep, I/O, the GIL or a lock). **Blocked time by cause** adds up each stall's length by what it was blocked in: the innermost frame of the running callback outside the standard library (a stall's samples can split it over several), `[GIL: thread] frame` when py-spy saw another thread holding the GIL (`profiler thread` marks the profiler's own), `inside the loop, no Python callback (...)` when the loop thread was in the loop's own code, or `no stack recorded`. Under it, one mark per stall on the window's time axis, its height the stall's length and its colour its main cause. A click on a cause dims the other stalls and opens the one with the most time in that cause; a click on a mark opens that stall. The open stall (the longest by default) gives its CPU split, the GIL holder, the other threads' CPU, garbage collections and tasks, the stack it is counted on as a flame (the cause frame in the cause's colour), and every thread of its py-spy dump.

**Event loop flame**: the loop thread's CPU stacks. For the rollout worker, CPU stacks opened on its loop thread; for an OpenEnv server, its loop thread's py-spy samples, with time spent waiting for I/O folded into one "event loop idle" block.

**Tools**: present when the run recorded tool calls. See [Tool calls](#tool-calls).

### Rollout queue

**Depth and staleness.** Queue depth and requests in flight over the window. Red shading on the depth chart marks trainer rank 0 waiting for data. Depth near zero while the trainer waits means generation is the limit; a queue that stays deep means the trainer is.

![Rollout queue](../figures/drill-queue.png)

### vLLM N

**Wall-time flame.** The engine's time split into generating, paused and idle.

**Load.** Running and waiting requests, generation and prompt throughput, KV cache usage, cumulative preemptions, from `/metrics`. Pauses are shaded.

![vLLM load](../figures/drill-load.png)

**Requests.** As for the rollout worker, for the requests of one server. vLLM does not report which engine served a request when several engines sit behind one endpoint, so with more than one engine this tab has no per-engine data; use the rollout worker's Requests tab.

**CPU: api**, **CPU: engine.** py-spy flames of API server 0 and engine core 0. Read the "Top self time" table: the more of it is response building (logprob objects, detokenizing, JSON encoding) and the less is the event loop waiting, the closer the server is to saturated, at which point new connections such as `/pause` wait.

![CPU stacks of a vLLM API server](../figures/drilldown-cpu.png)

**Resources.** As for the trainer, for the engine's GPU and processes.

### Weight sync

**Per step.** One bar per sync in the window, split into pause, NCCL transfer and resume. A normal sync is short and mostly transfer; a bar that is mostly pause is the `/pause` request waiting in the API servers.

![Weight sync](../figures/drill-sync.png)

**NVLink.** NVLink throughput per GPU over the window: the transfers show as spikes on the trainer's and the engines' GPUs.

### Whole system

Every lane's wall time in the window side by side, as one flame. Click a block to zoom in.

![Whole system](../figures/drill-system.png)

## Tool calls

These parts appear only when the run recorded tool calls. TRL's stock tool calls and thread-pool calls made inside a rollout are recorded automatically; code that wants to say more about a call wraps it in `tool_span()` (see [TOOLS.md](TOOLS.md)). A tool call has two phases. **Waiting**: from the moment the rollout asks for the call until it starts running, for example while it queues for a slot in a pool. **Running**: the call itself.

The screenshots in this section are from a text-to-SQL run on BIRD databases: Qwen3.5-9B, 4 GPUs (2 vLLM engines, 2 trainer ranks, LoRA), 256 rollouts at once, 30 steps. Each rollout is up to 6 generation turns with a SQLite tool between them, then a graded answer. Tool calls, gold queries and grading share a pool of 16 slots. They are regenerated with `tools/figures_tools.py`.

### The tool calls lane

![Tool calls lane](../figures/tools-lane.png)

On the timeline, under "rollouts running". Two bands share the time axis:

- **Green, bottom band**: calls running. Its scale ends at the pool size (dashed line, labelled "16 slots" here) when one is known (a semaphore the calls hold, or a size the code declared), so a band that touches the line is a full pool. Without a declared size it is scaled to its own maximum.
- **Red, above it**: calls waiting for a slot, on its own scale. The label at the top of the lane gives the largest number seen ("up to 255 calls"). The two bands do not share a scale because waiting can be many times the pool size, and on one scale the running band would be a few pixels high.
- **Strip along the top**: a call that takes every slot (it passed `slots` equal to the pool size). Hatched while it collects the slots, solid while it runs with all of them. No other call can start during either part.

The hover card gives the exact counts at the cursor: running out of the pool size, waiting in total and per tool, and a sentence when a call is collecting or holding every slot.

What a problem looks like: a red band over a green band that sits at the line means the pool is the limit. A red band that grows under a strip at the top is one call taking the whole pool: in the run above, a grading retry that takes all 16 slots. Above it, "rollouts running" stays full (the rollouts are alive, waiting on their tool), the vLLM lanes empty out, and the trainer lane turns red (waiting for data).

A second thin lane, **failed requests**, has one red tick per HTTP attempt to vLLM that failed and was retried by the rollout worker. TRL retries these inside its request helper, so they do not show up as failed requests anywhere else.

### Rollout worker → Tools

**Overview.** Where rollout wall time goes in the window (generating, waiting for a tool slot, running tools, other), then one row per tool with its call count, failures, and the median, 90th percentile and maximum of both phases.

![Tools overview](../figures/tools-overview.png)

**Who holds the slots, and who waits.** Two charts on one time axis.

- Top: calls waiting for a slot, stacked by tool, with the number of calls running as a line and the pool size as a dashed line.
- Bottom: one row per pool slot, one bar per running call, coloured by tool. A call that takes every slot is a band across all rows. The periods where such a call is still collecting slots are hatched in red over the rows: it holds the slots it has and waits for the rest, and nothing else can start.

The capture records when each call ran, not which slot it had (the pools seen so far are semaphores, which have no slot numbers). The rows are assigned in the viewer: each call takes the first row that is free when it starts. The picture is exact about how many slots are busy at any moment and about which call ran when; the row a call sits in is a layout choice.

The chart opens on the drilldown window. Drag to zoom, use the wheel or the − / + buttons, double-click or Reset to go back; the visible range is written above it. Bars carry their tool and database once they are wide enough. Hover a bar for the call, click it to open the call in the Calls table.

![Slot view, zoomed on a stall](../figures/tools-slots-stall.png)

**Longest waits.** The 15 calls that waited longest in the window, each with what it waited behind: a call that took every slot (with how long it collected and ran), a result another rollout was computing, or the calls that held the slots during the wait (their number and the longest one). "Show" zooms the slot view to that moment.

**Slowest rollouts.** The longest rollouts of the window, split into generating, waiting and running per tool. Click one to open it.

**Tool time flame.** The wall seconds of every call in the window, summed: tool → waiting or running → database → query shape (the query with its literals removed). The levels below the phase come from the attributes the instrumented code passes (`db`, `fp`); without them the last level is the outcome. Hover a block for its seconds, number of calls, mean and longest call. This is elapsed time, not CPU time: 16 calls waiting for one second count as 16 seconds.

![Tool time flame](../figures/tools-flame.png)

**CPU stacks in tool code.** The py-spy samples of the rollout worker and its threads, cut down to the stacks that pass through tool code (the frames named in `profile(tool_frames=[...])`); each stack starts at its first tool frame. This is what the tools do while they run. "Whole process" shows every stack. "with native frames" switches to the second sampler (`AGPROF_PYSPY_NATIVE=1`), which also unwinds C code, at 20 Hz. Frames of a stripped binary show as addresses.

![CPU stacks in tool code](../figures/tools-cpu.png)

**Calls.** One row per call: when it was asked for, tool, database, time waited, time run, outcome, rollout and group, the generation turn it followed, rows returned, and the query. Click a column to sort, use the two filters to narrow by tool and outcome, click the query to read it in full. A click anywhere else on a row moves the timeline to that call and outlines it on the tool calls lane. The table is paged: 50 rows by default (50, 100 or 200), with first, previous, next and last, and a label such as "rows 101–150 of 30,872 (filtered from N)". Changing the sort, a filter or the window goes back to page 1; a call opened from the slot view lands on the page that holds it, highlighted. Sorting the 30,872 calls of the run above takes 25 to 30 ms.

![Calls](../figures/tools-calls.png)

**One rollout.** One episode from start to finish: its generation turns and its tool calls on a small gantt (hatched = waiting), then the same as a list. It opens on the longest rollout of the window; type an id, step with previous and next, or come from "Slowest rollouts".

![One rollout](../figures/tools-rollout.png)

### Reading it

| You see | It means |
|---|---|
| "waiting for a tool slot" is a large share of rollout time, the green area is at the ceiling | The pool is too small for the number of rollouts, or a few slow calls occupy it. Sort Calls by "Ran" to find them. |
| Long waits while one call runs and holds every slot | An exclusive call drains the pool. Every other call waits for it to collect the slots and then to finish. |
| "running tools" is the large share | The tools themselves are slow. The tool time flame says which tool, database and query shape; the CPU stacks say what the code does. |
| Many calls with outcome `error` or `timeout` | Filter Calls by outcome. Errors returned to the model are normal in tool use; timeouts hold a slot for the whole timeout. |
| vLLM lanes empty while "rollouts running" is full | Rollouts are alive but not generating: check the tool calls lane at that moment. |

## About this run

At the bottom: the written intro and notes if any, the run's non-default configuration and the `vllm serve` command line. When the bundle is built, absolute paths, the host name and the user name inside paths are taken out of every string, the configuration is cut down to numbers, booleans and a short list of text settings, and secret-looking `vllm serve` flags are redacted. It is a filter for the common cases: read a bundle before publishing it.

## Glossary

- **Step**: one optimizer step. It covers fetching a batch, the forward and backward passes over its micro-batches, the optimizer update, the weight sync and logging.
- **Rollout**: one generated completion for a prompt (several requests if the task has several turns).
- **Group**: the rollouts generated for one prompt (`num_generations` of them). Rewards are turned into advantages within a group.
- **Sample**: one scored sequence put on the queue for the trainer.
- **Model version**: a counter the trainer increases at each weight sync. Every request records the version vLLM had when it was dispatched.
- **Stale**: a sample whose model version is more than `max_staleness` versions behind the trainer's when the trainer pulls it. Stale samples are dropped.
- **`max_staleness` budget**: the amount of work the rollout worker allows itself to have queued or running, so that samples are not stale when they arrive: about `max_staleness` training steps' worth of tokens.
- **Token allowance**: how the trainer tells the rollout worker that budget: the tokens it has consumed so far plus the lookahead. The worker starts a new rollout only while the tokens it has produced, plus an estimate for the rollouts still running, stay under the allowance.
- **On hold**: the state of the rollout worker when that test fails. No new rollout starts until the trainer consumes samples. Shown hatched on the "rollouts running" lane.
- **Engine vs API server**: vLLM runs one engine core per GPU (with data parallelism), which does the decoding, and a separate set of API server processes that speak HTTP, detokenize and build responses on the CPU. A request can be slow in either; the vLLM lanes and `/metrics` describe the engines, the API reply delay lane describes the API servers.
