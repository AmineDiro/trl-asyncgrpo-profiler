# Sandboxes

Sandbox profiling records what each rollout's sandbox does from the host: when it was asked for, came up, ran each command and was torn down, and the model calls the agent made from inside it. With the in-box kit it also records what happened inside: each command the agent ran, the processes it spawned, and where the agent's time went between model calls.

[SANDBOX_QUICKSTART.md](SANDBOX_QUICKSTART.md) is the short version. [SANDBOX_CASE_STUDY.md](SANDBOX_CASE_STUDY.md) is one setup worked through (Harbor on Apptainer with mini-swe-agent): faster sandbox starts and how the cost of stacks was brought down. [examples/harbor_sandbox/](../examples/harbor_sandbox/) runs it all on one GPU.

## Setups

**The OpenEnv server.** The main setup: TRL's rollout worker opens one session per rollout on the OpenEnv server (`openenv harbor serve`, the process that runs the Harbor sandboxes and the capture proxy). The server runs a Harbor trial per session: start a sandbox, install the agent, run it, grade, stop. The agent runs its own tool loop inside the box and reaches the model through the server's capture proxy. Start the server under `agprof exec --out` with the trainer's capture directory.

**Harbor in the rollout child.** An `environment_factory` (the `AsyncGRPOTrainer` argument) that builds Harbor trials inside TRL's rollout worker, with no separate server. The `sandbox` layer of `profile()` covers it, with nothing to add. There is no OpenEnv server lane: the sandbox calls run on the rollout worker's event loop, so their stalls show in the "TRL rollout worker event loop" lane and the rollout worker's flame.

**One or several OpenEnv servers.** Give every server the same `--out` as the trainer, on a filesystem every host sees. Each server writes its own log (`ext/envsrv-<host>-<pid>.jsonl`), the builder numbers them 0, 1, ... in file order and joins them on wall-clock time, so keep the hosts' clocks in sync (chrony, for example). Spreading rollouts over several servers is the client's job.

**HF Sandboxes driven directly.** A harness that calls `huggingface_hub`'s `Sandbox` itself, with no Harbor in between (a loop-owning agent run by TRL's OpenEnv harness, which runs each rollout as one function in a thread pool, or an async harness that reaches the sync `Sandbox` through `asyncio.to_thread`). The `sandbox` layer of `profile()` covers it with nothing to add: the sandboxes one rollout creates (`Sandbox.create`) or takes from a pool (`SandboxPool.create`) share a trial of their own (agent `hf-direct`, `join: "same process"`), keyed on the TRL rollout id, and every `create`, `run`, file call and `kill` is a host call, nested under TRL's thread call. Each command is one `run`, so the commands are host calls and there is no in-box kit (level `host`). The model calls are the `httpx`/`httpx2` POSTs to a model route (async or sync clients: OpenAI-compatible SDKs) that the rollout makes once it has a sandbox; a streamed one is not recorded, since only its headers could be timed. Phases come from those calls alone: `setup` until the first model call (the viewer's "agent install": here the harness's own setup, such as a checkout or an install), `agent` after it, and `grade` for the calls after the last model call. `agent_split` there runs from the first to the last model call, with the agent-phase host calls as its tool calls and no `agent_cpu`.

**Sandboxes your rollout drives itself.** A custom `generate_one` (or code it runs) that starts its own boxes: Podman or Docker containers through their CLI, a local process box, a client of a remote sandbox service. Hand each box to `track` once, before its `start`, and it is profiled as an HF Sandbox driven directly: same trial (agent `direct`), same records, same phases. The box is any object with Harbor's environment method names, `start()`, `exec(command, ...)` and `stop()`, plus `upload_file`, `upload_dir`, `download_file`, `download_dir` if it has them; each may be sync or async (called from TRL's thread pool or on the loop). A call a box makes into its own methods (a `start` that runs `exec`) is part of the outer call. An exec's exit code is read from its result's `return_code`, `exit_code` or `returncode`. The model calls are the rollout's own requests (a loop that samples through TRL's client), or `preq` records for one that sends its own (as above).

```python
from trl_asyncgrpo_profile import actor, track

box = track(Container(image), backend="podman", image=image, actor="agent-001")  # returns the same object
await loop.run_in_executor(pool, box.start)
with actor("agent-001"):           # this agent's model calls and tool calls, in any task or thread
    await run_turns(agent, box)
```

`track` and `actor` do nothing with no capture active. To keep agprof optional, guard the import: `except ImportError: actor, track = lambda name: contextlib.nullcontext(), lambda box, **kw: box`.

**Several agents in one rollout.** `actor(name)` names the agent the code inside acts for; `track(box, actor=name)` gives a sandbox to one agent (by default, the one named around the call). Every record made inside, in whichever asyncio task or worker thread, carries that agent's index in the rollout (`sub`, with a `tname` record for its name): its model calls, its tool calls and its sandboxes' calls. A rollout whose sandboxes belong to two or more agents gets one lane per agent in **One rollout** (below). Without `actor`, a rollout is one agent, as before; each asyncio task still gets its own index in Tools → One rollout.

**A remote server** (a Hugging Face Space behind a URL) cannot be profiled: `agprof exec` has to start the server's process, and its records have to land in the capture directory. The trainer side still records each session (its call to the server and the trial it names), but no sandbox, loop or stack of the server.

**Agents.** The kit's hooks go on the agent-run exec when the trial's agent runs inside the box: a Harbor installed agent, or the oracle (the task's own solution). Every such agent gets the bash hook and the process poller. Agents listed as Python in `PY_AGENTS` (today mini-swe-agent) also get the Python hook, which gives each tool command an exact end and exit code. A Node agent such as pi is never sampled for stacks; the Python tools it starts still are.

**Backends.** The trainer picks the backend (`--sandbox singularity`, `docker`, `hf-sandbox`, ...), not the server.

| Backend | In-box kit | Stacks inside the box | Clock |
|---|---|---|---|
| Apptainer (Harbor's `singularity`) | yes | from the host, through `nsenter` (the box's root is a FUSE mount the host cannot read) | the host's |
| Podman rootless | yes | from the host | the host's |
| Docker | yes | from the host, as Podman (not tested) | the host's |
| HF Sandboxes (`hf-sandbox`), dedicated | yes | inside the box, as root | the box's, aligned per pull |
| HF Sandboxes, pooled | yes | no: py-spy cannot attach there and the agent runs as uid 20000 | the box's |
| other remote backends (`e2b`, `daytona`, `modal`, `runloop`, `gke`, `islo`, `tensorlake`) | yes, through the backend's `exec` (not tested) | no: the box's processes are not visible from the host | the box's |

Local boxes on Slurm have no cgroup of their own, so they reach the `no-cgroup` level ([Levels](#levels)). On HF Sandboxes the server needs a route the boxes can reach for its capture proxy (`--expose gradio`).

## Use

The commands, in start order, are in [the quickstart](SANDBOX_QUICKSTART.md#how-to-run-it). Two things it doesn't show: when a launcher starts the OpenEnv server for you, put `agprof exec --out "$OUT" --` in front of the server command it builds; and `agprof sandbox "$OUT" 1a2b` prints one trial, by hash prefix or number. An OpenEnv server profiled on its own (no trainer) builds and opens with the drilldown on its sandboxes.

## What is captured

Where each record is written, and where it ends up:

```mermaid
flowchart LR
  subgraph TP["training script under agprof exec --out OUT"]
    TR["trainer ranks<br/>steps, weight syncs"]
    RW["rollout worker: rollout.jsonl<br/>rollout, ext"]
  end
  subgraph ES["OpenEnv server: agprof exec --out OUT"]
    H["host hooks<br/>sbx0, sbx, tool, tev, trial, preq"]
    L["heartbeat, own py-spy<br/>lag, lcpu, srvstk"]
    PS["py-spy on the server itself"]
    P["pullers and box samplers<br/>sbkit, sbpull, icmd, iproc, ires, sbstk, istk"]
  end
  subgraph BX["each sandbox"]
    K["kit files in /tmp/.agprof-tag<br/>bash hook, Python hook, rec.sh poller"]
    S["py-spy on the agent, optional"]
  end
  K -->|"pull exec every 30 s and before stop"| P
  S -->|"host sampler, or pull on HF Sandboxes"| P
  TR --> D[("OUT/")]
  RW --> D
  H -->|"ext/envsrv-host-pid.jsonl"| D
  L --> D
  PS -->|"ext/flame_envsrv-host-pid.txt"| D
  P -->|"same log, plus ext/stacks/"| D
  D -->|"agprof build"| B[["OUT.agprof<br/>extra/sandboxes, sbcmds, sbprocs, sbstacks,<br/>envsrv, rollouts, tools"]]
  B -->|"agprof view"| V["viewer<br/>Sandboxes, OpenEnv server, timeline lanes"]
```

With Harbor in the rollout child there is no server box: the host hooks, pullers and samplers run in the rollout worker and write to `rollout.jsonl`.

When the harness runs its sessions in worker processes (TRL's `session_processes=K`), each worker writes the same records to `rollout_w<k>.jsonl` (capture/workers.py), and the build reads them as the rollout worker's own.

### On the host

Hooks in the OpenEnv server (or the rollout child) wrap each environment's `start`, `stop`, `exec` and file copies, follow Harbor's trial events, and read the capture proxy's model calls ([Hook points](#hook-points)). Every sandbox gets `sbx0`/`sbx` records (asked, up, ready, stopped), every call a `tool` record with its phase, every trial event a `tev`, every model call a `preq`. On the trainer side, `HarborSession.wait_for_completion` gives the `ext` record that ties a TRL rollout to its trial. On HF Sandboxes, `Sandbox.run` adds the box's own time for each call (`in_ms`).

Phases: `start` and `teardown` are the `start` and `stop` calls; the calls in between take the phase of the trial's last event: `setup` after ENVIRONMENT_START, `agent` after AGENT_START, `download` after AGENT_END, `grade` after VERIFICATION_START. A separate verifier environment is `grade` throughout. `exec <program>` names the first command that is not setup (`set`, `cd`, `export`, an `if [ ... ]` test, an assignment), by its base name.

### Inside the box: the kit

Right after `start`, one exec (as root, umask 022, at most 5 s) writes three plain-text files into `/tmp/.agprof-<tag>` (`$HOME/.agprof-<tag>` when `/tmp` is not writable) and starts a background `sh` poller. Only the agent-run exec gets the hooks: `BASH_ENV=$D/hook.sh`, and for a Python agent also `PYTHONPATH=$D/py:<the image's or caller's value>`. Setup and verifier execs get nothing. When the agent config (`AgentConfig.env`) sets `PYTHONPATH`, the kit puts its composed value in a `scoped_exec_env` of its own inside Harbor's, since Harbor's scope beats the per-exec env. When the agent config or the exec sets `BASH_ENV`, that one is kept and the bash hook is off for those execs (status `kit_bash_env`).

- `hook.sh` (bash ≥ 4.0, tested on 4.0 to 5.3 and busybox Alpine): every non-interactive bash logs one start line: pid, parent pid, time, first word, and its start time from `/proc/$$/stat`. Commands are keyed on pid and start time, so a reused pid is another command. It sets no trap, forks nothing, writes nothing to the output, and puts `$_` and `$?` back, so bash still execs the last command of `bash -c` and a signal death or a kill by pid behaves as without the hook. The end comes from the poller (within one 0.5 s tick); the exit code is not known. dash, and bash run as `sh`, ignore it. A bash that execs another bash is one command, named after the outer one.
- `sitecustomize.py` (Python agents): wraps `subprocess.Popen.__init__`, `wait` and `poll` (with `functools.wraps`), so every subprocess the agent starts has an exact start, end and return code, and CPU from `getrusage(RUSAGE_CHILDREN)` when that child was the only one running. It takes its directory off `PYTHONPATH` at once, so tools never load it, and runs the image's own `sitecustomize`.
- `rec.sh` (POSIX sh, dash and busybox): every 0.5 s, the processes of its uid (all of them as root), with CPU and memory, and a line when one changes its name; with a cgroup of the box's own, its counters once a second.

Nothing is sent from inside the box. Every `AGPROF_SANDBOX_PULL_S` seconds (30) and once before `stop`, the host runs one more exec that prints what is new, and parses it in its own threads. The final pull stops the poller and waits up to 1.5 s for a tick that began after `stop`. A puller gives up after 3 failed pulls in a row. The kit's own execs go through the environment class's `exec`, so they are not `tool` records.

Every piece fails closed: an unwritable directory, a missing `/proc`, a failed install or pull changes nothing the agent sees, and shows as a lower [level](#levels).

When a Python agent runs `bash -c`, that bash is in both logs. The builder keeps the Python hook's row (start, end and exit code as the agent saw them), takes the poller's CPU when the hook has none, and drops the bash row. A command only the bash hook saw has no exit code, and its end is known to one poller tick (`t1` last seen running, `t1_hi` seen gone); the viewer prints its wall as the middle of that tick, ± half of it.

### Stacks inside the box

Opt-in: `AGPROF_SANDBOX_STACKS=N` samples one agent sandbox in N (by its number; verifier boxes never). Only the agent's Python processes are sampled: those started while an agent-phase exec runs (the agent and the Python tools it starts) that have lived at least 1 s, at most 4 at once per box. The box's exec server, other long-lived daemons, setup's processes and the verifier's are never sampled. A Python process is found by its executable's name (`python`, `python3.12`, ...).

Each sampled process gets one long-lived py-spy (`--idle --nonblocking --format chrometrace`, 10 Hz) that runs until the process exits, until `stop`, or for `AGPROF_SANDBOX_PULL_S` seconds, after which a new one starts. The samples are cut afterwards into windows of `AGPROF_SANDBOX_STACKS_CHUNK_S` seconds (2), one `istk` record each, with the process's ancestry, which ties it to the command it ran under. py-spy writes its file when its process exits, so a box that dies keeps what was sampled up to then.

- **From the host** (Apptainer, Podman, Docker): the box's processes are found by its pid namespace (the kit's install exec reports it), one walk of `/proc` shared by every box for 0.5 s, at most once a second per box and only while an agent-phase exec runs plus 2 s; host pid → box pid from `NSpid`. On Apptainer py-spy runs as `nsenter -U --preserve-credentials -t <pid> py-spy ...`. At most 64 py-spy processes run at once per OpenEnv server (`MAX_PYSPY`); a process left out for that is counted in `capped`.
- **Inside the box** (dedicated HF Sandboxes): the static py-spy binary (8 MB) goes in with `upload_file`, and a small `sh` sampler started with `exec` writes one file per py-spy run, brought back by an exec every `AGPROF_SANDBOX_PULL_S` seconds and once at `stop` (bounded to 3 s). The whole start is bounded to 8 s; a slower upload turns stacks off for that box. The agent phase reaches the sampler as a marker file, so a process started up to 2 s before the marker landed still counts. The builder folds the sampler and what it runs into the sampler's own process row.

The py-spy binary is `AGPROF_PYSPY`, else `py-spy` on `PATH`, else the one next to the server's Python. Every failure turns stacks off for that box with one phrase in its detail panel, never an error: `no py-spy binary`, `ptrace denied`, `nsenter missing`, `not root inside`, `in-box kit not installed`, `the sandbox's processes are not visible from the host`, `the sandbox shares the OpenEnv server's pid namespace`, `py-spy does not run in the sandbox`, `upload or start timed out`. For a non-Python agent, the detail panel, the agent run's flame and `agprof sandbox` say "the agent (<name>) is not a Python process: no stacks of it".

### The OpenEnv server

The OpenEnv server runs every sandbox's start, commands, file copies and stop, and proxies the agents' model calls, on one asyncio event loop in one thread. With many rollouts in flight that loop can be the limit, so the server is profiled as a component of its own:

- **Loop stalls.** The same heartbeat and watchdog as in the rollout worker ([HOOKS.md](HOOKS.md#event-loop-stalls)): a `lag` record for every wake-up of the 100 ms heartbeat that is 50 ms or more late, a `stall` record with the loop thread's stacks, and a py-spy dump of every thread when py-spy is found. Once a second the heartbeat also records the loop thread's CPU time (`lcpu`).
- **Its own stacks.** The server samples its own process once, from a thread of its own: `py-spy record --idle --threads --nonblocking --rate 100 --format raw` into `ext/flame_envsrv-<host>-<pid>.txt`. The window is the trainer's py-spy window when the capture has a trainer that samples (`--pyspy-steps` on the trainer's `agprof exec`, or `profile(pyspy=Steps(...))`: py-spy starts at `pyspy_go` in the capture directory and stops at `pyspy_stop`, `stop`, or after 600 s), else a fixed one: `AGPROF_ENVSRV_PYSPY=S:D`, D seconds from S seconds after the first trial, default `30:60`, `0` for off. The builder keeps the event loop's thread only and folds the samples where the loop waits for I/O (the selector under `_run_once`, or, under uvloop, a loop runner as the innermost Python frame) into one "event loop idle (waiting for I/O)" block. A `select` under `subprocess.run` is not idle: it blocks the loop.

py-spy needs ptrace on the server. The `agprof exec` prefix allows it under Yama's `ptrace_scope=1` (`PR_SET_PTRACER`); it does not lift a seccomp filter that blocks `ptrace` or a gVisor sandbox. If py-spy is missing or fails, the server's view, `agprof check` and the flame status say why in one line. When the trainer samples but its window never comes while the server runs, the server writes `the trainer's py-spy window did not come while this server ran`. A server killed during its window writes no end record, but py-spy, in a session of its own, still writes its file, and the builder uses it.

On the server's loop the profiler runs only what has to run there: wrapping each call and writing its record. Finding boxes in `/proc`, parsing pulls and writing stack files run in the profiler's own threads (the box samplers and a pool of two `agprof-io` threads, not the loop's default executor).

### Levels

Each sandbox reaches one level, shown in its chip and detail panel, in `agprof sandbox` and in `extra/sandboxes.json` (`level`, `why`):

| Level | What is known | Why not more (examples) |
|---|---|---|
| `full` | host calls, commands, processes, cgroup counters, on an aligned clock | |
| `no-cgroup` | the same without per-sandbox CPU and memory counters | the sandbox has no cgroup of its own (Apptainer, Podman on Slurm) |
| `durations` | commands and processes with true lengths; where they sit in time is a guess | no clock bracket from the sandbox, or the sandbox clock jumped (its pull brackets do not meet) |
| `partial`, `lost` | inside records up to a point | the reason the kit gave |
| `host` | host calls only | the in-box kit could not be installed (no writable directory, the install exec failed or timed out) |
| `open` | what was recorded until the capture ended | no stop recorded; with inside records, "up to the last pull" |

### Clocks

Every inside stamp is on the sandbox's own clock. Each pull (and the install exec) prints the sandbox clock between the host's send and receive, which bounds the offset: `inside - t1 <= offset <= inside + res - t0`, where `res` (`in_res`) is the reading's resolution: 1 µs, or 1 s where `date` has no `%N` (busybox), in which case the poller's first line finds the moment the second turns. The builder intersects every bracket of a sandbox:

- a local backend (any backend not in `REMOTE_BACKENDS`) whose brackets contain 0, or that has none: `clk = "host"`, nothing shifted.
- a remote backend (`hf-sandbox`, `e2b`, `daytona`, `modal`, ...) or a local one whose brackets exclude 0: `clk = "sb"`, stamps shifted by the midpoint, `unc` = half the width.
- brackets that do not meet, or a remote backend with none: `clk = "dur"`, `unc = -1`. Lengths are true; the first inside stamp is placed where the sandbox came up, and the viewer draws such commands with a dashed outline.

```
host clock   t0: pull sent ──────────────────────────── t1: reply received
box clock                    in_clk: read in between
             in_clk - t1  <=  offset (box - host)  <=  in_clk + res - t0
```

No subtraction mixes clocks: a command's wall time is the difference of two stamps from the same sandbox. Host records carry their host's wall clock as is, so with OpenEnv servers on several hosts sharing one capture directory the hosts' clocks have to be in sync; each box's stamps are mapped to the clock of the server that pulled them.

### Joins

```mermaid
flowchart LR
  subgraph RWK["rollout worker: rollout.jsonl"]
    RO["TRL rollout<br/>rollout: id"]
    EXT["ext<br/>ro, trial, cap"]
  end
  subgraph SRV["OpenEnv server: ext/envsrv-host-pid.jsonl"]
    TRI["trial<br/>trial hash, keys"]
    SB["sandbox<br/>sbx0, sbx: sb, trial"]
    TOOL["host call<br/>tool: a.sb"]
    PRQ["model call<br/>preq: cap"]
  end
  subgraph BOX["pulled from the box, same server log, box clock"]
    CMD["command<br/>icmd: sb, pid, ppid"]
    PROC["process<br/>iproc: sb, pid, ppid"]
    STK["stack window<br/>istk: sb, pid, anc"]
  end
  RO ---|"ro"| EXT
  EXT ---|"trial hash, cap in trial.keys as a check"| TRI
  RO -.-|"trial.ro in the rollout child, or time overlap"| TRI
  TRI ---|"trial"| SB
  TRI ---|"preq.cap in trial.keys"| PRQ
  SB ---|"log file and sb"| TOOL
  SB ---|"log file and sb"| CMD
  SB ---|"log file and sb"| PROC
  CMD ---|"the exec whose window holds the command's start"| TOOL
  PROC ---|"ppid walk to the nearest command alive then"| CMD
  STK ---|"pid or an ancestor in anc, alive at the window's middle"| CMD
```

- TRL rollout → trial: the trial name OpenEnv returned (`ext.trial`), cross-checked with the session hash (`ext.cap` among the trial's `keys`). With Harbor in the rollout child, the `trial` record names its rollout itself (`trial.ro`).
- A TRL rollout whose result was lost (`ext.trial` null, `err: "transport"`): paired with the one unclaimed trial whose window overlaps it, when each has exactly one such candidate (`join: "time"`). Otherwise both stay unjoined; the trial gets a rollout row of its own (`join: null`) and counts in `trials_without_rollout`.
- Model call → trial: the session hash on the request (`preq.cap`) is one of the trial's `keys` (hashes of its agent config's values, where the session key sits).
- Sandbox → everything recorded about it: its log file and its `sb` there; the builder renumbers sandboxes run-wide.
- Command → its parent command, and process → its command: the nearest ancestor that is a command, walking the poller's process tree (`pid` → `ppid`) and matching on time (pids are reused; bash commands are keyed on pid and start time).
- Command → host exec: `x`, the shortest exec (outside start and stop) whose window holds the command's start (on a durations-only sandbox, the agent-run exec), also on that call's attributes in `extra/tools.json` (`a.sb`, `a.x`).
- Stack window → command: the command alive at the window's middle under its process, else under the nearest ancestor in `anc`.
- Command naming: the first word of the command. When that is `cd`, `export`, `set`, `timeout` or `env`, the command is named after its longest child process (`cd /app && pytest` is `pytest`).

## Settings

All are read by the OpenEnv server (or the rollout child, for Harbor inside it) from its environment. Their costs are in [Costs](#costs).

| Variable | Default | What it does |
|---|---|---|
| `AGPROF_SANDBOX_STACKS` | unset (off) | `N`: CPU stacks of the agent's Python processes in one agent sandbox in N; `1` samples every one (recommended) |
| `AGPROF_SANDBOX_STACKS_RATE` | `10` (Hz, 1-200) | py-spy's sampling rate |
| `AGPROF_SANDBOX_STACKS_CHUNK_S` | `2` (s, 1-60) | the windows samples are cut into (one `istk` record each, the finest time a flame can be cut to) |
| `AGPROF_SANDBOX_PULL_S` | `30` (s) | how often the kit's records (and, on HF Sandboxes, the stacks files) are pulled; also how long one py-spy run lasts. A longer period loses more of a box that dies between pulls |
| `AGPROF_SANDBOX_ARGS` | unset | `1`: also record each command's text (first 120 characters). See [Privacy](#privacy) |
| `AGPROF_ENVSRV_PYSPY` | `30:60` | the OpenEnv server's own py-spy window when the trainer's does not come: `S:D`, D seconds from S seconds after its first trial; `0` turns it off |
| `AGPROF_PYSPY` | `py-spy` on `PATH`, else next to the server's Python | the py-spy binary to use |

## What the viewer shows

Everything sits in the drilldown's **Sandboxes** section, with two tabs, **All rollouts** and **One rollout**, plus lanes on the timeline. The sandboxes lane, Tools → Slowest rollouts, a finding's "Show the sandboxes" and a row of the long, open and failed commands all open that section. Nothing is drawn for data that was not captured: a sandbox without the kit has no command rows, and its detail panel says why.

**Phase seconds.** One rollout, as the viewer splits it:

```
rollout start                                                                              rollout end
|before|wait|start|agent install|            agent run             |download|verifier|stop|after|
                                 |model call|tools|own time|model call|...
before: before the sandbox was asked for    wait: for a start slot
after:  after the sandbox stopped, or after its last recorded call, or still running at the end
```

**Agent install** is the trial's `setup` phase: every host call between ENVIRONMENT_START and AGENT_START. That's the agent install and anything else the task's setup runs before the agent starts.

A rollout's wall is cut in time order: every instant counts once, to the phase running then (waiting for a start slot, start, agent install, agent run, download, verifier, stop), else to the time outside them (before the sandbox was asked for, between phases, after the last one). So a rollout's phases and its outside time add up to its wall, and every view gives the same numbers. The agent run is the agent-phase host calls, from the first asked to the last done; with none, the command that holds the agent; with neither, the first to the last model call.

**All rollouts.**

- A header with rollouts, sandboxes, backends, rollout wall p50/p90, model calls and commands; capture-level chips (click one to filter), and chips for boxes left running, inside records cut or lost, commands with no end, the servers' caps.
- Findings when the cost shows: stacks sampling's load, and a slow start or install when its median is over 3 s. The slow finding states only what was measured ("Sandbox start takes 3.01 s (median)"), adds the OpenEnv server's loop stalls when they were 2 % of its time or more, or one of 0.5 s or more, and points to [Making sandboxes start fast](#making-sandboxes-start-fast). The same lines reach `agprof check`.
- One line per OpenEnv server: its loop busy share in py-spy's samples, its loop thread's CPU, and its stalls.
- **Where sandbox time goes**: the mean seconds per rollout by phase and outside any phase, and inside the agent run: model calls, tool commands, and the agent's own time.
- The list, 50 a page: one bar per rollout with its phases on one axis, then wall, start, install, agent, verifier, outside, commands, failed exits, model calls. Cells at or above the run's p90 are shaded; headers sort.
- **Long, open and failed commands**, and folded **Details**: why levels are not full, time to ready by image (cold and warm), every program the agent ran, the host's calls by name, boxes left running.

**One rollout.**

- **The headline**: a sentence that adds up the rollout, for example "49.2 s rollout = 35 ms before the sandbox + 16.5 s start + 17.4 s agent install + 14.1 s agent run + 1.11 s stop. Agent run 14.1 s: 1.30 s waiting on 8 model calls, 90 ms running 7 tool commands, 12.8 s the agent's own time", with two bars.
- **The agent run on one lane**: every model call, tool command and stretch of the agent's own time at its place. Hover for details, click to open, ←/→ to step.
- **Several agents** (sandboxes tracked for two or more agents, [Setups](#setups)): a table with one row per agent (its sandboxes, its agent run, and how much of it went to model calls, exec calls and its own time, which includes waiting for teammates), then **The agents, one lane each**: each agent's model calls, exec calls and own time on one axis. The headline above counts every agent's calls on one clock. Clicking an agent's row or a segment of its lane makes it the agent that **Turn by turn** and the detail panel show; **Processes and host calls** lists every sandbox, named after its agent.
- **The detail panel** of what is selected, with stacks a flame of the samples taken in it and a self-time table.
- **Turn by turn**: a row per turn, from each model call through the tool commands it led to and the agent's own time until the next call.
- **Processes and host calls**: the waterfall of the whole rollout: the host's calls into the box, every command inside under the command that started it, and the processes under each, with wall, CPU and status.

**Timeline.** The sandboxes lane is described in [GUIDE.md](GUIDE.md#the-lanes).

**The OpenEnv server.** An "OpenEnv server event loop" lane: red where the loop was blocked (darker the longer, 1 s and more is full red), and a black line for the CPU of the loop's thread (up to one core). With several servers it is one summary row, "OpenEnv server event loop (N servers)", that a click opens into one row per server ("OpenEnv server 0", ...). In the drilldown, "OpenEnv server" (or "OpenEnv servers (N)", which opens on a table: host index and pid, caps, trials, sandboxes, model calls, loop busy share, loop CPU, stalls). A server's view has **Event loop stalls** and **Event loop flame** ([GUIDE.md, Rollout worker](GUIDE.md#rollout-worker)); in older captures without `stall` records, the stalls have no stack. Host names stay out of bundles: hosts are numbered 0, 1, ...

## Records

On the host:

| Record | Where | Fields |
|---|---|---|
| `tool` | every environment call | `name` (`start`, `stop`, `exec <program>`, `upload_dir`, ...), `tq` (asked), `t0`, `t1`, `ok`, `ro`; `a = {src: "sandbox", phase, sb, rc, in_ms}` |
| `sbx0`, `sbx` | an environment built, stopped | `sb`, `trial`, `role`, `backend`, `image` (hash), `sub` (in `sbx0`: its agent's index in the rollout, see `actor`, when it has one); `t_ask`, `t_up`, `t_ready`, `t_down0`, `t_down1`, `ok`, `err`, `n_exec`, `in_state` |
| `tev` | every Harbor trial event; for HF Sandboxes driven directly, `environment-start` and `agent-start` | `ev`, `t`, `ro` (the trial) |
| `trial` | a trial starts; for HF Sandboxes driven directly, a rollout's first sandbox (`agent: "hf-direct"`, `task` null, one key); for sandboxes given to `track`, the same with `agent: "direct"` | `t`, `trial`, `task` (hashes), `agent`, `installed` (the agent is a Harbor installed agent, so it runs inside the box), `keys` (hashes of the agent's env and kwarg strings, at any depth), `ro` (the TRL rollout when the trial runs in the rollout child) |
| `preq` | a model call through the capture proxy, or one a rollout that drives HF Sandboxes itself makes | `cap` (session hash), `t0`, `t1`, `p`, `c`, `st` (HTTP status or error type), `ro`, `sub` (the agent's index, see `actor`); one per attempt |
| `ext` | a TRL rollout's `wait_for_completion` | `ro`, `trial`, `cap`, `ok`, `err` (`transport` when the server call failed and no trial is known), `t0`, `t1` |
| `sbsrv` | the OpenEnv server's log opens | `caps`: `MAX_CONCURRENT_ENVS`, `OPENENV_HARBOR_MAX_SANDBOX_STARTS` when set; `stacks_every`: `AGPROF_SANDBOX_STACKS` (0 when off) |
| `lag` | the OpenEnv server's loop woke its 100 ms heartbeat 50 ms or more late | `t0`, `t1`: the time the loop was blocked |
| `lcpu` | once a second, from the same heartbeat | `t0`, `t1`, `cpu`: CPU seconds the loop's thread used between them |
| `stall` | the same stall as a `lag`, from the heartbeat's watchdog thread | the loop thread's stacks during the stall, the running task, and its time on CPU, waiting for a core and off CPU ([HOOKS.md, Event-loop stalls](HOOKS.md#event-loop-stalls)) |
| `srvstk` | the OpenEnv server's own py-spy run starts (or cannot, or its window never came), and ends | at start `on`, `how` (`trainer` or `fixed`), `rate`, or `on: false` and `why`; `thread` (the thread whose loop runs the sandbox calls); at the end `how`, `t0`, `t1`, `rate`, `rc`, `thread`, `file` (relative to the log's directory), `why` when it wrote nothing |

Inside a sandbox (read back by the puller; times on the sandbox's own clock, CPU in seconds, RSS in bytes):

| Record | From | Fields the builder reads |
|---|---|---|
| `sbkit` | the install exec, right after `start` | `sb`, `trial`, `t0`, `t1` (host send and receive), `ok`, `in_state`, and when it worked `in_clk`, `in_res`, `in_pid1` (the box's PID 1 start), `btime`, `pidns`, `cg_own` |
| `sbpull` | each pull exec | `sb`, `t0`, `t1`, `in_clk`, `in_res`, `bytes`, `ok`, `final`, `rec` (poller alive), `bad` (lines dropped), `n`, `err` |
| `icmd` | the bash hook (`src: "sh"`) or the Python hook (`src: "py"`) | `sb`, `pid`, `ppid`, `t0`, `t1` (null when still running at the final pull; then `noend`), `rc`, `u`, `s`, `name`. For bash, `rc` is null, `t1` is last seen running and `t1_hi` the tick that found it gone |
| `iproc` | the process poller (every 0.5 s) | `sb`, `pid`, `ppid`, `comm` (its latest name), `t0` (from the kernel's start time), `t1` (last seen alive), `t1_hi` (seen gone), `u`, `s`, `rss`, `open` |
| `ires` | the poller, when the sandbox has its own cgroup (1 Hz) | `sb`, `t`, `cpu`, `thr` (cumulative seconds), `nthr`, `mem`, `peak`, `oom` (read, not drawn yet) |
| `sbstk` | stacks, at start and at stop | `sb`, `on`, `how` (`host`, `host-nsenter`, `inside`), `why` (when off), `rate`, `chunk_s`, `pid` (`inside`: the sampler's box pid); at stop `chunks`, `samples`, `runs` (py-spy processes started), `capped`, `why` |
| `istk` | stacks, one per window of a py-spy run | `sb`, `pid` and `anc` (box pids of the process and its ancestors, nearest first), `t0`, `t1`, `clk` (`host` or `sb`), `n` (samples), `file` (py-spy's raw format, relative to the log's directory: `ext/stacks/...`) |

## In the bundle

Times are seconds since the run's start (`meta.t0_unix`), on the host clock. A value that was not captured is `null`, never 0.

- `extra/tools.json`: the host calls join the tool rows; their attributes carry `sb` (run-wide sandbox number) and `x` (the call's place among its sandbox's calls).
- `extra/sandboxes.json`, one row per sandbox: `sb`, `ro`, `sub` (its agent's index in the rollout, named in `rollouts.json` `names`; null when the sandbox was not tracked for an agent), `trial`, `role`, `backend`, `image` (hash); `t_ask`, `t_up`, `t_ready`, `t_down0`, `t_down1`, `ok`, `err`, `n_exec`; the ready split `start_wait` (start-slot wait, already included in `ask_up` and `ask_box`: do not add it to them), `ask_up`, `ask_box` and `box_healthy` (when the box's PID 1 start falls inside the start), `up_setup`, `setup_agent`; `ready_s` and `ready_at` (asked to `agent` start, else to the `first call` answered, else to `up`); `cold` (first start of its image in the run); `phase_s`; `clk`, `clk_lo`, `clk_hi`, `clk_n`; `level`, `why`; `alive_at_end`; `n_cmd`, `n_cmd_failed`, `n_proc` (null without inside records), `n_pull`, `t_last_pull`.
- `extra/sbcmds.json`, one row per command inside, columns `sb`, `ro`, `x`, `pid`, `ppid`, `parent` (row index of the command that started it), `depth`, `t0`, `t1`, `t1_hi` (bash-only commands: seen gone; their `t1` is last seen running), `unc` (clock bound in seconds; 0 same clock; -1 durations only), `rc` (null for bash-only commands), `u`, `s` (CPU in seconds, of the command and everything under it: for a `py` row the `RUSAGE_CHILDREN` delta of the call that reaped it; for a bash-only row its own process, the processes it ran and the commands under it, as of the poller's last tick), `name`, `src`, `open` (still running at the final pull), `run` (the agent-run command that holds the agent process).
- `extra/sbprocs.json`, the 64 longest processes per sandbox: `sb`, `ro`, `cmd` (row index in `sbcmds`, or null), `pid`, `ppid`, `comm`, `t0`, `t1`, `t1_hi`, `unc`, `u`, `s`, `rss`, `open`, `agent`; the rest under `folded`: `sb`, `ro`, `comm`, `count`, `wall`, `cpu`.
- `extra/sbstacks.json`, one row per (chunk, stack): `sb`, `ro`, `pid` (box pid), `t0`, `t1` (the chunk), `cmd` (row in `sbcmds` it ran under, or null), `stack` (index into `stacks`), `n` (samples); `stacks`: lists of frame indices, root first; `frames`: frame names, run-wide. `sandboxes.json` gains `stk` (true: sampled, false: off, null: not asked), `stk_how`, `stk_why`, `stk_n` (samples in the bundle), `stk_rate`, `stk_skip` (the agent's `comm` when stacks were on, the agent lived past 1 s and py-spy has no sample of it: a non-Python agent; else null), `stk_miss` (true when the same holds for a Python agent: py-spy did not sample it).
- `extra/rollouts.json` gains `sb`, `sb_s` (seconds by phase), `trial`, `join` (`trial`, `same process`, `time`, or null) and `agent_split`: inside the agent-run exec (for HF Sandboxes driven directly and tracked sandboxes, from the first to the last model call; their model calls are the `preq` records, else the rollout's own requests), `window`, `between` (no model call in flight), `calls`, and with inside records `tools`, `agent_cpu`, `other`, `n_tools` (`approx: true` on a durations-only sandbox, where tool time is the sum of the calls' lengths).
- Model calls become the rollout's requests (its generation lane).
- `extra/envsrv.json`: `servers`, one per OpenEnv server log in file order: `i`, `key` (`envsrv_<i>`), `name` (`envsrv-h<host>-<pid>`, or `envsrv-<pid>` in captures whose log names have no host), `pid`, `host` (an index, 0, 1, ... in file order, never the host name; null in older captures), `caps` (its `sbsrv` caps), `lag` ([t, seconds blocked] per stall), `cpu` ([t0, t1, share of one core] of the loop's thread), `span_s` (from its first to its last record in the run), `lag_n`, `lag_s`, `lag_max_s`, `cpu_share`, `trials`, `sandboxes`, `model_calls` (counts of its `trial`, `sbx0` and `preq` records), `stalls` (its loop's stalls with stacks, as `extra/loop_stalls.json` for the rollout worker: build/stalls.py; null without `stall` records), `stacks` (`how`, `window`, `samples`, `busy`: the share of the loop thread's samples that were not idle; or `how` and `why`).
- `flames/envsrv_<i>.json`: the server's py-spy flame of its event loop's thread (the thread whose loop runs the sandbox calls, named in `srvstk`; in older captures MainThread when it runs a loop, else the thread with the most samples under a loop runner or `_run_once`), in the vLLM flames' format with every stack kept (no 0.2 % cut: the loop runs many short stacks), plus `thread` and `idle_samples`; its status in `capture.collectors.flames` like the others.
- Series `sandbox/{starting,idle,busy,stopping,waiting}` on the telemetry grid when there is one; `sandbox/cap` and `sandbox/start_cap` only when the OpenEnv server had `MAX_CONCURRENT_ENVS` or `OPENENV_HARBOR_MAX_SANDBOX_STARTS` set. The viewer's lane counts from the table instead, so it needs no telemetry.
- `meta.summary.sandbox`: trials, sandboxes, joins (`rollouts_joined_by_time`, `trials_without_rollout`), model calls, levels, clocks, `commands`, `commands_failed`, `processes`, ready p50/p90/max, `alive_at_end`, `caps` (summed over the OpenEnv servers), `caps_by` (each server's value, in file order, when there are several), `stacks` (sampled sandboxes and samples), `stacks_every` (`AGPROF_SANDBOX_STACKS`: 1 sandbox in N, 0 off, null when the capture predates it), `stacks_cost` (`peak` sampled sandboxes alive at once, py-spy `runs` and `samples`, `cores`: py-spy's estimated CPU while they ran, `agent_p50_on` / `agent_p50_off` / `agent_delta` with 1 in N > 1, and `warn`: see [Costs](#costs)), `slow` (the slow start or install findings, null when the medians are 3 s or less), `envsrv` (per OpenEnv server `i`, `host`, `caps`, `span_s`, `lag_n`, `lag_s`, `lag_max_s`, `cpu_share`, `trials`, `sandboxes`, `model_calls`, `stacks`).

## Costs

Measured on CPU benches (local Apptainer boxes, a stub model in place of vLLM, the agent doing real tool calls) and on one GPU run (a 1.7B model with LoRA on one H100, 32 rollouts in flight). [SANDBOX_CASE_STUDY.md](SANDBOX_CASE_STUDY.md) has the full tables.

| What | Cost |
|---|---|
| bash hook | about +0.3 ms per `bash -c` |
| Python hook | about +0.04 ms per subprocess call |
| `/proc` poller | grows with the processes it walks: 1.5 % of a core with 10, 2 % with 55, 3.6 % with 200, 17 % with 1,000, 52 % with 3,000. Past about 5,000 processes its last tick can outlast the final pull's wait, and what it had not listed yet comes out still running |
| pulls | one exec into each box every 30 s and one before `stop` (bounded to 3 s, which holds up `stop`) |
| py-spy per sampled process | about 4.5 ms of CPU a second at 10 Hz (0.45 ms a sample with `--idle`), plus 14 ms per py-spy start |
| the samplers' `/proc` walks | about 0.3 cores at 16 sampled boxes |
| stacks in every box, 10 Hz, 16 boxes at once | rollout wall p50 15.34 s against 15.50-16.14 s over four runs with stacks off: inside the noise. At 20 Hz: +2.5 % |
| the same at 96 boxes at once | 229 against 235 rollouts/min (-3 %); runs of one arm differ by a few percent |
| the OpenEnv server's own py-spy, 100 Hz for 60 s | 227 against 229 rollouts/min |
| stacks on HF Sandboxes | an 8 MB upload on each sampled box's start path (50-100 ms measured, bounded to 8 s) |
| a CPU-bound loop under py-spy | no measurable slowdown at 20 or 100 Hz; py-spy used 0.5 % of a core at 20 Hz, 2 % at 100 Hz |
| bundle size | 38 KB compressed for the stacks of 169 sandboxes on the GPU run; frames are what grows (an agent with a large HTTP stack has hundreds) |

Recommended: `AGPROF_SANDBOX_STACKS=1` at 10 Hz. Raise the rate only for a few sandboxes (N=4 or more). Python tools that live under 1 s are never sampled.

**The warning.** The builder estimates sampling's CPU on the server's node from what the bundle has: py-spy runs × 14 ms + samples × 0.45 ms (plus 0.075 cores per sampled box alive for captures from before the shared `/proc` walk). With 1 sandbox in N > 1 it also compares the sampled sandboxes' agent phase p50 with the unsampled ones'. `agprof check` (a `WARNING` line) and All rollouts show the warning when 8 or more sampled sandboxes were alive at once and the estimate is 0.5 cores or more, or the sampled agent phase was 5 % slower.

## Making sandboxes start fast

When the slow start or install finding shows up:

- **Check the OpenEnv server first.** Start and install run on the server's event loop. If the finding names the server's stalls, see its lane and view ([The OpenEnv server](#the-openenv-server)) before the image, and spread rollouts over several servers.
- **Bake into the image what every box redoes.** With a writable overlay that is thrown away between boxes, the backend's own bootstrap (for Harbor on Apptainer: `apt-get update` and its in-box exec server's venv) and the agent install run in every box. Running them once in the image makes them find their work done.
- **Run the image from local disk.** For Apptainer, an image unpacked to node-local disk skips the FUSE helpers each `.sif` box runs.
- **Keep boxes warm.** A pool of started sandboxes takes start out of the rollout; that is a Harbor and OpenEnv feature.

[SANDBOX_CASE_STUDY.md](SANDBOX_CASE_STUDY.md) does each step for Harbor on Apptainer with mini-swe-agent, with the commands and the measured gain.

## Limits

- A remote OpenEnv server, or a backend whose box processes the host cannot see and that is not `hf-sandbox`, gets no stacks inside the box; pooled HF Sandboxes get none either.
- The Python hook goes to the agents in `PY_AGENTS` (`capture/sandbox.py`), today mini-swe-agent only. Another Python agent gets the bash hook and the poller only: its commands have no exit code and their ends are known to ±0.25 s (half a poller tick).
- A command only the bash hook saw has no exit code: getting it needs an EXIT trap, which stops bash from exec'ing the last command and changes how the command dies.
- A Python embedded in another binary is not found by its executable's name and is not sampled.
- Agent CPU between model calls is the agent process's total over its life, capped by the time left between calls: the poller gives a total, not when it was spent.
- `ires` (cgroup counters) is read but not drawn.
- The time join pairs a lost result with a trial by window overlap only: the `ext` record of a lost result carries no task name.
- A durations-only sandbox's inside rows have true lengths but guessed positions, and the viewer says so.
- Tracked sandboxes: no in-box kit (each command is one host call, level `host`), so no processes or stacks inside. Their phases are `setup` until the rollout's first model call and `agent` after it, rollout-wide: with several agents, an agent's first exec after a teammate's first model call is `agent`. A grade run after the last model call is `after`, not `verifier`. Only an object's own methods are wrapped, on the instance: a box replaced by a copy (`copy.copy`) is not tracked.
- HF Sandboxes driven directly: a sandbox reattached with `Sandbox.connect` is not seen (wrapping it would count `Sandbox.kill(id)`, which reattaches, as a sandbox of its own). Every model-route POST the rollout makes counts as the agent's, so an LLM judge or reward model called from the rollout moves its last model call, and the verifier's commands before it count as `agent`. The tool calls of a last turn the model never saw (an agent stopped at its turn limit) count as `grade`. Streamed model calls are not recorded. Sandbox calls the harness runs on a thread pool of its own are not nested under TRL's thread call, so their time is counted once more. With no TRL rollout id, the trial is the context's, and one context's rollouts are told apart only by their sandboxes being gone.

## Privacy

- Trial, task and image names and session ids are 8-hex hashes. No command output, environment, path or provider id is recorded.
- Programs and `comm` are kept only as base names matching `[A-Za-z0-9._+-]{1,32}`. A base name can still name the task's own script (`./solve_parser.sh`). Command text (first 120 characters) is recorded only with `AGPROF_SANDBOX_ARGS=1`; it can hold paths, task content and secrets passed on the command line.
- The `trial` record's `keys` are hashes of the agent config's env and kwarg values (that is how a model call finds its trial): no value is stored, but a short, guessable value (a model name, a flag) can be confirmed by hashing candidates.
- py-spy records function names, file names cut to the module path or base name, and line numbers; no local variables, arguments, command lines or environment. Bundles with stacks show the agent's and its tools' own file names, which can say something about the task.
- What the agent can observe: `BASH_ENV` (and `PYTHONPATH`) in the agent-run exec's environment; in a hooked bash, `set` also lists `BASH_ARGC`, `EPOCHREALTIME` and `PIPESTATUS`, and `bash -x` traces the line that sources the image's own `BASH_ENV`. No trap, function or `__agprof_*` variable is left behind.

## Hook points

Names checked against Harbor 0.25.0, OpenEnv 0.15.0 (`harbor_env` from its v0.15.0 tag), huggingface_hub 2.5.0 (and 1.31.0 with openai 2.x for the direct path), Starlette and httpx as OpenEnv 0.15.0 resolves them. Each is probed in `capture/compat.py` (`SANDBOX_MODULES`) when its module is imported, a missing one turns that one component off with a status line in the `auto` record, and `tests/test_sandbox.py::test_names_exist_in_the_pinned_versions` resolves them all against the installed versions.

| What | Name | Public | If it is missing |
|---|---|---|---|
| reach each environment | `harbor.environments.factory.EnvironmentFactory.create_environment_from_config` | yes (a public classmethod) | the `ENVIRONMENT_START` hook adopts `trial.agent_environment`; a separate verifier environment is then not seen |
| which agents run inside | `harbor.agents.installed.base.BaseInstalledAgent` (`isinstance(trial.agent, ...)`) | yes | status `installed_agent` off: no agent counts as installed, so only the oracle gets the kit's hooks |
| the trial's agent and environment | `trial.agent`, `trial.agent_environment` (instance attributes, `SANDBOX_READS`) | yes | status `trial_reads` names the missing one; the agent's class name and the adoption above are skipped |
| the kit's env vars over the agent config's | `BaseEnvironment.scoped_exec_env` (Harbor's overlay of `AgentConfig.env` on the agent's execs, which beats the per-exec env) | yes | status `environment_reads` names it; the kit's vars then go in the per-exec env, where the agent config's `PYTHONPATH` or `BASH_ENV` override them. Used only when the agent config sets one of the two |
| time each call | the environment instance's `start`, `stop`, `exec`, `upload_file`, `upload_dir`, `download_file`, `download_dir` (BaseEnvironment's abstract methods), wrapped on the instance | yes | that method is not timed |
| trial phases | `Trial.run` (wrapped), `Trial.add_hook`, `TrialEvent` | yes | no trial record, no phases: every call is `setup` |
| sandboxes a harness drives itself | `huggingface_hub.Sandbox.create`, `SandboxPool.create`, `Sandbox._kill` (what `kill()` and the context manager's exit call on an instance), `Sandbox.image` (read, hashed), `SandboxFiles.read`, `write`, `upload`, `download`, `list`, `stat`, `exists`, `delete`, `mkdir` (module `huggingface_hub._sandbox`) | `_kill` and the module path private | those sandboxes are not seen |
| their agent's model calls | `httpx` and `httpx2` `AsyncClient.send` and `Client.send` (non-streamed POSTs to a model route by a rollout that has such a sandbox; the trial is found by the TRL rollout id, else by the context; streamed calls are left out) | yes | no model calls, every call stays `setup` |
| HF server-side time | `huggingface_hub.Sandbox.run` (patched where it is defined, the module `huggingface_hub._sandbox`) | class public, module path private | no `in_ms` |
| model calls: whose | `starlette.applications.Starlette.__call__` (the ASGI entry of the capture proxy, read: `path`, the bearer token) | yes | no model calls |
| model calls: timing | `httpx.AsyncClient.send`, `httpx2.AsyncClient.send` (POSTs made while serving a model route) | yes | no model calls |
| TRL rollout to trial | `harbor_env.harness.HarborSession.wait_for_completion`, reads `result.trial_name`, `session_id`, `ok`, `exception_type` | yes (`harbor_env` is not on PyPI) | trials get rollout rows of their own |

Not used, on purpose: OpenEnv's `SessionRegistry.resolve` and `InferenceClient.completion` (private to the proxy); the bearer token on the incoming request is the same session id, and httpx is what the proxy sends with.
