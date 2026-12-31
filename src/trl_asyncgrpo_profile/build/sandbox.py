"""
Sandboxes, trials and model calls (capture/sandbox.py) -> the bundle's tool rows, `extra/sandboxes.json`, rollout
columns, series and summary; and the text timeline `agprof sandbox` prints. Standard library only.

Inputs: the rollout child's `rollout.jsonl` (and its session worker processes' `rollout_w<k>.jsonl`) and every
`ext/*.jsonl` (an OpenEnv server under `agprof exec --out`, or a driver). Each file numbers its own sandboxes, so a
sandbox is (file, sb) here and gets one number for the run.

Join: a TRL rollout -> its trial by the `ext` record's trial hash (the trial name OpenEnv returned), cross-checked
with the capture session hash against the trial's key hashes; a trial built in the rollout child itself (white-box
Harbor) carries the rollout it ran in. A model call (`preq`) -> its trial by the session hash. A TRL rollout whose
result was lost (`ext.trial` null) is paired by time with the one trial nobody claimed whose window overlaps it,
when exactly one such pair exists (`join: "time"`). A trial no TRL rollout claims (an OpenEnv server profiled alone, or
an ambiguous lost result) gets a rollout row of its own, so its sandbox rows still have a rollout to sit in.

Inside a sandbox (the in-box kit's `icmd`, `iproc`, `sbpull` records): every stamp is on the sandbox's clock. The
builder bounds that clock's offset from the host's with each pull's send/receive bracket, then writes the commands
(`extra/sbcmds.json`, nested by parent pid, tied to their rollout and to the host exec they ran under) and the
processes (`extra/sbprocs.json`) on the host clock, with the bound as `unc`.

Stacks (capture/sandbox_stacks.py: `istk` chunks of py-spy samples, `sbstk` status): frames interned run-wide, one row
per (chunk, stack) in `extra/sbstacks.json`, each chunk tied to the command its process ran under, by the process's
ancestry (box pids) at the chunk's middle.

The OpenEnv servers (`ext/envsrv-<host>-<pid>.jsonl`, `envsrv-<pid>.jsonl` in older captures; numbered 0, 1, ... in file
order): their event loop's lag (`lag`), the loop thread's CPU (`lcpu`), their caps (`sbsrv`) and their own py-spy run
(`srvstk`, `ext/flame_<log name>.txt`) -> `extra/envsrv.json` and one flame per server, `envsrv_<i>`, of the loop's
thread only. Host names stay out of the bundle: a server's host is an index, 0, 1, ... in file order.
"""

import bisect
import collections
import math
import os
import re

from .stalls import build_stalls
from .util import clean_frame, jl, merge, quantile, subtract, union_len


PHASES = ("session", "start", "setup", "agent", "after", "download", "grade", "teardown", "exec")
LEVEL_WHY = {"no kit": "in-box kit not installed"}
# Backends whose sandbox runs on another machine, so its clock is not the host's. Any other backend (Apptainer,
# Podman, Docker, a local box) shares the host kernel's clock unless its pull brackets say otherwise.
REMOTE_BACKENDS = ("hf-sandbox", "e2b", "daytona", "modal", "runloop", "gke", "islo", "tensorlake")
# the agents of a trial whose rollout drives its sandboxes itself: HF Sandboxes (capture/sandbox.py DIRECT_AGENT), or
# any sandbox given to `track` (TRACK_AGENT)
DIRECT = ("hf-direct", "direct")
SLACK_S = 0.002  # a same-clock sandbox's brackets may miss 0 by this much (the stamps are rounded)
WRAPPERS = ("cd", "export", "set", "timeout", "env")  # a command named by one of these is named by its longest child
POLL_S = 0.6  # the poller sees a process up to one tick (0.5 s) after it started
PROCS_KEPT = 64  # processes per sandbox kept in detail; the rest are folded by name
INNER = ("icmd", "iproc", "ires", "sbpull", "istk", "sbstk")
_STACK_LINE = re.compile(r"(.{1,8000}) (\d{1,9})")
MAX_FRAME = 200  # characters per frame name
_PY = re.compile(r"python[0-9.]*")  # a Python process's comm, as capture/sandbox_stacks.py tells one


def ext_files(raw):
    d = os.path.join(raw, "ext")
    if not os.path.isdir(d):
        return []
    return [(f[:-6], jl(os.path.join(d, f))) for f in sorted(os.listdir(d)) if f.endswith(".jsonl")]


def ext_window(raw):
    """(first, last) time of the records under ext/, or None: the run window of a capture with no trainer."""
    ts = []
    for _, recs in ext_files(raw):
        for r in recs:
            if r["k"] in ("icmd", "iproc", "ires"):  # stamps on a sandbox's own clock
                continue
            for k in ("t", "t0", "tq", "t1", "t_down1"):
                if isinstance(r.get(k), (int, float)):
                    ts.append(r[k])
    return (min(ts), max(ts)) if ts else None


def clock_bounds(brackets):
    """
    Bounds on a sandbox clock's offset from the host's (`inside - host`), from exec brackets `(t0, t1, inside, res)`:
    the host sent the exec at t0, got the answer at t1, and the sandbox read its clock in between with resolution `res`
    (1 s for busybox `date`, which truncates), so `inside - t1 <= offset <= inside + res - t0`. Returns `(lo, hi, n)`; lo and hi are None when there is no bracket or
    the brackets do not meet (the sandbox clock jumped, e.g. a VM restored from a snapshot).
    """
    lo, hi, n = None, None, 0
    for t0, t1, inside, res in brackets:
        if not all(isinstance(v, (int, float)) for v in (t0, t1, inside, res)) or t1 < t0:
            continue
        n += 1
        a, b = inside - t1, inside + res - t0
        lo = a if lo is None else max(lo, a)
        hi = b if hi is None else min(hi, b)
    if n and lo > hi:
        return None, None, n
    return lo, hi, n


def clock_of(backend, brackets, inside):
    """
    How to put this sandbox's inside stamps on the host clock: `(clk, offset, unc, lo, hi, n)`. `clk` is `host` (same
    clock, offset 0), `sb` (offset from the brackets, `unc` its half-width) or `dur` (no usable bound: durations only,
    `unc` -1). `inside`: whether there are inside records at all.
    """
    lo, hi, n = clock_bounds(brackets)
    remote = str(backend or "") in REMOTE_BACKENDS
    if n == 0:
        return ("dur", None, -1, None, None, 0) if remote and inside else ("host", 0.0, 0.0, None, None, 0)
    if lo is None:
        return "dur", None, -1, None, None, n
    if not remote and lo - SLACK_S <= 0 <= hi + SLACK_S:
        return "host", 0.0, 0.0, lo, hi, n
    return "sb", (lo + hi) / 2, (hi - lo) / 2, lo, hi, n


def pair_by_time(lost, free):
    """
    Lost TRL rollouts `[(ro, t0, t1)]` with trials nobody claimed `[(trial, t0, t1)]`: pairs whose windows overlap,
    kept only where the rollout has exactly one candidate trial and that trial exactly one candidate rollout. Returns
    {trial: ro}.
    """
    cand = {ro: [th for th, a, b in free if a < t1 and b > t0] for ro, t0, t1 in lost}
    back = collections.Counter(th for ths in cand.values() for th in ths)
    return {ths[0]: ro for ro, ths in cand.items() if len(ths) == 1 and back[ths[0]] == 1}


def server_names(names):
    """{log name: (name for the bundle, host index, pid)} of the OpenEnv server logs among `names`, in file order. Host
    names stay out of bundles: `envsrv-<host>-<pid>` becomes `envsrv-h<i>-<pid>` with host index i (0, 1, ... in file
    order); an older `envsrv-<pid>` keeps its name, with no host."""
    out, hosts = {}, {}
    for name in names:
        mt = re.fullmatch(r"envsrv-(?:(.+)-)?(\d+)", name)
        if mt is None:
            continue
        host, pid = mt.group(1), int(mt.group(2))
        h = None if host is None else hosts.setdefault(host, len(hosts))
        out[name] = (name if h is None else f"envsrv-h{h}-{pid}", h, pid)
    return out


class Model:
    """Everything the sandbox layer wrote, joined. `files`: [(name, records)], the first `local` the rollout child's own
    (its log, then its session worker processes'), then the ext ones."""

    def __init__(self, files, local=1):
        self.files, self.local = files, local
        self.boxes = {}  # global sb -> dict
        self.trials = {}  # trial hash -> trial record (+ "file")
        self.tevs = collections.defaultdict(list)  # trial hash -> [(t, ev)]
        self.exts, self.preqs, self.caps, self.status = [], [], {}, {}
        self.tkeys, self.tswarms, self.key_role = [], {}, {}
        self.stacks_every = None  # AGPROF_SANDBOX_STACKS: N samples one agent sandbox in N, 0 off; None in older captures
        self.tools = []  # (file index, record): every tool record of ext files, and sandbox ones of the rollout child
        self.limits = []
        self.names = server_names(name for name, _ in files[self.local:])
        # OpenEnv servers, in file order: (file name, {"lag": [...], "lcpu": [...], "srvstk": [...], "t": stamps on the host clock})
        self.servers = [(name, {**{k: [r for r in recs if r["k"] == k] for k in ("lag", "lcpu", "srvstk", "sbsrv", "stall")},
                                "t": [r[k] for r in recs if r["k"] not in INNER for k in ("t", "t0", "t1") if isinstance(r.get(k), (int, float))],
                                "n": collections.Counter(r["k"] for r in recs)})
                        for name, recs in files[self.local:] if name.startswith("envsrv-")]  # fmt: skip
        local, stops, kits, caps_of = {}, [], [], {}
        inner = collections.defaultdict(lambda: {k: [] for k in INNER})
        for fi, (name, recs) in enumerate(files):
            for r in recs:
                k = r["k"]
                if k == "sbx0":
                    local.setdefault((fi, r.get("sb")), dict(r, file=name, sbx=None))
                elif k == "sbkit":
                    kits.append((fi, r))
                elif k in INNER:
                    inner[(fi, r.get("sb"))][k].append(dict(r, _fi=fi) if k == "istk" else r)
                elif k == "sbx":
                    stops.append((fi, r))
                elif k == "trial" and r.get("trial"):
                    self.trials.setdefault(r["trial"], dict(r, file=name))
                elif k == "tev" and r.get("ro"):
                    self.tevs[r["ro"]].append((r["t"], r["ev"]))
                elif k == "ext":
                    self.exts.append(r)
                elif k == "preq":
                    self.preqs.append(r)
                elif k == "tkey" and r.get("trial") and r.get("cap"):
                    self.tkeys.append(r)
                elif k == "tswarm" and r.get("trial"):
                    self.tswarms[r["trial"]] = r
                elif k == "sbsrv":
                    caps_of[name] = r.get("caps") or {}
                    self.stacks_every = r.get("stacks_every", self.stacks_every)
                elif k == "auto" and r.get("sandbox"):
                    self.status[self.names.get(name, (name,))[0]] = r["sandbox"]
                elif k == "tool" and (fi >= self.local or (r.get("a") or {}).get("src") == "sandbox"):
                    self.tools.append((fi, r))
                elif k == "tool_limit" and fi >= self.local:
                    self.limits.append(r)
        # each server's caps, in file order; the run's cap is their sum (each server caps only its own sandboxes)
        self.caps_by = collections.defaultdict(list)
        for c in caps_of.values():
            for k, v in c.items():
                if isinstance(v, int):
                    self.caps_by[k].append(v)
        self.caps = {k: sum(v) for k, v in self.caps_by.items()}
        for fi, r in stops:
            b = local.get((fi, r.get("sb")))
            if b is not None:
                b["sbx"] = r
        for fi, r in kits:  # the install exec: what it found in the box, and its clock bracket
            b = local.get((fi, r.get("sb")))
            if b is not None:
                if r.get("in_pid1") is not None:
                    b["in_pid1"] = r["in_pid1"]
            if r.get("ok") and isinstance(r.get("in_clk"), (int, float)):
                inner[(fi, r.get("sb"))]["sbpull"].append({"t0": r.get("t0"), "t1": r.get("t1"), "in_clk": r["in_clk"], "in_res": r.get("in_res"),
                                                           "install": True})  # fmt: skip
        order = sorted(local, key=lambda key: (local[key].get("t") or 0, key[0], key[1] or 0))
        self.gid = {key: i for i, key in enumerate(order)}
        for key in order:
            self.boxes[self.gid[key]] = local[key]
        self.inner = {self.gid[key]: v for key, v in inner.items() if key in self.gid}  # global sb -> inside records
        self.by_trial = collections.defaultdict(list)
        for g, b in self.boxes.items():
            if b.get("trial"):
                self.by_trial[b["trial"]].append(g)
        self.rows = collections.defaultdict(list)  # global sb -> its call records
        self.trial_rows = collections.defaultdict(list)  # trial hash -> records of its task that name no sandbox
        for fi, r in self.tools:
            a = r.get("a") or {}
            g = self.gid.get((fi, a.get("sb"))) if "sb" in a else None
            if g is not None:
                self.rows[g].append(r)
            elif isinstance(r.get("ro"), str):
                self.trial_rows[r["ro"]].append(r)
        self.keys = {k: th for th, tr in self.trials.items() for k in tr.get("keys") or []}
        for tk in self.tkeys:
            self.keys[tk["cap"]] = tk["trial"]
            self.key_role[tk["cap"]] = tk.get("role") or "worker"
        self.calls = collections.defaultdict(list)  # trial hash -> its model calls
        self.orphan_calls = []
        for p in self.preqs:
            th = self.keys.get(p.get("cap"))
            (self.calls[th] if th else self.orphan_calls).append(p)
        # a direct trial with no model call of its own samples through TRL's rollout loop: its model calls are its
        # rollout's requests (already that rollout's, so they are not added to it again)
        reqs = {r["id"]: r for r in files[0][1] if r["k"] == "req"}
        ro_reqs = {r["id"]: [reqs[i] for i in r.get("reqs") or () if i in reqs] for r in files[0][1] if r["k"] == "rollout"}
        self.own_calls = {th: ro_reqs.get(tr.get("ro"), []) for th, tr in self.trials.items() if tr.get("agent") in DIRECT and not self.calls.get(th)}
        # a harness that drives HF Sandboxes itself (agent `hf-direct`, capture/sandbox.py): the calls that start
        # during its OpenEnv session's `verify` are the verifier's; with no verification event, the calls after the
        # trial's last model call are only known to come after it (`after`), not whose they are
        self.ev0 = {}  # trial hash -> {event: its first time}
        for th, evs in self.tevs.items():
            for t, ev in sorted(evs):
                self.ev0.setdefault(th, {}).setdefault(ev, t)
        for th, tr in self.trials.items():
            if tr.get("agent") not in DIRECT:
                continue
            ev = self.ev0.get(th, {})
            vs, ve = ev.get("verification-start"), ev.get("verification-end", float("inf"))
            if vs is None and not self.model_calls(th):
                continue
            last = max((p["t1"] for p in self.model_calls(th)), default=None)
            for g in self.by_trial.get(th, ()):
                for r in self.rows[g]:
                    a = r.get("a") or {}
                    if vs is not None and a.get("phase") in ("setup", "agent") and vs <= r["t0"] <= ve:
                        a["phase"] = "grade"
                    elif vs is None and a.get("phase") == "agent" and r["t0"] >= last:
                        a["phase"] = "after"

    def model_calls(self, th):
        return self.calls.get(th) or self.own_calls.get(th) or []

    def trial_span(self, th):
        ts = [t for t, _ in self.tevs.get(th, ())]
        tr = self.trials.get(th)
        if tr and tr.get("t"):
            ts.append(tr["t"])
        for g in self.by_trial.get(th, ()):
            b = self.boxes[g]
            ts += [b["t"]] + [x for x in ((b["sbx"] or {}).get("t_down1"),) if x]
            ts += [r["t1"] for r in self.rows[g]]
        ts += [p["t1"] for p in self.calls.get(th, ())]
        return (min(ts), max(ts)) if ts else (None, None)

    def level(self, g):
        """How far the inside view got for this sandbox, and why not further, in one phrase."""
        sbx = self.boxes[g]["sbx"]
        if sbx is None:
            return "open", "no stop recorded (still running when the capture ended, or the server died)"
        state = str(sbx.get("in_state") or "not-installed:no kit")
        kind, _, why = state.partition(":")
        if kind == "full":
            return "full", None
        if kind == "no-cgroup":
            return "no-cgroup", "the sandbox has no cgroup of its own"
        return ("host" if kind == "not-installed" else kind), LEVEL_WHY.get(why, why or kind)

    def phase_seconds(self, g):
        out = collections.Counter()
        for r in self.rows[g]:
            out[(r.get("a") or {}).get("phase") or "exec"] += r["t1"] - r["t0"]
        return out


# CPU of sampling on the OpenEnv server's node, measured on hopper-cpu (docs/SANDBOX.md, "Costs"; docs/SANDBOX_CASE_STUDY.md): py-spy per run
# (start, attach, symbol load, through nsenter) and per sample (--idle, 20 Hz or 10 Hz alike); and, in captures from
# before long-lived runs (no `runs` in `sbstk`), the OpenEnv server's own walks of /proc, 4 a second per sampled box
PYSPY_RUN_S = 0.014
PYSPY_SAMPLE_S = 0.00045
OLD_SCAN_CORES = 0.075  # per sampled box alive
STACKS_WARN_AT = 8  # sampled sandboxes alive at once from which the cost may be worth a warning
STACKS_WARN_CORES = 0.5  # ... when sampling took this many cores, or sampled agent phases ran 5 % slower than unsampled ones


def stacks_cost(cols, ins, every):
    """What sampling stacks cost this run, from the bundle's own data: sampled sandboxes alive at once (their
    up -> stop overlap), py-spy runs and samples, and py-spy's CPU from the measured per-run and per-sample costs; with
    1 sandbox in N > 1, the sampled sandboxes' agent phase p50 against the others'. CPU = runs, samples and (older captures)
    sampled box-seconds times the measured constants above. `warn` when the cost shows in
    rollout timings (STACKS_WARN_AT sampled at once, and STACKS_WARN_CORES or a 5 % slower agent phase), else None."""
    on = [i for i, x in enumerate(cols.get("stk") or ()) if x]
    if not on:
        return None
    ev = sorted(e for i in on if cols["t_up"][i] is not None
                for e in ((cols["t_up"][i], 1), (cols["t_down0"][i] if cols["t_down0"][i] is not None else cols["t_down1"][i], -1)) if e[0] is not None)  # fmt: skip
    peak = cur = 0
    for _, d in ev:
        cur += d
        peak = max(peak, cur)
    span = (ev[-1][0] - ev[0][0]) if ev else 0.0
    st = [ins[cols["sb"][i]].stk for i in on]
    runs = sum(s.get("runs", s.get("chunks")) or 0 for s in st)  # captures before long-lived runs: one py-spy per chunk
    samples = sum(cols["stk_n"][i] or 0 for i in on)
    old = [i for i, x in zip(on, st) if "runs" not in x and cols["t_up"][i] is not None]
    box_s = sum((cols["t_down0"][i] if cols["t_down0"][i] is not None else cols["t_down1"][i] or cols["t_up"][i]) - cols["t_up"][i] for i in old)
    cores = (runs * PYSPY_RUN_S + samples * PYSPY_SAMPLE_S + box_s * OLD_SCAN_CORES) / span if span > 0 else None
    rates = sorted({cols["stk_rate"][i] for i in on if cols["stk_rate"][i]})
    agent = lambda idx: [cols["phase_s"][i].get("agent") for i in idx if cols["phase_s"][i].get("agent")]  # noqa: E731
    off = [i for i, x in enumerate(cols["stk"]) if x is not None and not x and cols["role"][i] == "env"] + [
        i for i, x in enumerate(cols["stk"]) if x is None and cols["role"][i] == "env" and (every or 0) > 1]
    a_on, a_off = quantile(agent(on), 0.5), quantile(agent(off), 0.5)
    delta = round(a_on / a_off - 1, 3) if a_on and a_off and len(agent(on)) >= 5 and len(agent(off)) >= 5 else None
    warn = None
    if peak >= STACKS_WARN_AT and ((cores or 0) >= STACKS_WARN_CORES or (delta or 0) >= 0.05):
        which = "every sandbox" if every == 1 else f"1 sandbox in {every}" if every else f"{len(on)} sandboxes"
        hz = "/".join(f"{r:g}" for r in rates) + " Hz" if rates else "an unknown rate"
        warn = (f"stacks sampled in {which} at {hz} with up to {peak} sampled at once: sampling used about "
                f"{cores:.1f} cores of the OpenEnv server's node while they ran ({runs:,} py-spy runs, {samples:,} samples)" if cores is not None else
                f"stacks sampled in {which} at {hz} with up to {peak} sampled at once ({runs:,} py-spy runs, {samples:,} samples)")  # fmt: skip
        warn += (f"; the sampled sandboxes' agent phase p50 is {a_on:.2f} s against {a_off:.2f} s unsampled ({delta:+.0%})" if delta is not None
                 else "; rollout timings include that load")  # fmt: skip
    return {"peak": peak, "runs": runs, "samples": samples, "cores": None if cores is None else round(cores, 2),
            "agent_p50_on": a_on, "agent_p50_off": a_off, "agent_delta": delta, "warn": warn}  # fmt: skip


SLOW_PHASE_S = 3.0  # a median sandbox start or agent install above this gets a finding
FAST_DOC = "docs/SANDBOX.md, Making sandboxes start fast"
LAG_HIGH_SHARE = 0.02  # an OpenEnv server's loop blocked this share of its time or more: the slow findings name it
LAG_HIGH_MAX_S = 0.5  # ... or once for this long or more


def lag_line(servers):
    """The measured OpenEnv server loop lag the slow findings add, when it is high (LAG_HIGH_*), else None."""
    hi = [s for s in servers or () if s["lag_s"] >= LAG_HIGH_SHARE * max(1e-9, s["span_s"]) or (s["lag_max_s"] or 0) >= LAG_HIGH_MAX_S]
    if not hi:
        return None
    one = len(servers) == 1
    return "; ".join(f"the OpenEnv server{'' if one else ' ' + str(s['i'])} event loop was blocked {s['lag_s']:.1f} s in total over {s['lag_n']} stalls "
                     f"({s['lag_s'] / max(1e-9, s['span_s']):.0%} of its {s['span_s']:.0f} s), max {s['lag_max_s']:.2f} s" for s in hi) + " (OpenEnv server lane)"


def slow_phases(cols, servers=None):
    """Findings for a slow sandbox start or agent install: the median over the agent sandboxes (start without its wait
    for a start slot) when above SLOW_PHASE_S, from the sandboxes table; with the OpenEnv server's measured loop lag when it
    is high, since every start and install runs on that loop. Measured facts only."""
    env = [i for i, r in enumerate(cols["role"]) if r in (None, "env")]
    start = quantile([cols["phase_s"][i]["start"] - (cols["start_wait"][i] or 0) for i in env if cols["phase_s"][i].get("start")], 0.5)
    setup = quantile([cols["phase_s"][i]["setup"] for i in env if cols["phase_s"][i].get("setup")], 0.5)
    out = []
    if start is not None and start > SLOW_PHASE_S:
        out.append(f"Sandbox start takes {start:.2f} s (median)")
    if setup is not None and setup > SLOW_PHASE_S:
        out.append(f"Agent install takes {setup:.2f} s (median)")
    if not out:
        return None
    lag = lag_line(servers)
    return [f"{x}{'; ' + lag if lag else ''} ({FAST_DOC})" for x in out]


# py-spy frames where an event loop waits for I/O: the stdlib loop's selector called by the loop itself (a select under
# subprocess.run is a blocking call, not idle), or (uvloop, whose wait is native) a loop runner as the innermost frame:
# asyncio.run and its Runner, uvicorn's asyncio_run (the innermost one under uvloop on Python 3.10), the stdlib loop's own
_SELECT = re.compile(r"^(?:\w+\.)?select \((?:[^()]*/)?selectors\.py:\d+\)$")
_RUN_ONCE = re.compile(r"^(?:\w+\.)?_run_once \((?:[^()]*/)?asyncio/base_events\.py:\d+\)$")
_RUNNER = re.compile(r"^(?:(?:Runner\.)?run \((?:[^()]*/)?asyncio/runners\.py:\d+\)|asyncio_run \((?:[^()]*/)?uvicorn/_compat\.py:\d+\)"
                     r"|(?:\w+\.)?(?:run_until_complete|run_forever) \((?:[^()]*/)?asyncio/base_events\.py:\d+\))$")


def _idle(frames):
    return bool(_RUNNER.match(frames[-1]) or (len(frames) > 1 and _SELECT.match(frames[-1]) and _RUN_ONCE.match(frames[-2])))


def _on_loop(frames):
    return any(_RUN_ONCE.match(f) or _RUNNER.match(f) for f in frames)


_THREAD = re.compile(r"^thread \((?:0x)?[0-9A-Fa-f]{1,16}\)(?:: ?(.*))?$")
IDLE_FRAME = "event loop idle (waiting for I/O)"
NO_PY_FRAME = "(no Python frame)"  # a sample of the loop's thread outside Python code (py-spy saw no frame)


def loop_flame(path, thread=None):
    """({stack: samples}, idle samples) of the event loop's thread in one OpenEnv server's py-spy raw file (`--idle
    --threads`), with an idle sample's stack replaced by IDLE_FRAME. The loop's thread is `thread` (its name, from the
    `srvstk` record) when py-spy names it, else MainThread when it runs a loop, else the thread with the most samples
    under a loop runner or `_run_once` (a server can run several loops: its capture proxy's in a thread)."""
    by = collections.defaultdict(collections.Counter)
    try:
        with open(path, errors="replace") as f:
            for line in f:
                m = _STACK_LINE.fullmatch(line.rstrip("\n"))
                if not m or not m.group(1).isprintable():
                    continue
                frames = m.group(1).split(";")
                t = _THREAD.match(frames[0])
                name = (t.group(1) or frames[0]) if t else None
                by[name][";".join(clean_frame(x)[:MAX_FRAME] for x in (frames[1:] if t else frames)) or NO_PY_FRAME] += int(m.group(2))
    except OSError:
        return {}, 0
    loop = {name: sum(n for st, n in c.items() if _on_loop(st.split(";"))) for name, c in by.items()}
    if not any(loop.values()):
        return {}, 0
    main = by[thread if loop.get(thread) else "MainThread" if loop.get("MainThread") else max(loop, key=loop.get)]
    out, idle = collections.Counter(), 0
    for st, n in main.items():
        if _idle(st.split(";")):
            out[IDLE_FRAME] += n
            idle += n
        else:
            out[st] += n
    return dict(out), idle


def build_envsrv(m, T0, END):
    """The OpenEnv servers: ({"servers": [...]} for `extra/envsrv.json`, {flame key: flame}, {flame key: status}), or
    (None, {}, {}) when no OpenEnv server log is in the capture. Per server: its loop's stalls `lag` [[t, s]], the loop
    thread's CPU `cpu` [[t0, t1, share]], the trials (sessions), sandboxes and model calls (through its capture proxy) it
    recorded, its caps, its host as an index (None in older captures, whose log names have no host), and the numbers the
    viewer and the findings quote. A flame py-spy wrote after the server was killed (no end `srvstk`) is used too."""
    servers, flames, status = [], {}, {}
    for i, (name, R) in enumerate(m.servers):
        public, host, pid = m.names.get(name, (name, None, None))
        lag = sorted((r["t0"], r["t1"]) for r in R["lag"] if isinstance(r.get("t0"), (int, float)) and isinstance(r.get("t1"), (int, float))
                     and r["t1"] >= T0 and r["t0"] <= END)  # fmt: skip
        cpu = sorted((r["t0"], r["t1"], r["cpu"]) for r in R["lcpu"] if all(isinstance(r.get(k), (int, float)) for k in ("t0", "t1", "cpu"))
                     and r["t1"] > r["t0"] and r["t1"] >= T0 and r["t0"] <= END)  # fmt: skip
        ts = [t for t in R["t"] if T0 <= t <= END]
        span = (min(ts), max(ts)) if ts else None
        durs = [b - a for a, b in lag]
        key = f"envsrv_{i}"
        srv = {"i": i, "name": public, "pid": pid, "host": host, "key": key,
               "caps": next((r.get("caps") for r in reversed(R["sbsrv"]) if isinstance(r.get("caps"), dict)), None) or None, "lag": [[round(a - T0, 3), round(b - a, 4)] for a, b in lag],
               "cpu": [[round(a - T0, 3), round(b - T0, 3), round(min(1.0, c / (b - a)), 3)] for a, b, c in cpu],
               "span_s": round(span[1] - span[0], 3) if span else 0.0, "lag_n": len(lag), "lag_s": round(sum(durs), 3),
               "lag_max_s": round(max(durs), 3) if durs else None,
               "cpu_share": round(sum(c for _, _, c in cpu) / sum(b - a for a, b, _ in cpu), 3) if cpu else None,
               "trials": R["n"]["trial"], "sandboxes": R["n"]["sbx0"], "model_calls": R["n"]["preq"], "stacks": None,
               "stalls": build_stalls(R["stall"], T0, END, os.path.join(m.raw, "ext"))}  # fmt: skip
        done = next((r for r in reversed(R["srvstk"]) if "t1" in r or r.get("on") is False), None)
        began = next((r for r in R["srvstk"] if r.get("on") is True and isinstance(r.get("t"), (int, float))), None)
        flame = os.path.join(m.raw, "ext", f"flame_{name}.txt")
        if done is None and began is not None and os.path.isfile(flame):
            # the server was killed before its end record; py-spy, in a session of its own, still wrote its file
            done = {"how": began.get("how"), "t0": began["t"], "t1": os.path.getmtime(flame), "rate": began.get("rate"), "file": f"flame_{name}.txt",
                    "thread": began.get("thread")}  # fmt: skip
        if done is not None and done.get("file"):
            d = os.path.join(m.raw, "ext")
            path = os.path.normpath(os.path.join(d, str(done["file"])))
            stacks, idle = loop_flame(path, done.get("thread")) if path.startswith(os.path.normpath(d) + os.sep) else ({}, 0)
            total = sum(stacks.values())
            if total:
                # every stack: the loop runs many short ones, which the vLLM flames' 0.2 % cut would drop by a quarter
                flames[key] = {"window": [round(done["t0"] - T0, 3), round(done["t1"] - T0, 3)], "rate_hz": done.get("rate"),
                               "total_samples": total, "stacks": stacks, "thread": "event loop", "idle_samples": idle}  # fmt: skip
                status[key] = {"ok": True, "samples": total}
                srv["stacks"] = {"how": done.get("how"), "window": flames[key]["window"], "samples": total, "busy": round(1 - idle / total, 3)}
            else:
                status[key] = {"ok": False, "log": "py-spy wrote no stack of the event loop's thread"}
                srv["stacks"] = {"how": done.get("how"), "why": status[key]["log"]}
        elif done is not None:
            status[key] = {"ok": False, "log": str(done.get("why") or "py-spy did not run")}
            srv["stacks"] = {"how": done.get("how"), "why": status[key]["log"]}
        servers.append(srv)
    return ({"servers": servers} if servers else None), flames, status


def read_chunk(path):
    """{stack: samples} of one py-spy raw file; a line that is not `frames count` is skipped."""
    out = collections.Counter()
    try:
        with open(path, errors="replace") as f:
            for line in f:
                m = _STACK_LINE.fullmatch(line.rstrip("\n"))
                if m and m.group(1).isprintable():
                    out[";".join(clean_frame(x)[:MAX_FRAME] for x in m.group(1).split(";"))] += int(m.group(2))
    except OSError:
        pass
    return out


def load(raw, rollout=None):
    rollout = rollout if rollout is not None else jl(os.path.join(raw, "rollout.jsonl"))
    # the rollout child's session worker processes (capture/workers.py), in k order
    workers = sorted((f[:-6] for f in os.listdir(raw) if re.fullmatch(r"rollout_w\d+\.jsonl", f)), key=lambda n: (len(n), n))
    files = [("rollout", rollout), *((w, jl(os.path.join(raw, w + ".jsonl"))) for w in workers), *ext_files(raw)]
    # `ep:<episode id>`, a session's rollout where no TRL rollout context reached it: the rollout with that `rid`, if any
    by_rid = {f"ep:{r['rid']}": r["id"] for r in rollout if r["k"] == "rollout" and r.get("rid")}
    for _, recs in files:
        for r in recs:
            if str(r.get("ro")).startswith("ep:"):
                r["ro"] = by_rid.get(r["ro"])
    m = Model(files, 1 + len(workers))
    m.raw = raw
    return m


# ------------------------------------------------------------------------------------------------- inside
def _num(*vs):
    vs = [v for v in vs if isinstance(v, (int, float))]
    return round(sum(vs), 4) if vs else None


def _dedup(cmds):
    """A Python agent's `bash -c` is in both hooks' logs: the agent's row (`py`) and the bash's own (`sh`), same pid,
    the bash's start inside the agent's window. Keep the agent's row (start, end, the exit code it got); its CPU from
    the bash's row (the poller's, own only: `own`, so the builder adds what it ran) when the agent's hook left it
    out. (A shell string the agent ran through
    `sh -c` forks its bash: two processes, two rows, nested.) `cmds` sorted by start."""
    py = collections.defaultdict(list)
    for c in cmds:
        if c.get("src") == "py":
            py[c.get("pid")].append(c)
    out = []
    for c in cmds:
        if c.get("src") == "sh":
            hit = next((p for p in py.get(c.get("pid"), ()) if p["t0"] <= c["t0"] and (p.get("t1") is None or c["t0"] <= p["t1"])), None)
            if hit is not None:
                if hit.get("u") is None:
                    hit.update(u=_num(c.get("u"), c.get("cu")), s=_num(c.get("s"), c.get("cs")), own=True)
                continue
        out.append(c)
    return out


class Inside:
    """One sandbox's inside records on the host clock: its clock, commands (nested by parent pid) and processes."""

    def __init__(self, m, g):
        b, I = m.boxes[g], m.inner.get(g) or {k: [] for k in INNER}
        self.rows = sorted(m.rows[g], key=lambda r: r["t0"])  # host calls; a call's place here is its `x`
        brackets = [(p.get("t0"), p.get("t1"), p.get("in_clk"), p.get("in_res") or 0.0) for p in I["sbpull"]]
        self.n_pulls = sum(1 for p in I["sbpull"] if not p.get("install"))
        self.last_pull = max((p["t1"] for p in I["sbpull"] if isinstance(p.get("t1"), (int, float))), default=None)
        cmds = _dedup(sorted((dict(c) for c in I["icmd"] if isinstance(c.get("t0"), (int, float))), key=lambda c: c["t0"]))
        procs = [p for p in I["iproc"] if isinstance(p.get("t0"), (int, float)) or isinstance(p.get("t1"), (int, float))]
        self.clk, off, self.unc, self.lo, self.hi, self.n = clock_of(b.get("backend"), brackets, bool(cmds or procs))
        if self.clk == "dur":
            # no bound on the offset: lengths are true, positions are a guess (the first inside stamp is put where
            # the sandbox came up, right before the install exec that starts the kit)
            first = min([c["t0"] for c in cmds] + [p["t0"] for p in procs if p.get("t0") is not None], default=None)
            start = next((r for r in self.rows if (r.get("a") or {}).get("phase") == "start"), None)
            up = (b["sbx"] or {}).get("t_up") or (start or (self.rows[0] if self.rows else {})).get("t1")
            off = first - up if first is not None and up is not None else None
        self.off = off
        H = self.host
        execs = [i for i, r in enumerate(self.rows) if r["name"].startswith("exec") and (r.get("a") or {}).get("phase") not in ("start", "teardown")]
        agent_ex = max((i for i in execs if (self.rows[i].get("a") or {}).get("phase") == "agent"),
                       key=lambda i: self.rows[i]["t1"] - self.rows[i]["t0"], default=None)  # fmt: skip
        if agent_ex is None:
            agent_ex = max(execs, key=lambda i: self.rows[i]["t1"] - self.rows[i]["t0"], default=None)
        self.agent_ex = agent_ex
        u = max(self.unc, 0) + 0.001

        def exec_of(t):
            if t is None:
                return None
            if self.clk == "dur":
                return agent_ex
            hit = [i for i in execs if self.rows[i]["t0"] - u <= t <= self.rows[i]["t1"] + u]
            return min(hit, key=lambda i: self.rows[i]["t1"] - self.rows[i]["t0"]) if hit else None

        # processes by pid, for ancestry (a pid can be reused: pick the record alive at the time)
        by_pid = collections.defaultdict(list)
        for p in procs:
            by_pid[p.get("pid")].append(p)

        def proc_at(pid, t):
            best = None
            for p in by_pid.get(pid, ()):
                a, z = p.get("t0"), None if p.get("open") else p.get("t1_hi") or p.get("t1")  # open: end not seen
                if (a is None or a <= t + POLL_S) and (z is None or z >= t - POLL_S):
                    best = p
            return best

        cmd_by_pid = collections.defaultdict(list)
        for i, c in enumerate(cmds):
            cmd_by_pid[c.get("pid")].append(i)

        def cmd_at(pid, t, slack):
            for i in cmd_by_pid.get(pid, ()):
                c = cmds[i]
                end = c.get("t1_hi") or c.get("t1")  # a bash command's end is known to within one poller tick
                if c["t0"] - slack <= t and (end is None or t <= end + slack):
                    return i
            return None

        def owner(pid, t, skip=None, slack=0.001):
            """The command that pid belongs to at time t: itself, else its nearest ancestor that is a command."""
            for _ in range(32):
                i = cmd_at(pid, t, slack)
                if i is not None and i != skip:
                    return i
                p = proc_at(pid, t)
                if p is None or p.get("ppid") in (None, pid):
                    return None
                pid = p["ppid"]
            return None

        def cmd_of(pid, anc, t):
            """The command a process (box pid, its ancestors' box pids nearest first) ran under at sandbox time t."""
            for p in (pid, *anc):
                i = cmd_at(p, t, POLL_S)
                if i is not None:
                    return i
            return owner(pid, t, slack=POLL_S)

        self.cmd_of = cmd_of
        self.chunks = I["istk"]
        self.stk = {}  # the sandbox's stacks status: the first `sbstk` record, with the last one's counts and reason
        for r in I["sbstk"]:
            why = self.stk.get("why")
            self.stk.update({k: v for k, v in r.items() if v is not None and k not in ("k", "t")})
            if why:  # the first reason stacks went off is the one that counts
                self.stk["why"] = why
        spid = self.stk.get("pid") if self.stk.get("how") == "inside" else None
        if spid is not None:  # the inside stacks sampler's processes (its sleeps, subshells, py-spy) go into its own row, as the poller's do

            me0 = next((p for p in procs if p.get("pid") == spid), None)

            def sampler(p):  # the sampler's pid at the time, not a later process that got the same pid
                pid, t = p.get("pid"), p["t0"] if p.get("t0") is not None else p["t1"]
                for _ in range(32):
                    if pid == spid:
                        return proc_at(pid, t) is me0
                    q = proc_at(pid, t)
                    if q is None or q.get("ppid") in (None, pid):
                        return False
                    pid = q["ppid"]
                return False

            own = [p for p in procs if p is not me0 and sampler(p)]
            me = None
            if me0 is not None:
                me = dict(me0, u=_num(me0.get("u"), *(p.get("u") for p in own)), s=_num(me0.get("s"), *(p.get("s") for p in own)))
            drop = {id(p) for p in own}
            procs = [me if p is me0 else p for p in procs if id(p) not in drop]
        parent = [owner(c.get("ppid"), c["t0"], skip=i) for i, c in enumerate(cmds)]
        depth = [0] * len(cmds)
        for i in range(len(cmds)):
            d, j = 0, parent[i]
            while j is not None and d < 64:
                d, j = d + 1, parent[j]
            depth[i] = d
        procs.sort(key=lambda p: (p.get("t0") if p.get("t0") is not None else p["t1"]))
        p_cmd = [owner(p.get("pid"), p["t0"] if p.get("t0") is not None else p["t1"], slack=POLL_S) for p in procs]
        kids = collections.defaultdict(list)  # command -> its processes other than its own
        for p, i in zip(procs, p_cmd):
            if i is not None and p.get("pid") != cmds[i].get("pid"):
                kids[i].append(p)

        def wall(r):
            return (r.get("t1_hi") or r.get("t1") or 0) - (r.get("t0") or r.get("t1") or 0)

        subs, subs_i = collections.defaultdict(list), collections.defaultdict(list)  # command -> the commands it started
        for j, i in enumerate(parent):
            if i is not None:
                subs[i].append(cmds[j])
                subs_i[i].append(j)
        names = []
        for i, c in enumerate(cmds):
            name = c.get("name")
            if name in WRAPPERS or name is None:
                ks = [p for p in kids[i] if p.get("comm")]
                sub = [s for s in subs[i] if s.get("name") not in WRAPPERS + (None,)]
                if ks:
                    name = max(ks, key=wall)["comm"]
                elif sub:
                    name = max(sub, key=lambda s: (s.get("t1") or s["t0"]) - s["t0"])["name"]
            names.append(name or "?")
        # the agent: the process that started the most commands (its tool calls). The agent-run exec's own bash also
        # sources the hook, so the whole agent run is usually one command too, one level above the tool calls. Only
        # commands under another command count, or the Python hook's (it runs in the agent only): a command at the top
        # from the bash hook is a host exec's own bash, started by the box's exec server, which is never the agent.
        tops = collections.Counter(c.get("ppid") for c, p in zip(cmds, parent) if p is not None or c.get("src") == "py")
        self.agent_pid = tops.most_common(1)[0][0] if tops else None
        ap = [p for p in by_pid.get(self.agent_pid, ())] if self.agent_pid is not None else []
        self.agent_cpu = _num(*(v for p in ap for v in (p.get("u"), p.get("s")))) if ap else None
        self.cmds = [
            {"pid": c.get("pid"), "ppid": c.get("ppid"), "parent": parent[i], "depth": depth[i], "t0": H(c["t0"]),
             "t1": H(c.get("t1")), "t1_hi": H(c.get("t1_hi")), "rc": c.get("rc"), "u": _num(c.get("u"), c.get("cu")), "s": _num(c.get("s"), c.get("cs")),
             "name": names[i], "src": c.get("src"), "x": exec_of(H(c["t0"])), "open": bool(c.get("noend") or c.get("t1") is None),
             "run": False}
            for i, c in enumerate(cmds)
        ]  # fmt: skip
        # a bash command's own pid has only its own CPU: add the processes it ran and the commands under it, deepest
        # first, as RUSAGE_CHILDREN gives an agent's subprocess row (which already holds everything under it)
        for i in sorted(range(len(cmds)), key=lambda i: -depth[i]):
            c = self.cmds[i]
            if c["src"] == "sh" or cmds[i].get("own"):
                c["u"] = _num(c["u"], *(p.get("u") for p in kids[i]), *(self.cmds[j]["u"] for j in subs_i[i]))
                c["s"] = _num(c["s"], *(p.get("s") for p in kids[i]), *(self.cmds[j]["s"] for j in subs_i[i]))
        self.procs = [
            {"pid": p.get("pid"), "ppid": p.get("ppid"), "comm": p.get("comm"), "t0": H(p.get("t0")), "t1": H(p.get("t1")),
             "t1_hi": H(p.get("t1_hi")), "u": p.get("u"), "s": p.get("s"), "rss": p.get("rss"), "cmd": p_cmd[k],
             "open": bool(p.get("open")), "agent": p.get("pid") == self.agent_pid and self.agent_pid is not None,
             "wall": wall(p)}
            for k, p in enumerate(procs)
        ]  # fmt: skip
        for c in self.cmds:  # a host exec's own bash (`set -o pipefail; mkdir ...`) with nothing seen under it: the exec's program
            if c["depth"] == 0 and c["name"] in WRAPPERS and c["x"] is not None:
                prog = self.rows[c["x"]]["name"].partition(" ")[2]
                if prog and prog != "?" and prog not in WRAPPERS:
                    c["name"] = prog
        for p in self.procs:  # the command that holds the agent process is the agent run, not a tool call
            if p["agent"] and p["cmd"] is not None:
                self.cmds[p["cmd"]]["run"] = True
        # stacks on, the agent lived past py-spy's 1 s, and no chunk of it: not a Python process (pi is Node), or a
        # Python agent py-spy did not sample
        ag = [p for p in self.procs if p["agent"] and p["wall"] >= 1]
        sampled = {c.get("pid") for c in self.chunks}
        miss = bool(self.stk.get("on") and ag and self.agent_pid not in sampled)
        self.stk_skip = ag[0]["comm"] or "?" if miss and not _PY.fullmatch(ag[0]["comm"] or "") else None
        self.stk_miss = miss and self.stk_skip is None
        self.in_pid1 = H(b.get("in_pid1")) if self.clk != "dur" else None

    def host(self, t):
        if not isinstance(t, (int, float)) or self.off is None:
            return None
        return t - self.off

    def tool_calls(self):
        """The agent's tool calls: the commands the agent process started."""
        return [c for c in self.cmds if c["ppid"] == self.agent_pid and c["t0"] is not None and c["t1"] is not None]


# ------------------------------------------------------------------------------------------------------ build
def build_sandbox(raw, rollout, req_done, T0, END, ts):
    """
    Returns None when nothing was recorded, else a dict:
    - `rollout`: the rollout records to give `build_tools` (joined rollouts with their model calls as requests,
      one rollout per unclaimed trial, the OpenEnv server's tool rows with their rollout and run-wide sandbox numbers)
    - `req_done`: request records, the model calls included
    - `sandboxes`, `series`, `summary`, and `annotate(rollouts)` to add the per-rollout columns
    """
    m = load(raw, rollout)
    if not m.boxes and not m.trials and not m.exts and not m.preqs:
        return None
    rel = lambda t: None if t is None else round(t - T0, 4)  # noqa: E731
    known = {r["id"]: r for r in rollout if r["k"] == "rollout"}

    trial_ro, join = {}, {}
    for e in sorted(m.exts, key=lambda e: e.get("t0") or 0):
        th = e.get("trial")
        if th and e.get("ro") in known:
            trial_ro[th] = e["ro"]
            tr = m.trials.get(th)
            join[th] = "trial" if tr is None or e.get("cap") in (tr.get("keys") or []) else "trial, session key differs"
    for th, tr in m.trials.items():
        if th not in trial_ro and tr.get("ro") in known:
            trial_ro[th], join[th] = tr["ro"], "same process"
    # a TRL rollout whose result was lost: the one unclaimed trial that overlaps it, when that pairing is unique
    claimed = set(trial_ro.values())
    lost = [(e["ro"], e.get("t0") or 0, e.get("t1") or 0) for e in m.exts if e.get("trial") is None and e.get("ro") in known and e["ro"] not in claimed]
    free = [(th, *m.trial_span(th)) for th in set(m.trials) | set(m.by_trial) if th not in trial_ro and m.trial_span(th)[0] is not None]
    for th, ro in pair_by_time(lost, free).items():
        trial_ro[th], join[th] = ro, "time"
    next_id = max([i for i in known if isinstance(i, int)], default=-1) + 1
    synth = []
    for th in sorted(set(m.trials) | set(m.by_trial), key=lambda th: m.trial_span(th)[0] or 0):
        if th in trial_ro:
            continue
        t0, t1 = m.trial_span(th)
        if t0 is None or t1 < T0 or t0 > END:
            continue
        trial_ro[th], join[th] = next_id, None
        synth.append({"k": "rollout", "id": next_id, "g": -1, "t0": t0, "t1": t1, "reqs": [], "ok": True})
        next_id += 1

    # model calls become requests of their rollout (shape B has no other generation lane)
    req_done = dict(req_done)
    extra_reqs = collections.defaultdict(list)
    for th, calls in m.calls.items():
        ro = trial_ro.get(th)
        if ro is None:
            continue
        for p in sorted(calls, key=lambda p: p["t0"]):
            rid = f"sbx{len(req_done)}"
            req_done[rid] = {"k": "req", "id": rid, "t0": p["t0"], "t1": p["t1"], "p": p.get("p"), "c": p.get("c"), "st": p.get("st"), "sub": p.get("sub") or 0}
            extra_reqs[ro].append(rid)
    out_rollout = []
    for r in rollout:
        if r["k"] == "rollout" and r["id"] in extra_reqs:
            r = dict(r, reqs=[*(r.get("reqs") or []), *extra_reqs[r["id"]]])
        out_rollout.append(r)
    for r in synth:
        r["reqs"] = extra_reqs.get(r["id"], [])
        out_rollout.append(r)

    # tool rows: run-wide sandbox numbers; server rows get the rollout of their trial. A row in a TRL rollout is a
    # detail of that rollout's session call, which already counts its time.
    ins = {g: Inside(m, g) for g in m.boxes}
    gid = {id(r): g for g, rows in m.rows.items() for r in rows}
    xof = {id(r): x for g in ins for x, r in enumerate(ins[g].rows)}
    for fi, r in m.tools:
        a = dict(r.get("a") or {})
        g = gid.get(id(r))
        th = m.boxes[g].get("trial") if g is not None else r.get("ro") if isinstance(r.get("ro"), str) else None
        if g is not None:
            a["sb"], a["x"] = g, xof.get(id(r))
        if fi == 0:  # the rollout child's own record, already in `rollout`: only its sandbox number changes
            r["a"] = a
            continue
        if fi < m.local:  # a session worker's: as if the rollout child had written it
            out_rollout.append(dict(r, a=a))
            continue
        ro = trial_ro.get(th) if th else r.get("ro") if isinstance(r.get("ro"), int) else None
        if ro in known:
            a["nested"] = 1
        out_rollout.append(dict(r, ro=ro, a=a))
    out_rollout += m.limits

    # sandboxes table
    cols = {k: [] for k in ("sb", "ro", "sub", "trial", "role", "backend", "image", "t_ask", "t_up", "t_ready", "t_down0", "t_down1",
                            "ok", "err", "n_exec", "start_wait", "ask_up", "ask_box", "box_healthy", "up_setup", "setup_agent",
                            "ready_s", "ready_at", "cold", "phase_s", "clk", "clk_lo", "clk_hi", "clk_n", "level", "why",
                            "alive_at_end", "n_cmd", "n_cmd_failed", "n_proc", "n_pull", "t_last_pull")}  # fmt: skip
    ready, phase_tot, seen_image = [], collections.Counter(), set()
    for g, b in sorted(m.boxes.items(), key=lambda kv: kv[1].get("t") or 0):
        sbx, I = b["sbx"] or {}, ins[g]
        rows = I.rows
        start = next((r for r in rows if (r.get("a") or {}).get("phase") == "start"), None)
        t_ask = sbx.get("t_ask") or (start["tq"] if start else None)
        t_up = sbx.get("t_up") or (start["t1"] if start else None)
        setup_end = max((r["t1"] for r in rows if (r.get("a") or {}).get("phase") == "setup"), default=None)
        agent0 = next((t for t, ev in sorted(m.tevs.get(b.get("trial"), ())) if ev == "agent-start"), None)
        if b.get("role") != "env":
            agent0 = None
        level, why = m.level(g)
        if level in ("full", "no-cgroup") and I.clk == "dur":
            level = "durations"
            why = "no clock bracket from the sandbox" if not I.n else f"the sandbox clock jumped: its {I.n} pull brackets do not meet"
        elif level == "open" and I.last_pull is not None:
            why += f"; inside records up to the last pull, {I.last_pull - T0:.1f} s into the run"
        ps = m.phase_seconds(g)
        phase_tot.update(ps)
        # asked -> ready for the agent (the AGENT_START event), else -> the first call answered, else -> up
        ready_t, ready_at = next(((t, k) for t, k in ((agent0, "agent"), (sbx.get("t_ready"), "first call"), (t_up, "up")) if t is not None), (None, None))
        ready_s = round(ready_t - t_ask, 4) if ready_t is not None and t_ask is not None and ready_t >= t_ask else None
        if ready_s is not None:
            ready.append(ready_s)
        # the box's PID 1 start splits `start` into "box process started" and "bootstrap until it answered", when it
        # falls inside the start (a pooled or snapshot-restored box has an older PID 1)
        pid1 = I.in_pid1 if I.in_pid1 is not None and t_ask is not None and t_up is not None and t_ask <= I.in_pid1 <= t_up else None
        img = b.get("image")
        cols["sb"].append(g)
        cols["ro"].append(trial_ro.get(b.get("trial"), -1))
        cols["sub"].append(b.get("sub"))  # its agent's index in the rollout (rollouts.json `names`), null when none
        cols["trial"].append(b.get("trial"))
        cols["role"].append(b.get("role"))
        cols["backend"].append(b.get("backend"))
        cols["image"].append(img)
        for k, v in (("t_ask", t_ask), ("t_up", t_up), ("t_ready", sbx.get("t_ready")), ("t_down0", sbx.get("t_down0")),
                     ("t_down1", sbx.get("t_down1"))):  # fmt: skip
            cols[k].append(rel(v))
        cols["ok"].append(sbx.get("ok"))
        cols["err"].append(sbx.get("err"))
        cols["n_exec"].append(sbx.get("n_exec"))
        cols["start_wait"].append(round(start["t0"] - start["tq"], 4) if start else None)
        cols["ask_up"].append(round(t_up - t_ask, 4) if t_ask is not None and t_up is not None else None)
        cols["ask_box"].append(round(pid1 - t_ask, 4) if pid1 is not None else None)
        cols["box_healthy"].append(round(t_up - pid1, 4) if pid1 is not None else None)
        cols["up_setup"].append(round(setup_end - t_up, 4) if setup_end is not None and t_up is not None else None)
        cols["setup_agent"].append(round(agent0 - (setup_end or t_up), 4) if agent0 is not None and (setup_end or t_up) else None)
        cols["ready_s"].append(ready_s)
        cols["ready_at"].append(ready_at)
        cols["cold"].append(None if img is None else img not in seen_image)  # the first start of an image in this run
        seen_image.add(img)
        cols["phase_s"].append({k: round(v, 3) for k, v in ps.items()})
        cols["clk"].append(I.clk)
        cols["clk_lo"].append(None if I.lo is None else round(I.lo, 6))
        cols["clk_hi"].append(None if I.hi is None else round(I.hi, 6))
        cols["clk_n"].append(I.n)
        cols["level"].append(level)
        cols["why"].append(why)
        cols["alive_at_end"].append(not b["sbx"])
        cols["n_cmd"].append(len(I.cmds) if I.cmds or I.procs else None)
        cols["n_cmd_failed"].append(sum(1 for c in I.cmds if c["rc"] not in (0, None)) if I.cmds or I.procs else None)
        cols["n_proc"].append(len(I.procs) if I.cmds or I.procs else None)
        cols["n_pull"].append(I.n_pulls)
        cols["t_last_pull"].append(rel(I.last_pull))
    sandboxes = cols if m.boxes else None

    # commands and processes inside, on the host clock (`unc`: half-width of the clock bound; -1 = durations only)
    cmd_cols = ("sb", "ro", "x", "pid", "ppid", "parent", "depth", "t0", "t1", "t1_hi", "unc", "rc", "u", "s", "name", "src", "open", "run")
    proc_cols = ("sb", "ro", "cmd", "pid", "ppid", "comm", "t0", "t1", "t1_hi", "unc", "u", "s", "rss", "open", "agent")
    sbcmds = {k: [] for k in cmd_cols}
    sbprocs = {k: [] for k in proc_cols}
    sbprocs["folded"] = {k: [] for k in ("sb", "ro", "comm", "count", "wall", "cpu")}
    for g in cols["sb"]:
        I, ro = ins[g], trial_ro.get(m.boxes[g].get("trial"), -1)
        base = len(sbcmds["sb"])
        for c in I.cmds:
            row = dict(c, sb=g, ro=ro, unc=I.unc, parent=None if c["parent"] is None else base + c["parent"],
                       t0=rel(c["t0"]), t1=rel(c["t1"]), t1_hi=rel(c["t1_hi"]))  # fmt: skip
            for k in cmd_cols:
                sbcmds[k].append(row[k])
        keep = sorted(range(len(I.procs)), key=lambda k: -I.procs[k]["wall"])
        folded = collections.defaultdict(lambda: [0, 0.0, 0.0])
        for k in keep[PROCS_KEPT:]:
            p = I.procs[k]
            f = folded[p["comm"] or "?"]
            f[0] += 1
            f[1] += max(0.0, p["wall"])
            f[2] += (p["u"] or 0) + (p["s"] or 0)
        for k in sorted(keep[:PROCS_KEPT]):
            p = I.procs[k]
            row = dict(p, sb=g, ro=ro, unc=I.unc, cmd=None if p["cmd"] is None else base + p["cmd"], t0=rel(p["t0"]),
                       t1=rel(p["t1"]), t1_hi=rel(p["t1_hi"]))  # fmt: skip
            for kk in proc_cols:
                sbprocs[kk].append(row[kk])
        for comm, (n, w, cpu) in sorted(folded.items(), key=lambda kv: -kv[1][1]):
            for k, v in (("sb", g), ("ro", ro), ("comm", comm), ("count", n), ("wall", round(w, 3)), ("cpu", round(cpu, 3))):
                sbprocs["folded"][k].append(v)
    # stacks: frames interned run-wide, one row per (chunk, stack); `cmd` is the row in sbcmds the chunk ran under
    frames, fid, stacks, sid = [], {}, [], {}
    stk_cols = ("sb", "ro", "pid", "t0", "t1", "cmd", "stack", "n")
    sbstacks = {k: [] for k in stk_cols}
    stk_info = {k: [] for k in ("stk", "stk_how", "stk_why", "stk_n", "stk_rate", "stk_skip", "stk_miss")}
    base = 0
    for g in cols["sb"]:
        I, ro = ins[g], trial_ro.get(m.boxes[g].get("trial"), -1)
        n_s = 0
        for c in sorted(I.chunks, key=lambda c: c.get("t0") or 0):
            if not all(isinstance(c.get(k), (int, float)) for k in ("t0", "t1", "pid")) or not isinstance(c.get("file"), str):
                continue
            d = m.raw if c["_fi"] < m.local else os.path.join(m.raw, "ext")
            path = os.path.normpath(os.path.join(d, c["file"]))
            if not path.startswith(os.path.normpath(d) + os.sep):
                continue
            got = read_chunk(path)
            if not got:
                continue
            host = c.get("clk") != "sb"
            t0, t1 = (c["t0"], c["t1"]) if host else (I.host(c["t0"]), I.host(c["t1"]))
            if t0 is None:
                continue
            # the command it ran under, on the sandbox's clock, at the chunk's middle
            mid = (c["t0"] + c["t1"]) / 2 + ((I.off or 0.0) if host else 0.0)
            ci = I.cmd_of(c["pid"], [a for a in c.get("anc") or [] if isinstance(a, int)], mid)
            for st, n in got.items():
                if st not in sid:
                    ids = []
                    for f in st.split(";"):
                        if f not in fid:
                            fid[f] = len(frames)
                            frames.append(f)
                        ids.append(fid[f])
                    sid[st] = len(stacks)
                    stacks.append(ids)
                for k, v in (("sb", g), ("ro", ro), ("pid", c["pid"]), ("t0", rel(t0)), ("t1", rel(t1)),
                             ("cmd", None if ci is None else base + ci), ("stack", sid[st]), ("n", n)):  # fmt: skip
                    sbstacks[k].append(v)
                n_s += n
        base += len(I.cmds)
        st = I.stk
        stk_info["stk"].append(bool(st.get("on")) if st else None)
        stk_info["stk_how"].append(st.get("how"))
        stk_info["stk_why"].append(st.get("why"))
        stk_info["stk_n"].append(n_s if st else None)
        stk_info["stk_rate"].append(st.get("rate"))
        stk_info["stk_skip"].append(I.stk_skip)
        stk_info["stk_miss"].append(I.stk_miss)
    if cols["sb"]:
        cols.update(stk_info)
    sbstacks = dict(sbstacks, frames=frames, stacks=stacks) if sbstacks["sb"] else None
    if not sbcmds["sb"]:
        sbcmds = None
    if not sbprocs["sb"] and not sbprocs["folded"]["sb"]:
        sbprocs = None

    # Between model calls, per trial: inside the agent-run exec, the time with no model call in flight, split into
    # the agent's tool calls, the agent process on CPU with no tool running (its CPU total, capped by what is left),
    # and the rest. Without inside records only the total is known.
    split = {}
    for th, gs in m.by_trial.items():
        boxes = [ins[g] for g in gs]
        if (m.trials.get(th) or {}).get("agent") in DIRECT:
            # the agent runs on the host: its run is its first model call to its end (OpenEnv's `wait_for_completion`
            # returning, else verification starting, else its last model call), and its tool calls are the
            # agent-phase host calls that start in it
            calls, ev = m.model_calls(th), m.ev0.get(th, {})
            if not calls:
                continue
            w0 = min(p["t0"] for p in calls)
            w1 = ev.get("agent-end") or ev.get("verification-start") or max(p["t1"] for p in calls)
            tc = [(max(w0, r["t0"]), min(w1, r["t1"])) for I in boxes for r in I.rows
                  if (r.get("a") or {}).get("phase") == "agent" and r["t1"] > w0 and r["t0"] < w1]  # fmt: skip
            gaps = subtract([[w0, w1]], merge([p["t0"], p["t1"]] for p in calls))
            between = sum(b - a for a, b in gaps)
            tools_s = between - sum(b - a for a, b in subtract(gaps, merge([a, b] for a, b in tc)))
            split[th] = {"window": round(w1 - w0, 4), "between": round(between, 4), "calls": len(calls), "tools": round(tools_s, 4),
                         "agent_cpu": None, "other": round(max(0.0, between - tools_s), 4), "n_tools": len(tc)}  # fmt: skip
            continue
        ex = max(((I, I.rows[I.agent_ex]) for I in boxes if I.agent_ex is not None), key=lambda e: e[1]["t1"] - e[1]["t0"], default=None)
        if ex is None or (ex[1].get("a") or {}).get("phase") != "agent":
            continue
        I, row = ex
        w0, w1 = row["t0"], row["t1"]
        calls = merge([max(w0, p["t0"]), min(w1, p["t1"])] for p in m.calls.get(th, ()) if p["t1"] > w0 and p["t0"] < w1)
        gaps = subtract([[w0, w1]], calls)
        between = sum(b - a for a, b in gaps)
        out = {"window": round(w1 - w0, 4), "between": round(between, 4), "calls": len(m.calls.get(th, ()))}
        tc = I.tool_calls()
        if tc:
            # a bash command's end is known to one poller tick, [t1, t1_hi]: the middle of it, as the viewer counts it
            end = {id(c): (c["t1"] + c["t1_hi"]) / 2 if (c.get("t1_hi") or 0) > c["t1"] else c["t1"] for c in tc}
            if I.clk == "dur":  # positions unknown: count lengths, at most the time between calls
                tools_s, out["approx"] = min(between, union_len((c["t0"], end[id(c)]) for c in tc)), True
            else:
                tools_s = between - sum(b - a for a, b in subtract(gaps, merge([c["t0"], end[id(c)]] for c in tc)))
            cpu = None if I.agent_cpu is None else min(I.agent_cpu, max(0.0, between - tools_s))
            out.update(tools=round(tools_s, 4), agent_cpu=None if cpu is None else round(cpu, 4),
                       other=round(max(0.0, between - tools_s - (cpu or 0)), 4), n_tools=len(tc))  # fmt: skip
        split[th] = out

    # series: sandboxes starting, idle (up, no call running), busy, stopping; waiting = asked, start not begun
    series = None
    if ts and m.boxes:
        series = {k: [0] * len(ts) for k in ("starting", "idle", "busy", "stopping", "waiting")}
        xs = [t - T0 for t in ts]
        ordered = all(x <= y for x, y in zip(xs, xs[1:]))
        row = {}
        for i, g in enumerate(cols["sb"]):
            row.setdefault(g, i)
        for g, b in m.boxes.items():
            i = row[g]
            a, up = cols["t_ask"][i], cols["t_up"][i]
            d0, d1 = cols["t_down0"][i], cols["t_down1"][i]
            sw = cols["start_wait"][i] or 0
            # its calls merged, to find the one running at a tick by bisection
            busy = merge((r["t0"] - T0, r["t1"] - T0) for r in m.rows[g] if (r.get("a") or {}).get("phase") not in ("start", "teardown") and r["t1"] > r["t0"])
            starts = [p for p, _ in busy]
            # only the ticks from the box's first stamp to its last count it (all of them if the ticks are out of order)
            lo = min((v for v in (a, up, d0) if v is not None), default=None)
            if lo is None:
                continue
            ends = [e for s, e in ((a, up), (d0, d1), (up, d0)) if s is not None]
            hi = math.inf if None in ends else max(ends)
            j0, j1 = (bisect.bisect_left(xs, lo), bisect.bisect_left(xs, hi)) if ordered else (0, len(xs))
            for j in range(j0, j1):
                x = xs[j]
                if a is not None and a <= x and (up is None or x < up):
                    series["starting"][j] += 1
                    if x < a + sw:
                        series["waiting"][j] += 1
                elif d0 is not None and d0 <= x and (d1 is None or x < d1):
                    series["stopping"][j] += 1
                elif up is not None and up <= x and (d0 is None or x < d0):
                    k = bisect.bisect_right(starts, x) - 1
                    key = "busy" if k >= 0 and x < busy[k][1] else "idle"
                    series[key][j] += 1
        # a cap only when the OpenEnv server has one set: its sessions, and (OpenEnv) its sandbox starts at once
        if m.caps.get("MAX_CONCURRENT_ENVS"):
            series["cap"] = [m.caps["MAX_CONCURRENT_ENVS"]] * len(ts)
        if m.caps.get("OPENENV_HARBOR_MAX_SANDBOX_STARTS"):
            series["start_cap"] = [m.caps["OPENENV_HARBOR_MAX_SANDBOX_STARTS"]] * len(ts)

    envsrv, srv_flames, srv_status = build_envsrv(m, T0, END)
    srv_summ = [{k: s[k] for k in ("i", "host", "caps", "span_s", "lag_n", "lag_s", "lag_max_s", "cpu_share", "trials", "sandboxes", "model_calls", "stacks")} for s in (envsrv or {}).get("servers", ())]
    levels = collections.Counter(cols["level"])
    n_in = [n for n in cols["n_cmd"] if n is not None]
    summ = {
        "trials": len(m.trials), "sandboxes": len(m.boxes), "rollouts_joined": sum(1 for th in join if join[th]),
        "rollouts_joined_by_time": sum(1 for th in join if join[th] == "time"),
        "trials_without_rollout": len(synth), "sessions": len(m.exts),
        "sessions_lost": sum(1 for e in m.exts if e.get("trial") is None),
        "model_calls": len(m.preqs), "model_calls_unattributed": len(m.orphan_calls),
        "calls": sum(len(v) for v in m.rows.values()),
        "phase_s": {k: round(v, 2) for k, v in sorted(phase_tot.items())},
        "ready_p50_s": quantile(ready, 0.5), "ready_p90_s": quantile(ready, 0.9), "ready_max_s": round(max(ready), 3) if ready else None,
        "alive_at_end": sum(cols["alive_at_end"]), "levels": dict(levels), "caps": m.caps or None,
        "caps_by": {k: v for k, v in m.caps_by.items() if len(v) > 1} or None,
        "clocks": dict(collections.Counter(c for c, n in zip(cols["clk"], cols["n_cmd"]) if n is not None)) or None,
        "commands": sum(n_in) if n_in else None,
        "commands_failed": sum(n for n in cols["n_cmd_failed"] if n is not None) if n_in else None,
        "processes": sum(n for n in cols["n_proc"] if n is not None) if n_in else None,
        "hooks": m.status or None,
        "stacks": ({"sandboxes": sum(1 for x in stk_info["stk"] if x), "samples": sum(n for n in stk_info["stk_n"] if n)}
                   if any(x is not None for x in stk_info["stk"]) else None),
        "stacks_every": m.stacks_every,
        "stacks_cost": stacks_cost(cols, ins, m.stacks_every) if cols["sb"] else None,
        "slow": slow_phases(cols, srv_summ) if cols["sb"] else None,
        "envsrv": srv_summ or None,
    }  # fmt: skip

    def annotate(rollouts):
        """Per rollout: its sandboxes, seconds by phase, its trial hash, how it was joined, and where the agent's time
        between model calls went."""
        if not rollouts:
            return
        ro_trial = {ro: th for th, ro in trial_ro.items()}
        session = collections.Counter()
        for r in rollout:
            a = (r.get("a") or {}) if r["k"] == "tool" else {}
            if a.get("phase") == "session" and r.get("ro") is not None:
                session[r["ro"]] += r["t1"] - r["t0"]
        rollouts["sb"], rollouts["sb_s"], rollouts["trial"], rollouts["join"], rollouts["agent_split"] = [], [], [], [], []
        for ro in rollouts["id"]:
            th = ro_trial.get(ro)
            gs = m.by_trial.get(th, []) if th else []
            ps = collections.Counter()
            for g in gs:
                ps.update(m.phase_seconds(g))
            if session.get(ro):
                ps["session"] += session[ro]
            rollouts["sb"].append(gs)
            rollouts["sb_s"].append({k: round(v, 3) for k, v in ps.items()} or None)
            rollouts["trial"].append(th)
            rollouts["join"].append(join.get(th) if th else None)
            rollouts["agent_split"].append(split.get(th) if th else None)

    return {"rollout": out_rollout, "req_done": req_done, "sandboxes": sandboxes, "series": series, "summary": summ,
            "annotate": annotate, "sbcmds": sbcmds, "sbprocs": sbprocs, "sbstacks": sbstacks, "envsrv": envsrv,
            "flames": srv_flames, "flame_status": srv_status,
            "swarm_ctx": {"model": m, "trial_ro": trial_ro, "ins": ins} if m.tswarms else None}  # fmt: skip


# --------------------------------------------------------------------------------------------- text timeline
def timeline_text(raw, which=None):
    """(text, ok): the trials of a capture directory, then one trial's timeline: phases, every call to its sandboxes
    with wall time and exit code, its model calls, and the level each sandbox reached."""
    m = load(raw)
    trials = sorted(set(m.trials) | set(m.by_trial), key=lambda th: m.trial_span(th)[0] or 0)
    if not trials:
        return (f"no sandbox records in {raw} (run the OpenEnv server under `agprof exec --out {raw} -- ...`, "
                "or profile() a rollout that builds Harbor trials)"), False  # fmt: skip
    lines = [f"{len(trials)} trial(s), {len(m.boxes)} sandbox(es), {len(m.preqs)} model call(s) in {raw}", ""]
    lines.append(f"  {'#':>3}  {'trial':8}  {'agent':24}  {'sandboxes':>9}  {'wall s':>8}  {'model calls':>11}")
    for i, th in enumerate(trials):
        t0, t1 = m.trial_span(th)
        agent = (m.trials.get(th) or {}).get("agent") or "?"
        lines.append(f"  {i:>3}  {th:8}  {agent[:24]:24}  {len(m.by_trial.get(th, [])):>9}  {t1 - t0:>8.2f}  {len(m.calls.get(th, [])):>11}")
    if which is None:
        th = trials[0]
    elif which.isdigit() and int(which) < len(trials):
        th = trials[int(which)]
    else:
        hits = [t for t in trials if t.startswith(which)]
        if len(hits) != 1:
            lines.append(f"\nno single trial matches {which!r}")
            return "\n".join(lines), False
        th = hits[0]
    T0, T1 = m.trial_span(th)
    tr = m.trials.get(th) or {}
    lines += ["", f"trial {th}  task {tr.get('task') or '?'}  agent {tr.get('agent') or '?'}  wall {T1 - T0:.2f} s"]
    for g in m.boxes:
        if m.boxes[g].get("trial") != th:
            continue
        b, (level, why), I = m.boxes[g], m.level(g), Inside(m, g)
        clock = {"host": "same clock", "sb": f"clock aligned to +-{I.unc * 1000:.0f} ms from {I.n} pulls", "dur": "durations only"}[I.clk]
        lines.append(f"  sandbox {g} ({b.get('backend') or '?'}, {b.get('role')}): level {level}" + (f" ({why})" if why else "")
                     + (f", {clock}, {len(I.cmds)} commands inside" if I.cmds else "")
                     + ("" if not I.stk else f", stacks off: {I.stk.get('why')}" if not I.stk.get("on")
                        else f", stacks: {sum(c.get('n') or 0 for c in I.chunks)} samples in {len(I.chunks)} chunks at {I.stk.get('rate')} Hz"
                        + (f" (the agent, {I.stk_skip}, is not a Python process: no stacks of it)" if I.stk_skip else "")
                        + (" (the agent process was not sampled)" if I.stk_miss else ""))
                     + (f", no stacks: this run sampled 1 sandbox in {m.stacks_every} (AGPROF_SANDBOX_STACKS={m.stacks_every})"
                        if not I.stk and b.get("role") == "env" and (m.stacks_every or 0) > 1 else ""))
    rows = []
    for t, ev in m.tevs.get(th, ()):
        rows.append((t, None, "event", ev, ""))
    for g in m.by_trial.get(th, ()):
        for r in m.rows[g]:
            a = r.get("a") or {}
            more = [f"rc={a['rc']}"] if "rc" in a else []
            if "in_ms" in a:
                more.append(f"inside {a['in_ms'] / 1000:.3f} s")
            if a.get("error"):
                more.append(a["error"])
            if r["t0"] - r["tq"] >= 0.001:
                more.append(f"waited {r['t0'] - r['tq']:.3f} s")
            rows.append((r["t0"], r["t1"] - r["t0"], a.get("phase") or "exec", f"{r['name']} [sb {g}]", " ".join(more)))
    for p in m.calls.get(th, ()):
        rows.append((p["t0"], p["t1"] - p["t0"], "model", "model call", f"p={p.get('p')} c={p.get('c')} {p.get('st')}"))
    for g in m.by_trial.get(th, ()):
        for c in Inside(m, g).cmds:
            if c["t0"] is None:
                continue
            more = [f"rc={c['rc']}" if c["rc"] is not None else "no end" if c["t1"] is None else f"rc=- gone by +{(c['t1_hi'] or c['t1']) - c['t0']:.3f} s"]
            if c["u"] is not None or c["s"] is not None:
                more.append(f"cpu {(c['u'] or 0) + (c['s'] or 0):.2f} s")
            wall = None if c["t1"] is None else c["t1"] - c["t0"]
            rows.append((c["t0"], wall if wall is not None else 0.0, "inside", "  " * c["depth"] + f"{c['name']} [sb {g}]", " ".join(more)))
    lines += ["", f"  {'t s':>9}  {'wall s':>8}  {'phase':9}  {'what':34}  detail"]
    for t, wall, phase, what, more in sorted(rows, key=lambda x: (x[0], x[1] is not None)):
        w = f"{wall:8.3f}" if wall is not None else " " * 8
        lines.append(f"  {t - T0:9.3f}  {w}  {phase:9}  {what[:34]:34}  {more}".rstrip())
    tot = collections.Counter()
    for g in m.by_trial.get(th, ()):
        tot.update(m.phase_seconds(g))
    lines += ["", "  seconds by phase: " + ", ".join(f"{k} {v:.2f}" for k, v in sorted(tot.items(), key=lambda kv: PHASES.index(kv[0]) if kv[0] in PHASES else 99))]
    calls = m.calls.get(th, [])
    if calls:
        lines.append(f"  model calls: {len(calls)}, {sum(p['t1'] - p['t0'] for p in calls):.2f} s")
    return "\n".join(lines), True
