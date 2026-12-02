"""
Sandboxes, trials and model calls (capture/sandbox.py) -> the bundle's tool rows, `extra/sandboxes.json`, rollout
columns, series and summary; and the text timeline `agprof sandbox` prints. Standard library only.

Inputs: the rollout child's `rollout.jsonl` and every `ext/*.jsonl` (an env server under `agprof exec --out`, or a
driver). Each file numbers its own sandboxes, so a sandbox is (file, sb) here and gets one number for the run.

Join: a TRL rollout -> its trial by the `ext` record's trial hash (the trial name OpenEnv returned), cross-checked
with the capture session hash against the trial's key hashes; a trial built in the rollout child itself (white-box
Harbor) carries the rollout it ran in. A model call (`preq`) -> its trial by the session hash. A trial no TRL rollout
claims (an env server profiled alone, or a rollout whose result was lost) gets a rollout row of its own, so its
sandbox rows still have a rollout to sit in. Pairing such a trial with a TRL rollout by time is not done here.
"""

import collections
import json
import os


PHASES = ("session", "start", "setup", "agent", "download", "grade", "teardown", "exec")
SANDBOX_KINDS = ("sbx0", "sbx", "tev", "trial", "ext", "preq", "sbsrv", "auto")
LEVEL_WHY = {"no kit": "in-box kit not installed"}


def jl(path):
    """Records of one JSONL file; a line that does not parse (cut by a crash or a copy) is skipped."""
    out = []
    try:
        with open(path, errors="replace") as f:
            for line in f:
                line = line.strip()
                if line:
                    try:
                        r = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    if isinstance(r, dict) and "k" in r:
                        out.append(r)
    except OSError:
        pass
    return out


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
            for k in ("t", "t0", "tq", "t1", "t_down1"):
                if isinstance(r.get(k), (int, float)):
                    ts.append(r[k])
    return (min(ts), max(ts)) if ts else None


def _q(v, q):
    v = sorted(v)
    return round(v[min(len(v) - 1, int(q * len(v)))], 3) if v else None


def _union(ivs):
    tot, end = 0.0, None
    for a, b in sorted(ivs):
        if end is None or a >= end:
            tot += b - a
            end = b
        elif b > end:
            tot += b - end
            end = b
    return tot


class Model:
    """Everything the sandbox layer wrote, joined. `files`: [(name, records)], the rollout child's first."""

    def __init__(self, files):
        self.files = files
        self.boxes = {}  # global sb -> dict
        self.trials = {}  # trial hash -> trial record (+ "file")
        self.tevs = collections.defaultdict(list)  # trial hash -> [(t, ev)]
        self.exts, self.preqs, self.caps, self.status = [], [], {}, {}
        self.tools = []  # (file index, record): every tool record of ext files, and sandbox ones of the rollout child
        self.limits = []
        local = {}
        for fi, (name, recs) in enumerate(files):
            for r in recs:
                k = r["k"]
                if k == "sbx0":
                    local[(fi, r.get("sb"))] = dict(r, file=name, sbx=None)
                elif k == "sbx":
                    b = local.get((fi, r.get("sb")))
                    if b is not None:
                        b["sbx"] = r
                elif k == "trial" and r.get("trial"):
                    self.trials.setdefault(r["trial"], dict(r, file=name))
                elif k == "tev" and r.get("ro"):
                    self.tevs[r["ro"]].append((r["t"], r["ev"]))
                elif k == "ext":
                    self.exts.append(r)
                elif k == "preq":
                    self.preqs.append(r)
                elif k == "sbsrv":
                    self.caps.update(r.get("caps") or {})
                elif k == "auto" and r.get("sandbox"):
                    self.status[name] = r["sandbox"]
                elif k == "tool" and (fi > 0 or (r.get("a") or {}).get("src") == "sandbox"):
                    self.tools.append((fi, r))
                elif k == "tool_limit" and fi > 0:
                    self.limits.append(r)
        order = sorted(local, key=lambda key: (local[key].get("t") or 0, key[0], key[1] or 0))
        self.gid = {key: i for i, key in enumerate(order)}
        for key in order:
            self.boxes[self.gid[key]] = local[key]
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
        self.calls = collections.defaultdict(list)  # trial hash -> its model calls
        self.orphan_calls = []
        for p in self.preqs:
            th = self.keys.get(p.get("cap"))
            (self.calls[th] if th else self.orphan_calls).append(p)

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


def load(raw, rollout=None):
    rollout = rollout if rollout is not None else jl(os.path.join(raw, "rollout.jsonl"))
    return Model([("rollout", rollout), *ext_files(raw)])


# ------------------------------------------------------------------------------------------------------ build
def build_sandbox(raw, rollout, req_done, T0, END, ts):
    """
    Returns None when nothing was recorded, else a dict:
    - `rollout`: the rollout records to give `build_tools` (joined rollouts with their model calls as requests,
      one rollout per unclaimed trial, the env server's tool rows with their rollout and run-wide sandbox numbers)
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
            req_done[rid] = {"k": "req", "id": rid, "t0": p["t0"], "t1": p["t1"], "p": p.get("p"), "c": p.get("c"), "sub": 0}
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
    gid = {id(r): g for g, rows in m.rows.items() for r in rows}
    for fi, r in m.tools:
        a = dict(r.get("a") or {})
        g = gid.get(id(r))
        th = m.boxes[g].get("trial") if g is not None else r.get("ro") if isinstance(r.get("ro"), str) else None
        if g is not None:
            a["sb"] = g
        if fi == 0:  # the rollout child's own record, already in `rollout`: only its sandbox number changes
            r["a"] = a
            continue
        ro = trial_ro.get(th) if th else r.get("ro") if isinstance(r.get("ro"), int) else None
        if ro in known:
            a["nested"] = 1
        out_rollout.append(dict(r, ro=ro, a=a))
    out_rollout += m.limits

    # sandboxes table
    cols = {k: [] for k in ("sb", "ro", "trial", "role", "backend", "image", "t_ask", "t_up", "t_ready", "t_down0", "t_down1",
                            "ok", "err", "n_exec", "start_wait", "ask_up", "ask_box", "box_healthy", "up_setup", "setup_agent",
                            "phase_s", "clk", "clk_lo", "clk_hi", "level", "why", "alive_at_end")}  # fmt: skip
    ready, phase_tot = [], collections.Counter()
    for g, b in m.boxes.items():
        sbx = b["sbx"] or {}
        rows = sorted(m.rows[g], key=lambda r: r["t0"])
        start = next((r for r in rows if (r.get("a") or {}).get("phase") == "start"), None)
        t_ask = sbx.get("t_ask") or (start["tq"] if start else None)
        t_up = sbx.get("t_up") or (start["t1"] if start else None)
        setup_end = max((r["t1"] for r in rows if (r.get("a") or {}).get("phase") == "setup"), default=None)
        agent0 = next((t for t, ev in sorted(m.tevs.get(b.get("trial"), ())) if ev == "agent-start"), None)
        level, why = m.level(g)
        ps = m.phase_seconds(g)
        phase_tot.update(ps)
        if t_ask is not None and t_up is not None:
            ready.append(t_up - t_ask)
        cols["sb"].append(g)
        cols["ro"].append(trial_ro.get(b.get("trial"), -1))
        cols["trial"].append(b.get("trial"))
        cols["role"].append(b.get("role"))
        cols["backend"].append(b.get("backend"))
        cols["image"].append(b.get("image"))
        for k, v in (("t_ask", t_ask), ("t_up", t_up), ("t_ready", sbx.get("t_ready")), ("t_down0", sbx.get("t_down0")),
                     ("t_down1", sbx.get("t_down1"))):  # fmt: skip
            cols[k].append(rel(v))
        cols["ok"].append(sbx.get("ok"))
        cols["err"].append(sbx.get("err"))
        cols["n_exec"].append(sbx.get("n_exec"))
        cols["start_wait"].append(round(start["t0"] - start["tq"], 4) if start else None)
        cols["ask_up"].append(round(t_up - t_ask, 4) if t_ask is not None and t_up is not None else None)
        cols["ask_box"].append(None)  # needs the box's PID 1 start time, from the in-box kit
        cols["box_healthy"].append(None)
        cols["up_setup"].append(round(setup_end - t_up, 4) if setup_end is not None and t_up is not None else None)
        cols["setup_agent"].append(round(agent0 - (setup_end or t_up), 4) if agent0 is not None and (setup_end or t_up) else None)
        cols["phase_s"].append({k: round(v, 3) for k, v in ps.items()})
        cols["clk"].append("host")  # host-side stamps only so far: one clock
        cols["clk_lo"].append(None)
        cols["clk_hi"].append(None)
        cols["level"].append(level)
        cols["why"].append(why)
        cols["alive_at_end"].append(not b["sbx"])
    sandboxes = cols if m.boxes else None

    # series: sandboxes starting, idle (up, no call running), busy, stopping
    series = None
    if ts and m.boxes:
        series = {k: [0] * len(ts) for k in ("starting", "idle", "busy", "stopping")}
        for g, b in m.boxes.items():
            i = cols["sb"].index(g)
            a, up = cols["t_ask"][i], cols["t_up"][i]
            d0, d1 = cols["t_down0"][i], cols["t_down1"][i]
            busy = [(r["t0"] - T0, r["t1"] - T0) for r in m.rows[g] if (r.get("a") or {}).get("phase") not in ("start", "teardown")]
            for j, t in enumerate(ts):
                x = t - T0
                if a is not None and a <= x and (up is None or x < up):
                    series["starting"][j] += 1
                elif d0 is not None and d0 <= x and (d1 is None or x < d1):
                    series["stopping"][j] += 1
                elif up is not None and up <= x and (d0 is None or x < d0):
                    key = "busy" if any(p <= x < q for p, q in busy) else "idle"
                    series[key][j] += 1
        if m.caps.get("MAX_CONCURRENT_ENVS"):
            series["cap"] = [m.caps["MAX_CONCURRENT_ENVS"]] * len(ts)

    levels = collections.Counter(cols["level"])
    summ = {
        "trials": len(m.trials), "sandboxes": len(m.boxes), "rollouts_joined": sum(1 for th in join if join[th]),
        "trials_without_rollout": len(synth), "sessions": len(m.exts),
        "sessions_lost": sum(1 for e in m.exts if e.get("trial") is None),
        "model_calls": len(m.preqs), "model_calls_unattributed": len(m.orphan_calls),
        "calls": sum(len(v) for v in m.rows.values()),
        "phase_s": {k: round(v, 2) for k, v in sorted(phase_tot.items())},
        "ready_p50_s": _q(ready, 0.5), "ready_p90_s": _q(ready, 0.9), "ready_max_s": round(max(ready), 3) if ready else None,
        "alive_at_end": sum(cols["alive_at_end"]), "levels": dict(levels), "caps": m.caps or None,
        "hooks": m.status or None,
    }  # fmt: skip

    def annotate(rollouts):
        """Per rollout: its sandboxes, seconds by phase, its trial hash and how it was joined."""
        if not rollouts:
            return
        ro_trial = {ro: th for th, ro in trial_ro.items()}
        session = collections.Counter()
        for r in rollout:
            a = (r.get("a") or {}) if r["k"] == "tool" else {}
            if a.get("phase") == "session" and r.get("ro") is not None:
                session[r["ro"]] += r["t1"] - r["t0"]
        rollouts["sb"], rollouts["sb_s"], rollouts["trial"], rollouts["join"] = [], [], [], []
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

    return {"rollout": out_rollout, "req_done": req_done, "sandboxes": sandboxes, "series": series, "summary": summ,
            "annotate": annotate}  # fmt: skip


# --------------------------------------------------------------------------------------------- text timeline
def timeline_text(raw, which=None):
    """(text, ok): the trials of a capture directory, then one trial's timeline: phases, every call to its sandboxes
    with wall time and exit code, its model calls, and the level each sandbox reached."""
    m = load(raw)
    trials = sorted(set(m.trials) | set(m.by_trial), key=lambda th: m.trial_span(th)[0] or 0)
    if not trials:
        return (f"no sandbox records in {raw} (run the env server under `agprof exec --out {raw} -- ...`, "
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
        b, (level, why) = m.boxes[g], m.level(g)
        lines.append(f"  sandbox {g} ({b.get('backend') or '?'}, {b.get('role')}): level {level}" + (f" ({why})" if why else ""))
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
