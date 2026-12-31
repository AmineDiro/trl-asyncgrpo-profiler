"""
`extra/teams.json` for `pi-swarm` (`pi + pi-subagents`) rollouts: builds the same `teams` bundle schema as
`build/teams.py` from `tswarm` records (capture/subagents.py) joined with `build/sandbox.py` (host-clock sandbox
lifecycle and capture-proxy model calls for both orchestrator and workers).

Every rollout in a swarm run becomes one team with:
- lane 0: `orchestrator`
- lanes 1..K: each spawned subagent child (`worker-1`, `scout-1`, `scout-2`, ...)
- delegation waves (`rounds`): groups of overlapping/concurrent children, with the slowest child in each wave marked
  as the barrier holder (`crit`) and `wait_tail` = slowest minus second-slowest child end time.
- clock alignment: sandbox timestamps (`tswarm`) are aligned to the host clock by matching orchestrator model-call end
  timestamps against the OpenEnv capture proxy's host-clock `preq` completions (falling back to the in-box kit's clock
  brackets, then `agent-start`), so every lane lines up directly with the trainer, vLLM, and sandbox timeline.

Standard library only.
"""

from __future__ import annotations

import bisect
import collections
import statistics

from .teams import KINDS, K, _pct, _q, _r
from .util import quantile


_FILE_TOOLS = {"read", "write", "edit", "grep", "find", "ls", "glob", "view", "patch", "apply_patch"}
_ORCH_TOOLS = {"subagent", "subagent_agents", "subagent_status", "subagent_stop", "subagent_control", "delegate"}


def _tool_kind(name: str) -> str:
    n = (name or "").lower()
    if n in ("bash", "shell", "exec", "exec_command", "run", "terminal"):
        return "bash"
    if n in _FILE_TOOLS:
        return "file"
    if n in _ORCH_TOOLS or n.startswith("subagent"):
        return "board"
    return "bash"


def _max_concurrency(spans: list[tuple[float, float]]) -> int:
    edges = sorted([(a, 1) for a, _ in spans] + [(b, -1) for _, b in spans], key=lambda x: (x[0], x[1]))
    best = cur = 0
    for _, d in edges:
        cur += d
        if cur > best:
            best = cur
    return best


def _align_offset(sw: dict, orch_preqs: list[dict], inside_off: float | None, agent_t0: float | None) -> tuple[float, str]:
    """Return `(offset, how)` such that `host_t = sb_t - offset`."""
    orch = next((a for a in sw.get("actors") or () if a.get("role") == "orchestrator"), None)
    if orch and orch_preqs:
        sb_t1 = [e["t1"] for e in orch.get("events") or () if e.get("k") == "model" and isinstance(e.get("t1"), (int, float))]
        hq_t1 = sorted(p["t1"] for p in orch_preqs if isinstance(p.get("t1"), (int, float)))
        if sb_t1 and hq_t1:
            n = min(len(sb_t1), len(hq_t1))
            if len(sb_t1) == len(hq_t1):
                diffs = [a - b for a, b in zip(sb_t1, hq_t1)]
            else:
                # Match the first n turns in order (pi writes every assistant turn right as proxy returns)
                diffs = [sb_t1[i] - hq_t1[i] for i in range(n)]
            if diffs:
                return statistics.median(diffs), "preq"
    if inside_off is not None:
        return inside_off, "kit"
    if agent_t0 is not None and isinstance(sw.get("t0"), (int, float)):
        return sw["t0"] - agent_t0, "agent_start"
    return 0.0, "host"


def _detect_waves(children: list[dict], host) -> list[dict]:
    """Group spawned children into overlapping delegation waves, ordered by start time."""
    spans = []
    for ch in children:
        a = host(ch.get("t_open") if ch.get("t_open") is not None else ch["t0"])
        b = host(ch["t1"])
        if a is not None and b is not None and b >= a:
            spans.append((a, b, ch["sub"]))
    spans.sort()
    waves = []
    cur = []
    cur_end = None
    for a, b, s in spans:
        # Children whose intervals overlap (or start within 1.5s of the previous wave's end as part of one batch)
        if not cur or a <= cur_end:
            cur.append((a, b, s))
            cur_end = b if cur_end is None else max(cur_end, b)
        else:
            waves.append(cur)
            cur = [(a, b, s)]
            cur_end = b
    if cur:
        waves.append(cur)

    out = []
    for r_idx, group in enumerate(waves):
        per = {}
        for a, b, s in group:
            if s in per:
                per[s] = (min(per[s][0], a), max(per[s][1], b))
            else:
                per[s] = (a, b)
        t0 = min(a for a, _ in per.values())
        t1 = max(b for _, b in per.values())
        crit = max(per, key=lambda s: per[s][1])
        ends = sorted(b for _, b in per.values())
        second = ends[-2] if len(ends) > 1 else ends[-1]
        out.append({"r": r_idx, "t0": t0, "t1": t1, "crit": crit, "second": second, "per": per, "open": False})
    return out


def _swarm_findings(S: dict, teams: list[dict]) -> list[dict]:
    out = []
    sw = S["swarm"]
    w = S["wall"]
    pt = S["path_time"]
    tot_p = sum(pt.values()) or 1
    if w["n"]:
        top = [(k, v) for k, v in sorted(pt.items(), key=lambda kv: -kv[1]) if v][:5]
        out.append({
            "h": f"Rollout wall p50 {w['p50']:.0f} s, p90 {w['p90']:.0f} s over {w['n']} swarm rollouts",
            "p": "Along each rollout's critical path (sandbox start/setup, orchestrator turns, slowest child of each parallel wave, verifier/teardown): "
                 + ", ".join(f"{k} {_pct(v, tot_p)}%" for k, v in top) + ".",
        })
    n_tot = sw["rollouts"]
    n_del = sw["delegated_rollouts"]
    n_par = sw["parallel_rollouts"]
    if n_tot:
        out.append({
            "h": f"Delegation: {n_del}/{n_tot} rollouts ({_pct(n_del, n_tot)}%) spawned subagents, {n_par} ({_pct(n_par, n_tot)}%) ran 2+ in parallel",
            "p": f"{sw['children']} subagent runs total ({sw['children_finished']} finished, {sw['children_unfinished']} unfinished"
                 + (f", {sw['children_leaked']} leaked tool-call syntax" if sw["children_leaked"] else "")
                 + f"). By role: {', '.join(f'{k} x{v}' for k, v in sorted(sw['by_role'].items())) or 'none'}. "
                 + f"Peak concurrency distribution: {', '.join(f'{k}: {v}' for k, v in sorted(sw['concurrency_hist'].items()))}.",
        })
    om, wm = sw["orchestrator_model"], sw["worker_model"]
    if om["n"] or wm["n"]:
        tot_m = (om["sum"] or 0) + (wm["sum"] or 0) or 1
        out.append({
            "h": f"Shared vLLM model time: orchestrator {om['n']} calls ({_pct(om['sum'] or 0, tot_m)}%, p50 {om['tok_s_p50'] or 0:.0f} tok/s) vs workers {wm['n']} calls ({_pct(wm['sum'] or 0, tot_m)}%, p50 {wm['tok_s_p50'] or 0:.0f} tok/s)",
            "p": f"Orchestrator: {om['c_tok']:,} output tokens (p50 wall {om['p50'] or 0:.1f} s, p90 {om['p90'] or 0:.1f} s). "
                 f"Workers: {wm['c_tok']:,} output tokens (p50 wall {wm['p50'] or 0:.1f} s, p90 {wm['p90'] or 0:.1f} s).",
        })
    d = S["decode_by_running"]
    if len(d) > 1:
        out.append({
            "h": "Decode rate per call falls with concurrent model calls in flight: "
                 + ", ".join(f"{k}: {v['p50']:.0f} tok/s" for k, v in d.items()),
            "p": "p50 of completion tokens / wall across all orchestrator + worker calls by calls in flight at midpoint (n: "
                 + ", ".join(f"{k} {v['n']}" for k, v in d.items()) + ").",
        })
    bw = S["barrier_wait"]
    if bw["n"] and (bw["sum"] or 0) > 0:
        h = S["holder"]
        tot_h = sum(h.values()) or 1
        out.append({
            "h": f"Wave straggler tail: p50 {bw['p50']:.1f} s, p90 {bw['p90']:.1f} s across {bw['n']} parallel waves (total {bw['sum']:.0f} s)",
            "p": f"The slowest child holding each wave spent {_pct(h.get('model', 0), tot_h)}% in model calls, "
                 f"{_pct(h.get('bash', 0), tot_h)}% in bash, {_pct(h.get('file', 0), tot_h)}% in file tools.",
        })
    c = S["at_cap"]
    if c["n"]:
        out.append({
            "h": f"{c['n']} model calls hit the {c['cap']}-token completion cap ({c['s']:.0f} s, {_pct(c['s'], c['model_s'])}% of model time)",
            "p": "Completions cut off at max_tokens waste generation time and can leave workers unfinished.",
        })
    if sw["child_startup"]["n"]:
        cs = sw["child_startup"]
        out.append({
            "h": f"Subagent startup overhead: p50 {cs['p50']:.2f} s, p90 {cs['p90']:.2f} s ({cs['n']} spawns)",
            "p": "Time from child session open to its first prompt message (Node + pi + extension boot inside the sandbox).",
        })
    return out


def build_swarm_teams(sbx: dict | None, rollout: list[dict], T0: float, END: float):
    """Build `extra/teams.json` from `tswarm` records captured by the OpenEnv server, or None when none exist."""
    if not sbx or not sbx.get("swarm_ctx"):
        return None
    ctx = sbx["swarm_ctx"]
    m = ctx["model"]
    tswarms = m.tswarms
    if not tswarms:
        return None
    trial_ro = ctx["trial_ro"]
    ins = ctx["ins"]
    rel = lambda t: None if t is None else t - T0  # noqa: E731
    ros = {r["id"]: r for r in rollout if r["k"] == "rollout"}

    seg = {c: [] for c in ("team", "sub", "t0", "t1", "kind", "ref")}
    calls = {c: [] for c in ("team", "sub", "t0", "t1", "p", "c", "r", "st", "open", "role")}
    toks = {c: [] for c in ("team", "sub", "tq", "t0", "t1")}
    execs = {c: [] for c in ("team", "sub", "t0", "t1", "kind", "name", "rc", "ok", "sh", "rt_err", "board", "infl", "txt", "to")}
    cmds = {c: [] for c in ("cmd", "head", "tail", "n_out")}
    board = {c: [] for c in ("team", "sub", "cmd", "args", "ps", "t0", "t1", "lw", "ln", "lwx", "lh", "rs", "rb", "ws", "wb", "ss", "sn", "n", "rc", "err", "x")}
    teams = []

    hold_split = collections.Counter()
    by_role = collections.Counter()
    tool_stats = collections.defaultdict(lambda: {"n": 0, "err": 0, "durs": []})
    child_startups = []
    orch_mw, orch_rates, orch_c_tot, orch_p_tot, orch_r_tot = [], [], 0, 0, 0
    work_mw, work_rates, work_c_tot, work_p_tot, work_r_tot = [], [], 0, 0, 0
    conc_hist = collections.Counter()
    align_how = collections.Counter()
    total_children = total_finished = total_leaked = 0

    # Order trials chronologically by rollout start / trial span
    ordered = sorted(
        tswarms.items(),
        key=lambda kv: ((ros.get(trial_ro.get(kv[0])) or {}).get("t0") or m.trial_span(kv[0])[0] or 0),
    )

    for th, sw in ordered:
        ro = trial_ro.get(th)
        if ro is None:
            continue
        rr = ros.get(ro) or {}
        team = len(teams)

        # Sandbox & trial host-clock bounds
        gs = m.by_trial.get(th, ())
        env_g = next((g for g in gs if m.boxes[g].get("role") == "env"), gs[0] if gs else None)
        I = ins.get(env_g) if env_g is not None else None
        inside_off = I.off if (I is not None and I.clk != "dur") else None
        ev0 = m.ev0.get(th, {})
        agent_t0 = ev0.get("agent-start")
        trial_preqs = m.calls.get(th, ())
        orch_preqs = [p for p in trial_preqs if m.key_role.get(p.get("cap"), "orchestrator") == "orchestrator"]

        off, how = _align_offset(sw, orch_preqs, inside_off, agent_t0)
        align_how[how] += 1
        host = lambda t, _off=off: None if not isinstance(t, (int, float)) else t - _off  # noqa: E731

        t_span0, t_span1 = m.trial_span(th)
        t_start = rr.get("t0") or t_span0 or host(sw["t0"])
        t_end = rr.get("t1") or t_span1 or host(sw["t1"])
        if t_start is None or t_end is None or t_end < T0 or t_start > END:
            continue
        if t_end <= t_start:
            t_end = t_start + 0.001

        actors = list(sw.get("actors") or ())
        if not actors:
            continue
        children = [a for a in actors if a.get("role") != "orchestrator"]
        child_spans = []
        for ch in children:
            by_role[ch.get("role") or "worker"] += 1
            total_children += 1
            if ch.get("finished"):
                total_finished += 1
            if ch.get("leaked"):
                total_leaked += 1
            a0 = host(ch.get("t_open") if ch.get("t_open") is not None else ch["t0"])
            a1 = host(ch["t1"])
            if a0 is not None and a1 is not None:
                child_spans.append((a0, a1))
            if ch.get("t_open") is not None and ch.get("t_user") is not None and ch["t_user"] >= ch["t_open"]:
                child_startups.append(ch["t_user"] - ch["t_open"])
        max_conc = _max_concurrency(child_spans)
        conc_hist[str(max_conc)] += 1

        waves = _detect_waves(children, host)
        per_agent = collections.defaultdict(list)  # sub -> [(t0, t1, kind, ref)]

        # Add sandbox lifecycle phases onto orchestrator (sub 0) so the critical path shows sandbox start/setup/grade/stop
        orch_sub = actors[0]["sub"]
        if env_g is not None:
            for r in m.rows.get(env_g, ()):
                ph = (r.get("a") or {}).get("phase")
                if ph in ("start", "setup", "grade", "teardown", "download"):
                    kd = "start" if ph in ("start", "setup") else "grade" if ph == "grade" else "stop"
                    xi = len(execs["t0"])
                    for col, val in (
                        ("team", team), ("sub", orch_sub), ("t0", _r(rel(r["t0"]))), ("t1", _r(rel(r["t1"]))),
                        ("kind", kd), ("name", f"{ph}: {r['name']}"), ("rc", (r.get("a") or {}).get("rc")),
                        ("ok", r.get("ok")), ("sh", None), ("rt_err", None), ("board", None), ("infl", 1),
                        ("txt", None), ("to", False),
                    ):
                        execs[col].append(val)
                    per_agent[orch_sub].append((r["t0"], r["t1"], kd, xi))

        # Populate per-actor events (model calls, tool calls, waits, child startup)
        for act in actors:
            s = act["sub"]
            role = act.get("role") or "worker"
            if role != "orchestrator" and act.get("t_open") is not None and act.get("t_user") is not None and act["t_user"] > act["t_open"]:
                a0, a1 = host(act["t_open"]), host(act["t_user"])
                xi = len(execs["t0"])
                for col, val in (
                    ("team", team), ("sub", s), ("t0", _r(rel(a0))), ("t1", _r(rel(a1))),
                    ("kind", "exec_start"), ("name", "child startup"), ("rc", 0), ("ok", True),
                    ("sh", None), ("rt_err", None), ("board", None), ("infl", 1), ("txt", None), ("to", False),
                ):
                    execs[col].append(val)
                per_agent[s].append((a0, a1, "exec_start", xi))

            for ev in act.get("events") or ():
                ek = ev.get("k")
                a0, a1 = host(ev.get("t0")), host(ev.get("t1"))
                if a0 is None or a1 is None or a1 <= a0:
                    continue
                if ek == "model":
                    ci = len(calls["t0"])
                    p_v, c_v, r_v = ev.get("p") or 0, ev.get("c") or 0, ev.get("r") or 0
                    st = ev.get("stop") or "ok"
                    for col, val in (
                        ("team", team), ("sub", s), ("t0", _r(rel(a0))), ("t1", _r(rel(a1))),
                        ("p", p_v), ("c", c_v), ("r", r_v), ("st", st), ("open", False), ("role", role),
                    ):
                        calls[col].append(val)
                    per_agent[s].append((a0, a1, "model", ci))
                    dur = a1 - a0
                    if role == "orchestrator":
                        orch_mw.append(dur)
                        orch_c_tot += c_v
                        orch_p_tot += p_v
                        orch_r_tot += r_v
                        if c_v and dur > 0.05:
                            orch_rates.append(c_v / dur)
                    else:
                        work_mw.append(dur)
                        work_c_tot += c_v
                        work_p_tot += p_v
                        work_r_tot += r_v
                        if c_v and dur > 0.05:
                            work_rates.append(c_v / dur)
                elif ek == "wait":
                    # Match wait to the overlapping wave if any
                    w_ref = next((w["r"] for w in waves if a0 < w["t1"] and a1 > w["t0"]), None)
                    per_agent[s].append((a0, a1, "team_wait", w_ref))
                elif ek == "tool":
                    tname = ev.get("name") or "tool"
                    kd = _tool_kind(tname)
                    ok = bool(ev.get("ok", True))
                    xi = len(execs["t0"])
                    for col, val in (
                        ("team", team), ("sub", s), ("t0", _r(rel(a0))), ("t1", _r(rel(a1))),
                        ("kind", kd), ("name", tname), ("rc", 0 if ok else 1), ("ok", ok),
                        ("sh", None), ("rt_err", None), ("board", None), ("infl", 1), ("txt", None), ("to", False),
                    ):
                        execs[col].append(val)
                    per_agent[s].append((a0, a1, kd, xi))
                    ts_entry = tool_stats[tname]
                    ts_entry["n"] += 1
                    if not ok:
                        ts_entry["err"] += 1
                    ts_entry["durs"].append(a1 - a0)

        # Build non-overlapping segments per actor
        agents_out = []
        crit_split = collections.Counter()
        tail_split = collections.Counter()
        orch_segs = []

        for act in actors:
            s = act["sub"]
            role = act.get("role") or "worker"
            ivs = list(per_agent.get(s, ()))
            # For children in a wave, time from child end to wave barrier is `team_wait`
            if role != "orchestrator":
                for w in waves:
                    if s in w["per"] and w["t1"] > w["per"][s][1] + 0.05:
                        ivs.append((w["per"][s][1], w["t1"], "team_wait", w["r"]))
            ivs.sort(key=lambda x: (x[0], K[x[2]]))

            # Children only exist during their own life (+ wave tail), whereas orchestrator spans [t_start, t_end]
            if role == "orchestrator":
                span0, span1 = t_start, t_end
            else:
                w_of = next((w for w in waves if s in w["per"]), None)
                span0 = max(t_start, host(act.get("t_open") if act.get("t_open") is not None else act["t0"]))
                span1 = min(t_end, max(host(act["t1"]), w_of["t1"] if w_of else host(act["t1"])))

            out, cur = [], span0
            for a0, a1, k_, ref in ivs:
                a0, a1 = max(a0, cur), min(a1, span1)
                if a1 <= a0:
                    continue
                if a0 > cur + 1e-4:
                    out.append((cur, a0, "other", None))
                out.append((a0, a1, k_, ref))
                cur = a1
            if span1 > cur + 1e-4:
                out.append((cur, span1, "other", None))

            if role == "orchestrator":
                orch_segs = out

            sp = collections.Counter()
            for a0, a1, k_, ref in out:
                seg["team"].append(team)
                seg["sub"].append(s)
                seg["t0"].append(_r(rel(a0), 4))
                seg["t1"].append(_r(rel(a1), 4))
                seg["kind"].append(K[k_])
                seg["ref"].append(ref)
                sp[k_] += a1 - a0

            for w in waves:
                if w["crit"] != s:
                    continue
                rs, rt = collections.Counter(), collections.Counter()
                for a0, a1, k_, _ in out:
                    o = min(a1, w["t1"]) - max(a0, w["t0"])
                    if o > 0:
                        crit_split[k_] += o
                        rs[k_] += o
                    o = min(a1, w["t1"]) - max(a0, w["second"])
                    if o > 0:
                        tail_split[k_] += o
                        rt[k_] += o
                w["split"] = {k_: v for k_ in KINDS for v in [_r(rs[k_], 2)] if v}
                w["tail"] = {k_: v for k_ in KINDS for v in [_r(rt[k_], 2)] if v}

            n_model = sum(1 for x in per_agent.get(s, ()) if x[2] == "model")
            agents_out.append({
                "sub": s,
                "name": act["name"],
                "role": role,
                "n_model": n_model,
                "n_tools": act.get("n_tools") or 0,
                "c_tok": act.get("c_tok") or 0,
                "p_tok": act.get("p_tok") or 0,
                "r_tok": act.get("r_tok") or 0,
                "finished": act.get("finished"),
                "leaked": act.get("leaked"),
                "exit_code": act.get("exit_code"),
                "effort": act.get("effort"),
                "split": {k: _r(v, 2) for k, v in sp.items()},
            })

        # Critical path over [t_start, t_end]:
        # - During each wave [w.t0, w.t1]: the straggler child (already in crit_split)
        # - Outside waves: the orchestrator's own states (start/setup, model, bash, file, grade, stop, other)
        wave_ivs = sorted((w["t0"], w["t1"]) for w in waves)
        path_c = collections.Counter(crit_split)
        for a0, a1, k_, _ in orch_segs:
            # Subtract wave intervals from [a0, a1]
            rem = [(a0, a1)]
            for wa, wb in wave_ivs:
                nxt = []
                for x0, x1 in rem:
                    if wb <= x0 or wa >= x1:
                        nxt.append((x0, x1))
                    else:
                        if x0 < wa:
                            nxt.append((x0, wa))
                        if x1 > wb:
                            nxt.append((wb, x1))
                rem = nxt
            for x0, x1 in rem:
                if x1 > x0:
                    path_c[k_] += x1 - x0

        hold_split.update(crit_split)
        agent_start_t = ev0.get("agent-start") or host(sw["t0"])
        agent_end_t = ev0.get("agent-end") or host(sw["t1"])
        setup_s = max(0.0, (agent_start_t - t_start)) if agent_start_t is not None else 0.0
        after_s = max(0.0, (t_end - agent_end_t)) if agent_end_t is not None else 0.0
        rounds_s = sum(w["t1"] - w["t0"] for w in waves)
        rewards = sw.get("rewards") if isinstance(sw.get("rewards"), dict) else {}
        grades = [round(rewards["correctness"], 3)] if isinstance(rewards.get("correctness"), (int, float)) else None
        orch_tok = sum(a["c_tok"] for a in agents_out if a["role"] == "orchestrator")
        worker_tok = sum(a["c_tok"] for a in agents_out if a["role"] != "orchestrator")

        teams.append({
            "i": team,
            "ro": ro,
            "t0": _r(rel(t_start)),
            "t1": _r(rel(t_end)),
            "wall": _r(t_end - t_start, 2),
            "ok": rr.get("ok"),
            "error": None if rr.get("ok", True) else "rollout failed",
            "err_class": None,
            "grades": grades,
            "open": False,
            "board": th,
            "rounds_s": _r(rounds_s, 2),
            "setup_s": _r(setup_s, 2),
            "after_s": _r(after_s, 2),
            "agents": agents_out,
            "path": {k: _r(v, 2) for k, v in path_c.items() if v},
            "tail": {k: _r(v, 2) for k, v in tail_split.items() if v},
            "rounds": [
                {
                    "r": w["r"],
                    "t0": _r(rel(w["t0"])),
                    "t1": _r(rel(w["t1"])),
                    "crit": w["crit"],
                    "open": w["open"],
                    "wait_tail": _r(w["t1"] - w["second"], 2),
                    "per": {str(s): [_r(rel(a)), _r(rel(b))] for s, (a, b) in w["per"].items()},
                    "split": w.get("split", {}),
                    "tail": w.get("tail", {}),
                }
                for w in waves
            ],
            "n_board": len(children),
            "n_sh": 0,
            "n_children": len(children),
            "n_finished": sum(1 for a in agents_out if a["role"] != "orchestrator" and a.get("finished")),
            "n_leaked": sum(1 for a in agents_out if a["role"] != "orchestrator" and a.get("leaked")),
            "max_concurrent": max_conc,
            "orch_tok": orch_tok,
            "worker_tok": worker_tok,
        })

    if not teams:
        return None

    # Run-wide aggregates
    walls = [t["wall"] for t in teams]
    agent_time, path_time = collections.Counter(), collections.Counter()
    for t in teams:
        for a in t["agents"]:
            for k, v in a["split"].items():
                agent_time[k] += v
        for k, v in t["path"].items():
            path_time[k] += v or 0

    mw = [calls["t1"][i] - calls["t0"][i] for i in range(len(calls["t0"]))]
    rates = [calls["c"][i] / mw[i] for i in range(len(mw)) if calls["c"][i] and mw[i] > 0.05]

    # Decode rate by concurrent model calls in flight (orchestrator + worker combined on shared vLLM)
    ev = sorted([(t, 1) for t in calls["t0"]] + [(t, -1) for t in calls["t1"]])
    ts_ev, run_n, n_ = [], [], 0
    for t, d in ev:
        n_ += d
        ts_ev.append(t)
        run_n.append(n_)
    by_run = collections.defaultdict(list)
    for i in range(len(mw)):
        if calls["c"][i] and mw[i] > 0.05:
            k = run_n[max(0, bisect.bisect_right(ts_ev, (calls["t0"][i] + calls["t1"][i]) / 2) - 1)]
            by_run["1-3" if k <= 3 else "4-15" if k <= 15 else "16-31" if k <= 31 else "32+"].append(calls["c"][i] / mw[i])

    cap = max((c for c in calls["c"] if c), default=0)
    at_cap = [i for i, c in enumerate(calls["c"]) if c and c == cap] if cap >= 4096 else []

    swarm_summ = {
        "rollouts": len(teams),
        "delegated_rollouts": sum(1 for t in teams if t["n_children"] > 0),
        "parallel_rollouts": sum(1 for t in teams if t["max_concurrent"] >= 2),
        "children": total_children,
        "children_finished": total_finished,
        "children_unfinished": total_children - total_finished,
        "children_leaked": total_leaked,
        "by_role": dict(by_role),
        "concurrency_hist": dict(conc_hist),
        "clock_align": dict(align_how),
        "child_startup": _q(child_startups),
        "orchestrator_model": {**_q(orch_mw), "tok_s_p50": quantile(orch_rates, 0.5), "c_tok": orch_c_tot, "p_tok": orch_p_tot, "r_tok": orch_r_tot},
        "worker_model": {**_q(work_mw), "tok_s_p50": quantile(work_rates, 0.5), "c_tok": work_c_tot, "p_tok": work_p_tot, "r_tok": work_r_tot},
        "tools": {
            nm: {**_q(v["durs"]), "err": v["err"]}
            for nm, v in sorted(tool_stats.items(), key=lambda kv: -kv[1]["n"])[:20]
        },
    }

    summary = {
        "teams": len(teams),
        "teams_with_rounds": len(teams),
        "wall": _q(walls),
        "agent_time": {k: _r(v, 1) for k, v in agent_time.most_common()},
        "path_time": {k: _r(v, 1) for k, v in path_time.most_common()},
        "model": {**_q(mw), "tok_s": _q(rates), "c": _q([c for c in calls["c"] if c]), "p": _q([p for p in calls["p"] if p])},
        "tokenize": {"run": _q([]), "queue": _q([])},
        "exec_start": {},
        "exec_start_by_inflight": {},
        "exec_count": dict(collections.Counter(execs["kind"])),
        "board": {},
        "rt_errors": {},
        "team_errors": {},
        "http_errors": {},
        "timeouts": {"n": 0, "s": 0.0, "teams": 0, "exec_s": 0.0, "list": []},
        "decode_by_running": {k: _q(by_run[k]) for k in ("1-3", "4-15", "16-31", "32+") if by_run[k]},
        "at_cap": {"cap": cap, "n": len(at_cap), "s": _r(sum(mw[i] for i in at_cap), 1), "model_s": _r(sum(mw), 1)},
        "holder": {k: _r(v, 1) for k, v in hold_split.most_common()},
        "holder_timeouts": 0.0,
        "barrier_wait": _q([rd["wait_tail"] for t in teams for rd in t["rounds"] if len(rd["per"]) >= 2]),
        "swarm": swarm_summ,
    }
    busy = sum(v for k, v in agent_time.items() if k != "team_wait")
    summary["unattributed"] = _r(agent_time.get("other", 0) / busy, 4) if busy else None
    summary["findings"] = _swarm_findings(summary, teams)

    return {
        "mode": "swarm",
        "kinds": KINDS,
        "teams": teams,
        "seg": seg,
        "calls": calls,
        "toks": toks,
        "execs": execs,
        "cmds": cmds,
        "board": board,
        "summary": summary,
        "cpu": None,
        "stacks": None,
        "box_spy": None,
    }
