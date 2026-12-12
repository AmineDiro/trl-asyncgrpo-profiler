"""What the Sandboxes view's All rollouts list draws when it opens, computed when the bundle is written, so it opens
without the call table (a million host calls in a long teams run, tens of MB). Standard library only.

The numbers are the viewer's own (viewer/sandbox.js: prepSandbox, sbTrack, sbPhaseSegs, sbSteps), worked out the same
way and in the same order. Only for sandboxes seen from outside (no in-box command records): with in-box records the
view reads its tables as before. The viewer draws the list, the page-top finding and the timeline's sandboxes lane from
it (the lane's steps in time chunks, read for a zoomed window); one rollout's view and the details read the tables.
"""

import math

SB_PH = ["start", "setup", "agent", "after", "download", "grade", "teardown"]
GAP = {"wait", "pre", "post", "tail", "alive", "gap"}
INF = math.inf


def _num(v):  # numOnly on a scalar: a finite number, a boolean, else None
    if isinstance(v, bool):
        return v
    if isinstance(v, (int, float)):
        return v if math.isfinite(v) else None
    return None


def _nums(v):  # numOnly on a value that may be a list
    return [_nums(x) for x in v] if isinstance(v, list) else _num(v)


def _add(vals):
    s = 0
    for v in vals:
        s += v
    return s


def _union(iv):
    out = []
    for a, b in sorted((x for x in iv if x[1] > x[0]), key=lambda x: x[0]):
        if out and a <= out[-1][1]:
            out[-1][1] = max(out[-1][1], b)
        else:
            out.append([a, b])
    return out


def _jmin(*v):  # Math.min: null counts as 0
    return min(0 if x is None else x for x in v)


def _jmax(*v):
    return max(0 if x is None else x for x in v)


def _r(x):
    return None if x is None else round(x, 6)


def sandbox_overview(S, T, Ro, duration):
    """The `sandbox_overview` extra: the All rollouts list's rows, its head and the sandboxes lane's steps. None when the
    bundle has no sandbox, no tool call, or in-box command records."""
    if not S or not S.get("sb") or not T or not T.get("tq"):
        return None
    text = {"trial", "role", "backend", "image", "err", "ready_at", "clk", "level", "why", "stk_how", "stk_why", "stk_skip"}
    S = {k: (v if k in text else _nums(v)) for k, v in S.items()}
    n_sb = len(S["sb"])
    row = {}
    for i, g in enumerate(S["sb"]):
        row[g] = i
    names, name, tq, t0, t1, ok = T["names"], T["name"], T["tq"], T["t0"], T["t1"], T["ok"]
    attrs, attr = T.get("attrs") or [], T["attr"]
    calls, A = {}, {}
    for i in range(len(tq)):
        a = (attrs[attr[i] - 1] if attr[i] and attr[i] - 1 < len(attrs) else None) or {}
        if a.get("src") != "sandbox":
            continue
        a = {**a, **{k: _nums(a[k]) for k in ("sb", "x", "rc", "in_ms") if k in a}}
        A[i] = a
        if a.get("sb") is not None and a.get("phase") in SB_PH:
            calls.setdefault(a["sb"], []).append(i)
    ext = {}
    for g, js in calls.items():
        e = {}
        for j in js:
            v = e.setdefault(A[j]["phase"], [INF, -INF])
            v[0] = min(v[0], tq[j])
            v[1] = max(v[1], t1[j])
        ext[g] = e

    def host_fail(j):
        rc = A[j].get("rc")
        rc = 0 if rc is None else rc
        return not ok[j] or isinstance(rc, bool) or rc != 0

    hc = {}

    def host_cmds(g):
        if g not in hc:
            hc[g] = [j for j in calls.get(g, []) if names[name[j]].startswith("exec")]
        return hc[g]

    def ext_of(gs):
        e = {}
        for g in gs:
            for p, v in ext.get(g, {}).items():
                w = e.setdefault(p, [INF, -INF])
                w[0] = min(w[0], v[0])
                w[1] = max(w[1], v[1])
        return e

    def track(r):  # sbTrack, the host-calls path: the agent run as model calls, exec calls and the agent's own time
        e, gen = r["ext"], r["gen"]
        w = e.get("agent") or ([gen[0], gen[-1]] if gen else None)
        if w and gen:
            w = [min(w[0], gen[0]), max(w[1], gen[-1])]
        if not w or not (w[1] > w[0]):
            return None
        w0, w1 = w

        def cl(t):
            return max(w0, min(w1, t))

        model = [[gen[q], gen[q + 1]] for q in range(0, len(gen) - 1, 2)]
        first = min((m[0] for m in model), default=INF)
        cmds = [[t0[j], t1[j]] for g in r["gs"] for j in host_cmds(g) if A[j].get("phase") == "agent"]
        M = _union([[cl(a), cl(b)] for a, b in model])
        U = _union([[cl(a), cl(b)] for a, b in model + cmds])
        last = U[-1][1] if U else -INF
        own, t = [], w0
        for a, b in U + [[w1, w1]]:
            if a > t + 1e-9:
                own.append(("startup" if a <= first + 1e-9 else "wrapup" if t >= last - 1e-9 else "between", t, a))
            t = max(t, b)
        m, busy = _add(x[1] - x[0] for x in M), _add(x[1] - x[0] for x in U)

        def sub(k):
            return _add(o[2] - o[1] for o in own if o[0] == k)

        return {"w0": w0, "w1": w1, "tot": [w1 - w0, m, busy - m, w1 - w0 - busy, sub("startup"), sub("between"), sub("wrapup"), sub("noend")]}

    def phase_segs(r, tk):  # sbPhaseSegs
        i, e, a, b = r["i"], r["ext"], r["t0"], r["t1"]
        sw, ask = S["start_wait"][i] or 0, S["t_ask"][i]
        iv = []
        if sw > 0.0005 and ask is not None:
            iv.append((ask, ask + sw, "wait"))
        if tk:
            iv.append((tk["w0"], tk["w1"], "agent"))
        for p in SB_PH:
            if e.get(p) and not (p == "agent" and tk):
                iv.append((e[p][0], e[p][1], p))
        f, l = min((x[0] for x in iv), default=INF), max((x[1] for x in iv), default=-INF)
        post = "post" if e.get("teardown") else "alive" if S["alive_at_end"][i] else "tail"
        cuts = sorted(t for t in {a, b, *(t for x in iv for t in x[:2])} if a <= t <= b)
        segs = []
        for q in range(len(cuts) - 1):
            m = (cuts[q] + cuts[q + 1]) / 2
            hit = next((x for x in iv if x[0] <= m < x[1]), None)
            k = hit[2] if hit else "pre" if m < f else post if m > l else "gap"
            if segs and segs[-1][0] == k:
                segs[-1][1] += cuts[q + 1] - cuts[q]
            else:
                segs.append([k, cuts[q + 1] - cuts[q]])
        return [s for s in segs if s[1] > 0.0005]

    keys = ["id", "g", "nl", "ngs", "level", "t0", "t1", "base", "end", "sw", "ask", "n_cmd", "n_fail", "n_model"]
    cols = {k: [] for k in keys}
    ph_cols = {k: [] for k in ["wait", "out", *SB_PH]}
    ext_cols = {p: [] for p in SB_PH}
    tots, phs, walls = [], [], []
    Ro = Ro or {}
    rid, rsb, rt0, rt1, rgen = (Ro.get(k) or [] for k in ("id", "sb", "t0", "t1", "gen"))
    for k in range(len(rid)):
        gs = [x for x in (_nums(rsb[k]) or []) if x in row]
        if not gs:
            continue
        g = gs[0]
        i = row[g]
        gen = _nums(rgen[k]) if k < len(rgen) and rgen[k] else []
        a, b = _num(rt0[k]), _num(rt1[k])
        base = _jmin(a, *(S["t_ask"][row[x]] if S["t_ask"][row[x]] is not None else a for x in gs))
        end = _jmax(b, *(S["t_down1"][row[x]] if S["t_down1"][row[x]] is not None else b for x in gs))
        hs = [j for x in gs for j in host_cmds(x)]
        subs = sorted({S["sub"][row[x]] for x in gs if S.get("sub") and S["sub"][row[x]] is not None})
        r = {"i": i, "gs": gs, "ext": ext_of(gs), "t0": a, "t1": b, "gen": gen}
        tk = track(r)
        ph = {"wait": 0, "out": 0, **{p: 0 for p in SB_PH}}
        for s, v in phase_segs(r, tk):
            ph["out" if s in GAP and s != "wait" else s] += v
        vals = [_num(rid[k]), g, len(subs) if len(subs) > 1 else 0, len(gs), S["level"][i], _r(a), _r(b), _r(base), _r(end),
                _r(S["start_wait"][i]), _r(S["t_ask"][i]), len(hs), sum(1 for j in hs if host_fail(j)), len(gen) / 2]  # fmt: skip
        for c, v in zip(keys, vals):
            cols[c].append(v)
        for p, v in ph.items():
            ph_cols[p].append(_r(v))
        for p in SB_PH:
            ext_cols[p].append([_r(x) for x in r["ext"][p]] if p in r["ext"] else None)
        tots.append([_r(x) for x in tk["tot"]] if tk else None)
        phs.append(ph)
        walls.append(b - a)
    cols["n_model"] = [int(v) if v == int(v) else v for v in cols["n_model"]]
    lv, be = {}, {}
    for v in S["level"]:
        lv[v] = lv.get(v, 0) + 1
    for v in S["backend"]:
        be[v or "?"] = 1
    head = {"n_sb": n_sb, "levels": list(lv.items()), "backends": ", ".join(be), "alive": sum(1 for v in S["alive_at_end"] if v),
            "lost": sum(1 for v in S["level"] if v in ("lost", "partial")), "waited": sum(1 for v in S["start_wait"] if v is not None and v > 0.01),
            "all_host": all(v in ("host", "open") for v in S["level"])}  # fmt: skip
    # the page's finding (sandbox.js: sbFinding, sbSlowStart) without the rows: sums in the rows' order
    tot = {p: _add(x[p] for x in phs) for p in ["wait", *SB_PH]}

    def med(k):
        v = sorted(x[k] for x in phs if x[k] > 0)
        return v[min(len(v) - 1, math.floor(0.5 * len(v)))] if v else None

    head["sum"] = {"n": len(phs), "wall": _add(walls), "tot": tot, "med": {"start": med("start"), "setup": med("setup")}}
    steps = _steps(S, calls, A, t0, t1, duration)
    head["max"] = max((a + b + c for a, b, c in zip(steps["starting"], steps["up"], steps["stopping"])), default=0) or 1
    return {"head": head, "ros": {**cols, "ph": ph_cols, "ext": ext_cols, "tot": tots}, "lane": _lane(steps, duration), "steps": steps}


LANE = 2048  # the lane's samples over the whole run (the steps themselves are read for a zoomed window)


def _lane(steps, end):
    """The steps sampled at the middle of LANE equal buckets of the run: what the lane draws at full zoom."""
    dt, ts, out, j = max(end, 1e-9) / LANE, steps["t"], {k: [] for k in steps if k != "t"}, -1
    for b in range(LANE):
        m = (b + 0.5) * dt
        while j + 1 < len(ts) and ts[j + 1] <= m:
            j += 1
        for k in out:
            out[k].append(steps[k][j] if j >= 0 else 0)
    return {"dt": dt, **out}


def _steps(S, calls, A, t0, t1, end):
    """sbSteps: the sandboxes alive by state, one row per change, as columns t, starting, waiting, stopping, up, busy."""
    ev = []

    def add(a, b, k):
        if a is None:
            return
        b = end if b is None else b
        if b > a:
            ev.append((a, k, 1))
            ev.append((b, k, -1))

    for i in range(len(S["sb"])):
        a, up, d0, d1, sw = S["t_ask"][i], S["t_up"][i], S["t_down0"][i], S["t_down1"][i], S["start_wait"][i] or 0
        add(a, up if up is not None else d0, "starting")
        if sw > 0:
            add(a, a + sw, "waiting")
        add(d0, d1, "stopping")
        if up is None:
            continue
        up_end = d0 if d0 is not None else end
        busy = sorted(([max(up, t0[j]), min(up_end, t1[j])] for j in calls.get(S["sb"][i], []) if A[j]["phase"] not in ("start", "teardown")), key=lambda x: x[0])  # fmt: skip
        merged = []
        for p, q in busy:
            if q <= p:
                continue
            if merged and p <= merged[-1][1]:
                merged[-1][1] = max(merged[-1][1], q)
            else:
                merged.append([p, q])
        add(up, up_end, "up")
        for p, q in merged:
            add(p, q, "busy")
    ev.sort(key=lambda x: (x[0], x[2]))
    order = ["starting", "waiting", "stopping", "up", "busy"]
    cur = dict.fromkeys(order, 0)
    out, last = {"t": [], **{k: [] for k in order}}, None
    for t, k, d in ev:
        cur[k] += d
        if out["t"] and last == t:
            for c in order:
                out[c][-1] = cur[c]
        else:
            out["t"].append(_r(t))
            last = t
            for c in order:
                out[c].append(cur[c])
    return out
