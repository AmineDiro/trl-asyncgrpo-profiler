"""What the Tools view's Overview draws when it opens, computed when the bundle is written, so the view opens without
the call table (a million calls in a long teams run, tens of MB). Standard library only.

The numbers are the viewer's own (viewer/tools.js: toolsOverviewData, waitedBehind), for the window the page opens on
(core.js: steadyWindow), worked out the same way and in the same order: sums in a plain loop like `reduce` (Python's
`sum` of floats rounds differently), quantiles as the viewer picks them. The viewer uses them only while its window is
this one and the call table is not read; any other window, a slot row, a call, reads the table.
"""

import math


def _truthy(v):  # JavaScript's
    if v is None or v is False:
        return False
    if isinstance(v, (int, float)):
        return v == v and v != 0
    if isinstance(v, str):
        return v != ""
    return True


def _num(v):  # JavaScript's `+v || 0`
    if isinstance(v, bool):
        return float(v)
    try:
        x = float(v) if v is not None and v != "" else 0.0
    except (TypeError, ValueError):
        return 0.0
    return 0.0 if x != x else x


def _n(v):  # a rollout column value as the viewer has it (numOnly: anything but a finite number counts as 0 in a sum)
    return v if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) else 0


def _add(vals):
    s = 0
    for v in vals:
        s += v
    return s


def _quant(v, q):
    s = sorted(v)
    return s[min(len(s) - 1, math.floor(q * len(s)))]


def steady_window(steps, duration):
    """core.js: steadyWindow, the window the page opens on: past the first 15% of steps (at least 2)."""
    st = sorted(steps or [], key=lambda s: s["t0"])
    if len(st) < 4:
        return [0, duration]
    k = max(2, math.floor(len(st) * 0.15))
    return [st[k]["t0"], st[-1]["t1"]]


def tool_share(Ro, w0, w1):
    """tools.js: toolShare."""
    if not Ro or not Ro.get("t0"):
        return None
    wall = gen = wait = run = pre = btw = post = req = 0
    n, has_pre, req_s = 0, Ro.get("pre_s") is not None, Ro.get("req_s")
    for i in range(len(Ro["t0"])):
        t0, t1 = _n(Ro["t0"][i]), _n(Ro["t1"][i])
        if t1 < w0 or t0 > w1:
            continue
        n += 1
        wall += t1 - t0
        gen += _n(Ro["gen_s"][i])
        r = req_s[i] if req_s is not None else None
        req += _n(Ro["gen_s"][i] if not isinstance(r, (int, float)) or isinstance(r, bool) or not math.isfinite(r) else r)
        wait += _n(Ro["wait_s"][i])
        run += _n(Ro["run_s"][i])
        if has_pre:
            pre += _n(Ro["pre_s"][i])
            btw += _n(Ro["between_s"][i])
            post += _n(Ro["post_s"][i])
    if not wall:
        return None
    return {"n": n, "wall": wall, "req": req, "genS": gen, "gen": gen / wall, "wait": wait / wall, "run": run / wall,
            "other": max(0, wall - gen - wait - run) / wall,
            "phases": {"pre": pre / wall, "between": btw / wall, "post": post / wall} if has_pre else None}  # fmt: skip


def tools_overview(T, Ro, TW, steps, duration):
    """The Tools Overview's data for the opening window, with the table's names, limits and size: the `tools_overview`
    extra. None without a call."""
    n = len(T.get("tq") or [])
    if not n:
        return None
    attrs, attr = T.get("attrs") or [], T["attr"]
    A = [(attrs[a - 1] if a and a - 1 < len(attrs) else None) or {} for a in attr]
    dup = [_truthy(a.get("nested")) or _truthy(a.get("outer")) for a in A]
    tq, t0, t1, name, ok = T["tq"], T["t0"], T["t1"], T["name"], T["ok"]
    limits = T.get("limits") or {}
    limit = _add(limits.values()) or None
    w0, w1 = steady_window(steps, duration)
    inw = [i for i in range(n) if t1[i] >= w0 and tq[i] <= w1]
    idx = [i for i in inw if not dup[i]]
    by = [{"wait": [], "run": [], "fail": 0} for _ in T["names"]]
    for i in idx:
        run = t1[i] - t0[i]
        sh = min(run, max(0, _num(A[i].get("inner_wait_s"))))
        b = by[name[i]]
        b["wait"].append(t0[i] - tq[i] + sh)
        b["run"].append(run - sh)
        if not ok[i]:
            b["fail"] += 1
    max_tot = 1e-9
    for b in by:
        v = _add(b["wait"]) + _add(b["run"])
        if v > max_tot:
            max_tot = v
    rows = [[k, len(b["run"]), b["fail"], _add(b["wait"]), _add(b["run"]), _quant(b["wait"], 0.5), _quant(b["wait"], 0.9), max(b["wait"]),
             _quant(b["run"], 0.5), _quant(b["run"], 0.9), max(b["run"])] for k, b in enumerate(by) if b["run"]]  # fmt: skip
    ro_n = len((Ro or {}).get("t0") or [])
    tw = TW if TW and TW.get("t0") is not None else None
    tpr = max(1, tw["tasks"] / ro_n) if tw and _truthy(tw.get("tasks")) and ro_n else 1
    waited = sorted((i for i in inw if t0[i] - tq[i] > 0), key=lambda i: -(t0[i] - tq[i]))[:15]
    behind, excl = _waited_behind(T, A, dup, limits, limit) if limit else (None, [])
    waits = [[tq[i], t0[i], t1[i], name[i], A[i].get("db") if _truthy(A[i].get("db")) else None, behind(i) if behind else None] for i in waited]
    slow = []
    if ro_n:
        cand = [i for i in range(ro_n) if _n(Ro["t1"][i]) >= w0 and _n(Ro["t0"][i]) <= w1]
        cand.sort(key=lambda i: -(_n(Ro["t1"][i]) - _n(Ro["t0"][i])))
        slow = [[Ro["id"][i], Ro["g"][i], Ro["t0"][i], Ro["t1"][i], Ro["gen_s"][i], (Ro.get("split") or [None] * ro_n)[i]] for i in cand[:12]]
    return {"names": T["names"], "limits": limits, "n": n, "n_ro": ro_n, "window": [w0, w1], "excl": [[tq[i], t0[i], t1[i]] for i in excl],
            "data": {"n": len(idx), "sh": tool_share(Ro, w0, w1), "tpr": tpr, "by": rows, "maxTot": max_tot, "waits": waits, "slow": slow}}  # fmt: skip


def _waited_behind(T, A, dup, limits, limit):
    """tools.js: slotLayout's rows (calls laid out greedily on the pool's slots) and waitedBehind(i), as data the viewer
    words: ["same"], ["excl", name, db, waited, slots, ran], ["hold", calls, name, db, ran], or ["none"]; and the calls
    that take every slot (the timeline's strip over the tools lane)."""
    tq, t0, t1 = T["tq"], T["t0"], T["t1"]
    pools = len(limits) > 1
    groups = [{"name": k, "size": v, "free": [], "rows": []} for k, v in limits.items()] if pools else [{"name": None, "size": limit or 0, "free": [], "rows": []}]
    auto = set(T.get("limits_auto") or [])
    declared = any(k not in auto for k in limits)

    def slots(i):
        s = A[i].get("slots")
        return 1 if s is None else s

    def pooled(i):
        p = A[i].get("pool")
        return bool(limit) and ((p is not None and str(p) in limits) or declared)

    def is_zero(s):
        return isinstance(s, (int, float)) and not isinstance(s, bool) and s == 0

    order = sorted((i for i in range(len(tq)) if pooled(i) and t1[i] > t0[i] and not is_zero(slots(i)) and not dup[i]), key=lambda i: t0[i])
    excl = []
    for i in order:
        g = next((g for g in groups if g["name"] == A[i].get("pool")), groups[0]) if pools else groups[0]
        cap = g["size"] or 48
        if g["size"] and slots(i) >= g["size"] and g["size"] > 1:
            excl.append(i)
            continue
        r = next((k for k, f in enumerate(g["free"]) if f <= t0[i] + 1e-6), -1)
        if r < 0:
            if len(g["free"]) < cap:
                r = len(g["free"])
                g["free"].append(0)
                g["rows"].append([])
            else:
                r = 0
                for k in range(1, len(g["free"])):
                    if g["free"][k] < g["free"][r]:
                        r = k
        g["free"][r] = t1[i]
        g["rows"][r].append(i)
    rows = [row for g in groups for row in g["rows"]]
    nm, db = T["name"], (lambda j: A[j].get("db") if _truthy(A[j].get("db")) else None)

    def behind(i):
        a, b = tq[i], t0[i]
        if is_zero(slots(i)):
            return ["same"]
        best, bo = None, 0
        for e in excl:
            if e == i:
                continue
            o = min(b, t1[e]) - max(a, tq[e])
            if o > bo:
                bo, best = o, e
        if best is not None and bo > 0.5 * (b - a):
            return ["excl", nm[best], db(best), t0[best] - tq[best], A[best].get("slots"), t1[best] - t0[best]]
        hold, ho, cnt = None, 0, 0
        for row in rows:
            for c in row:
                if t0[c] > b:
                    break
                if t1[c] < a:
                    continue
                o = min(b, t1[c]) - max(a, t0[c])
                if o <= 0:
                    continue
                cnt += 1
                if o > ho:
                    ho, hold = o, c
        if hold is None:
            return ["none"]
        return ["hold", cnt, nm[hold], db(hold), t1[hold] - t0[hold]]

    return behind, excl
