"""What the page draws when a run opens, computed when the bundle is written, so the page opens without the series at
full rate and the requests (megabytes in a long run): the series in about SAMPLES buckets of consecutive samples, each
the highest of its samples (the timeline at full zoom, the run's peaks and every "was it ever above" exact), and, for
the window the page opens on and for the whole run, the numbers the map, the ranked bottlenecks and the header compute
from the full series and the requests. Standard library only.

The numbers are the viewer's own (viewer/core.js: agg, vllmBreakdown, computeStats, reqStatsAll; reader.js: r3), worked
out the same way and in the same order. The viewer uses them only for those two windows; any other window, a zoom or a
view of samples or requests reads the full series and the requests.
"""

import math
from bisect import bisect_left

from .tools_overview import steady_window

SAMPLES = 2048
SCATTER, GANTT = 5000, 2000  # the Requests view's sample of the page window's requests: its dots, its rows
INT_NONE = -(2**31)


def _r3(v):  # reader.js: r3
    return None if v != v else math.floor(v * 1000 + 0.5) / 1000


def _idx(t, w0, w1):  # core.js: idxRange
    lo = bisect_left(t, w0)
    i1 = lo
    while i1 < len(t) and t[i1] <= w1:
        i1 += 1
    return lo, max(lo + 1, i1)


def _agg(a, i0, i1):  # core.js: agg, mean and max
    s, n, mx = 0, 0, -math.inf
    for i in range(i0, min(i1, len(a))):
        v = a[i]
        if v is None:
            continue
        s += v
        n += 1
        if v > mx:
            mx = v
    return [s / n, mx] if n else None


def _health(probes, t):  # core.js: prep, R.health on the sample grid
    if not probes or not t:
        return None
    h, n = [None] * len(t), len(t)
    for pr in probes:
        tp, lat = pr[0], pr[1]
        if lat is None:
            continue
        lo, hi = 0, n - 1
        while lo < hi:
            m = (lo + hi + 1) >> 1
            if t[m] <= tp:
                lo = m
            else:
                hi = m - 1
        k = lo + 1 if t[lo] < tp else lo
        while k < n and t[k] <= tp + max(lat, 0.5):
            h[k] = max(h[k] or 0, lat)
            k += 1
    k = 0
    while k < n and t[k] < probes[0][0]:
        h[k] = None
        k += 1
    return h


def _req_stats(rq, w0, w1, end):  # core.js: reqStatsAll
    def mk():
        return {"n": 0, "tok": 0, "fate": [0, 0, 0, 0], "fateTok": [0, 0, 0, 0], "lat": []}

    def add(o, r):
        o["n"] += 1
        o["tok"] += r[5] or 0
        f = r[7]
        while f is not None and len(o["fate"]) <= f:
            o["fate"].append(None)
            o["fateTok"].append(None)
        if f is not None:
            o["fate"][f] = (o["fate"][f] or 0) + 1
            o["fateTok"][f] = (o["fateTok"][f] or 0) + (r[5] or 0)
        if r[2] is not None:
            o["lat"].append(r[2] - r[0])

    al, by = mk(), {}
    for r in rq:
        done = r[2] if r[2] is not None else end
        if done < w0 or done > w1:
            continue
        add(al, r)
        if r[3] is not None:
            add(by.setdefault(r[3], mk()), r)
    for o in [al, *by.values()]:
        lat = sorted(o.pop("lat"))
        for k, p in (("p50", 0.5), ("p90", 0.9), ("p99", 0.99)):
            o[k] = lat[min(len(lat) - 1, math.floor(p * len(lat)))] if lat else None
    return {"all": al, "by": {str(k): v for k, v in by.items()}}


def _req_view(rq, w0, w1, end, server):
    """drill.js: paneRequests for the page's window, on a sample: every k-th request for the dots, every k-th in dispatch
    order for the rows (each at its row among all of them, `i`), with the axes' ranges over all of them."""
    reqs = [r for r in rq if w0 <= (r[2] if r[2] is not None else end) <= w1 and (server is None or r[3] == server) and r[2] is not None]
    mx = my = 1
    for r in reqs:
        mx, my = max(mx, r[5] or 0), max(my, r[2] - r[0])
    n = len(reqs)
    sc = reqs[:: -(-n // SCATTER)] if n > SCATTER else reqs
    rr = sorted(reqs, key=lambda r: r[0])
    g = max(1, -(-n // GANTT))

    def cols(rows):
        return {"t0": [r[0] for r in rows], "done": [r[2] for r in rows], "prompt": [r[4] for r in rows], "comp": [r[5] for r in rows], "fate": [r[7] for r in rows]}

    return {"n": n, "mx": mx, "my": my, "a": min(rr[0][0], w0) if rr else w0, "sc": cols(sc), "g": {**cols(rr[::g]), "i": list(range(0, n, g))}}


def page_overview(ser, req, spans, steps, probes, duration):
    """The `page_overview` extra. `ser`: the series columns by path (`t` first), as the bundle stores them; `req`: the
    request columns; `spans`: (lane, name, t0, t1). None without a series."""
    if not ser or not len(ser.get("t") or []):
        return None
    t = list(ser["t"])
    cols = {k: [_r3(v) for v in a] for k, a in ser.items() if k != "t"}
    n, step = len(t), max(1, -(-len(t) // SAMPLES))
    groups = range(0, n, step)
    coarse = {"t": [t[a] for a in groups]}
    for k, a in cols.items():
        coarse[k] = [max((v for v in a[g : g + step] if v is not None), default=None) for g in groups]
    # the vLLM engines (core.js: prep), the requests as the viewer holds them (reader.js), one engine's without a server
    vllms = sorted({int(k.split("/")[1]) for k in cols if k.startswith("vllm/") and k.split("/")[1].isdigit()}
                   | {int(s[0][5:]) for s in spans if s[0].startswith("vllm_") and s[0][5:].isdigit()})  # fmt: skip
    rq = []
    if req and len(req.get("t0") or []):
        nn = lambda v: None if v != v else v  # noqa: E731
        ii = lambda v: None if v == INT_NONE else v  # noqa: E731
        for i in range(len(req["t0"])):
            rq.append([req["t0"][i], nn(req["t_first"][i]), nn(req["t_done"][i]), ii(req["server"][i]), ii(req["prompt_tokens"][i]),
                       ii(req["completion_tokens"][i]), ii(req["version"][i]), ii(req["fate"][i])])  # fmt: skip
        if len(vllms) == 1:
            for r in rq:
                if r[3] is None:
                    r[3] = vllms[0]
    no_server = len(vllms) > 1 and all(r[3] is None for r in rq)
    # requests in flight at each bucket's time, by engine (core.js: stateAt)
    infl = {str(v): [0] * len(coarse["t"]) for v in vllms}
    infl_all = [0] * len(coarse["t"])
    ev = sorted([(r[0], 1, r[3]) for r in rq] + [(r[2], -1, r[3]) for r in rq if r[2] is not None], key=lambda e: e[0])
    cur, cur_all, j = {}, 0, 0
    for k, tk in enumerate(coarse["t"]):
        while j < len(ev) and ev[j][0] <= tk:
            _, d, s = ev[j]
            cur_all += d
            if s is not None:
                cur[s] = cur.get(s, 0) + d
            j += 1
        infl_all[k] = cur_all
        for v in vllms:
            infl[str(v)][k] = cur.get(v, 0)
    health = _health(probes, t)
    paused = {}
    for lane, name, a, b in spans:
        if name == "paused" and lane.startswith("vllm_"):
            paused.setdefault(lane, []).append((a, b))
    wins = []
    for w0, w1 in (steady_window(steps, duration), [0, duration]):
        i0, i1 = _idx(t, w0, w1)
        out = {"w": [w0, w1], "agg": {k: _agg(a, i0, i1) for k, a in cols.items()}, "health": _agg(health, i0, i1) if health else None}
        dt = t[1] - t[0] if n > 1 else 0.5
        idle = {}
        for v in vllms:  # core.js: vllmBreakdown, a sample at 0 running outside a pause
            run, ps, s = cols.get(f"vllm/{v}/running"), sorted(paused.get(f"vllm_{v}", [])), 0
            if run:
                p, reach = 0, -math.inf
                for k in range(i0, min(i1, len(run))):
                    while p < len(ps) and ps[p][0] <= t[k]:
                        reach = max(reach, ps[p][1])
                        p += 1
                    if run[k] == 0 and not reach >= t[k]:
                        s += dt
            idle[f"vllm_{v}"] = s
        out["idle"] = idle
        depth, empty = cols.get("queue/depth"), None
        if depth:
            z = m = 0
            for k in range(i0, min(i1, len(depth))):
                if depth[k] is None:
                    continue
                m += 1
                if not depth[k]:
                    z += 1
            empty = z / m if m else None
        out["empty"] = empty
        out["req"] = _req_stats(rq, w0, w1, duration)
        wins.append(out)
    w0, w1 = wins[0]["w"]
    reqv = {"all": _req_view(rq, w0, w1, duration, None), **{str(v): _req_view(rq, w0, w1, duration, v) for v in vllms}} if rq else None
    return {"samples": coarse, "t_end": t[-1], "n_req": len(rq), "no_server": no_server, "infl": infl, "infl_all": infl_all, "wins": wins, "reqv": reqv}
