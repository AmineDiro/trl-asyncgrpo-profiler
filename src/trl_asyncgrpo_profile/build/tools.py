"""Tool calls and rollouts, from the `tool` / `rollout` / `tool_limit` records of the rollout log."""

import bisect
import collections


def _q(v, q):
    v = sorted(v)
    return round(v[min(len(v) - 1, int(q * len(v)))], 3) if v else None


def covered(turns):
    """(seconds covered by at least one of the intervals, seconds between them) for (t0, t1) pairs sorted by start.
    A rollout that runs several requests at once (a team of agents) has overlapping turns: summing their durations
    would count the same second once per request in flight."""
    busy, gaps, end = 0.0, 0.0, None
    for a, b in turns:
        if end is None or a >= end:
            gaps += 0.0 if end is None else a - end
            busy += b - a
            end = b
        elif b > end:
            busy += b - end
            end = b
    return busy, gaps


def build_waits(rollout, T0, END):
    """Waits on asyncio locks, semaphores, conditions and queues inside rollouts, grouped by what was waited on."""
    recs = [r for r in rollout if r["k"] == "wait" and r["t1"] >= T0 and r["t0"] <= END]
    if not recs:
        return None
    by = collections.defaultdict(list)
    for r in recs:
        by[(r["what"], r.get("site") or "?", r.get("n"))].append(r)
    groups = []
    for (what, site, n), rs in by.items():
        d = [r["t1"] - r["t0"] for r in rs]
        groups.append({"what": what, "site": site, "permits": n, "count": len(rs), "total_s": round(sum(d), 2), "p50_s": _q(d, 0.5),
                       "p90_s": _q(d, 0.9), "max_s": round(max(d), 3), "max_waiters": max((r.get("waiters") or 0) for r in rs)})  # fmt: skip
    groups.sort(key=lambda g: -g["total_s"])
    return {"groups": groups[:40], "count": len(recs), "total_s": round(sum(r["t1"] - r["t0"] for r in recs), 1)}


def build_task_samples(rollout, T0, END):
    """What the tasks of running rollouts were doing, from the `tasks` records (one sample per second): per place, its
    share of all sampled task states and the mean number of tasks there. None when the sampler did not run."""
    recs = [r for r in rollout if r["k"] == "tasks" and T0 <= r["t"] <= END]
    if not recs:
        return None
    tot = collections.Counter()
    for r in recs:
        tot.update(r["by"])
    n = sum(tot.values())
    rows = [{"where": w, "share": round(c / n, 4), "mean_tasks": round(c / len(recs), 2)} for w, c in tot.most_common(20)]
    return {"samples": len(recs), "mean_tasks": round(n / len(recs), 1), "rows": rows}


def build_http_errors(rollout, T0, END):
    """Failed HTTP attempts the rollout loop retried: [t, error index, label index] rows, or None when none recorded."""
    recs = sorted((r for r in rollout if r["k"] == "http_err" and T0 <= r["t"] <= END), key=lambda r: r["t"])
    if not recs:
        return None, None
    errs = sorted({r["err"] for r in recs})
    labels = sorted({str(r.get("label")) for r in recs})
    rows = [[round(r["t"] - T0, 3), errs.index(r["err"]), labels.index(str(r.get("label")))] for r in recs]
    by = collections.Counter(f'{r["err"]} ({r.get("label")})' for r in recs)
    return {"errors": errs, "labels": labels, "rows": rows}, {"count": len(recs), "by_kind": dict(by)}


def build_tools(rollout, req_done, T0, END, ts):
    """
    rollout: records of rollout.jsonl. req_done: request id -> its `req` record. ts: absolute sample times of the series.
    Returns (tools, rollouts, series, summary); tools is None when no tool record exists.
    """
    recs = sorted((r for r in rollout if r["k"] == "tool" and r["t1"] >= T0 and r["tq"] <= END), key=lambda r: r["tq"])
    ro_recs = [r for r in rollout if r["k"] == "rollout" and r["t1"] >= T0 and r["t0"] <= END]
    limits = {r["pool"]: r["n"] for r in rollout if r["k"] == "tool_limit"}
    if not recs and not ro_recs:
        return None, None, None, None
    rel = lambda t: round(t - T0, 4)  # noqa: E731
    rel6 = lambda t: round(t - T0, 6)  # noqa: E731  (a tool that is a plain function call runs for microseconds)

    # A record marked `nested` (made automatically inside a wrapped call) or `outer` (a wrapper whose call a manual
    # span describes) is listed with the calls but its time is already in another record: it adds to no total.
    # A wrapper's `inner_wait_s` is the part of its time the records inside spent waiting.
    def counted(r):
        a = r.get("a") or {}
        return not (a.get("nested") or a.get("outer"))

    def wait_run(r):
        run = r["t1"] - r["t0"]
        shift = min(run, max(0.0, float((r.get("a") or {}).get("inner_wait_s") or 0.0)))
        return r["t0"] - r["tq"] + shift, run - shift

    tot = [r for r in recs if counted(r)]

    names = sorted({r["name"] for r in recs})
    ni = {n: i for i, n in enumerate(names)}
    attrs, tools = [], {k: [] for k in ("tq", "t0", "t1", "name", "ok", "ro", "g", "turn", "sub", "attr")}
    for r in recs:
        tools["tq"].append(rel6(r["tq"]))
        tools["t0"].append(rel6(r["t0"]))
        tools["t1"].append(rel6(r["t1"]))
        tools["name"].append(ni[r["name"]])
        tools["ok"].append(1 if r["ok"] else 0)
        tools["ro"].append(-1 if r.get("ro") is None else r["ro"])
        tools["g"].append(-1 if r.get("g") is None else r["g"])
        tools["turn"].append(-1 if r.get("turn") is None else r["turn"])
        tools["sub"].append(-1 if r.get("sub") is None else r["sub"])
        a = r.get("a")
        if a:
            attrs.append(a)
            tools["attr"].append(len(attrs))
        else:
            tools["attr"].append(0)
    tools["names"] = names
    tools["attrs"] = attrs
    tools["limits"] = limits

    # how many calls wait and run at each series sample, and how many pool slots the running ones hold
    def count_at(starts, ends, weights=None):
        ev = sorted([(s, w) for s, w in zip(starts, weights or [1] * len(starts))] + [(e, -w) for e, w in zip(ends, weights or [1] * len(ends))])
        t = [e[0] for e in ev]
        acc, run = [], 0
        for _, w in ev:
            run += w
            acc.append(run)
        out = []
        for x in ts:
            i = bisect.bisect_right(t, x) - 1
            out.append(acc[i] if i >= 0 else 0)
        return out

    series = None
    if recs and ts:
        slots = [int((r.get("a") or {}).get("slots") or 1) for r in tot]
        series = {
            "waiting": count_at([r["tq"] for r in tot], [r["t0"] for r in tot]),
            "running": count_at([r["t0"] for r in tot], [r["t1"] for r in tot]),
            "slots_held": count_at([r["t0"] for r in tot], [r["t1"] for r in tot], slots),
        }
        last = max(r["t1"] for r in recs)
        first = min(r["tq"] for r in recs)
        for k in series:  # outside the span of the records nothing is known
            series[k] = [v if first - 1 <= t <= last + 1 else None for v, t in zip(series[k], ts)]

    # per rollout: where its wall time went
    by_ro = collections.defaultdict(list)
    for r in tot:
        if r.get("ro") is not None:
            by_ro[r["ro"]].append(r)
    rollouts = {k: [] for k in ("id", "g", "t0", "t1", "gen_s", "req_s", "n_req", "n_tools", "wait_s", "run_s", "ok", "gen", "gen_sub",
                                "pre_s", "between_s", "post_s")}
    per_name = {n: {"wait": [], "run": [], "fail": 0} for n in names}
    for r in tot:
        w, x = wait_run(r)
        per_name[r["name"]]["wait"].append(w)
        per_name[r["name"]]["run"].append(x)
        per_name[r["name"]]["fail"] += 0 if r["ok"] else 1
    ro_split = []  # per rollout: {name: [wait, run]}
    for r in sorted(ro_recs, key=lambda r: r["t0"]):
        # gen: wall time with at least one request in flight; req: request seconds (larger when requests overlap)
        turns = sorted((req_done[i]["t0"], req_done[i]["t1"]) for i in r.get("reqs") or [] if i in req_done)
        gen, between = covered(turns)
        req = sum(b - a for a, b in turns)
        calls = by_ro.get(r["id"], [])
        split = collections.defaultdict(lambda: [0.0, 0.0])  # per tool: call seconds waiting and running
        running, waiting = [], []
        for c in calls:
            w, x = wait_run(c)
            split[c["name"]][0] += w
            split[c["name"]][1] += x
            running.append((c["t1"] - x, c["t1"]))
            waiting.append((c["tq"], c["tq"] + w))
        # Every second of the rollout goes to one bucket: generating when a request is in flight, else running a tool
        # when a call runs, else waiting when a call waits. For a rollout that does one thing at a time these are the
        # sums of its requests and calls; for one that runs several at once (a team of agents) they still add up to
        # its wall time at most.
        gen_run = covered(sorted(turns + running))[0]
        run_wall = gen_run - gen
        wait_wall = covered(sorted(turns + running + waiting))[0] - gen_run
        rollouts["id"].append(r["id"])
        rollouts["g"].append(r.get("g", -1))
        rollouts["t0"].append(rel(r["t0"]))
        rollouts["t1"].append(rel(r["t1"]))
        rollouts["gen_s"].append(round(gen, 3))
        rollouts["req_s"].append(round(req, 3))
        rollouts["n_req"].append(len(r.get("reqs") or []))
        rollouts["n_tools"].append(len(calls))
        rollouts["wait_s"].append(round(max(0.0, wait_wall), 3))
        rollouts["run_s"].append(round(max(0.0, run_wall), 3))
        rollouts["ok"].append(1 if r.get("ok", True) else 0)
        # gaps around the generation requests: before the first, between consecutive ones, after the last
        if turns:
            pre = max(0.0, turns[0][0] - r["t0"])
            post = max(0.0, r["t1"] - max(t[1] for t in turns))
        else:
            pre, post = max(0.0, r["t1"] - r["t0"]), 0.0
        rollouts["pre_s"].append(round(pre, 3))
        rollouts["between_s"].append(round(between, 3))
        rollouts["post_s"].append(round(post, 3))
        # its generation turns, as flat [t0, t1, t0, t1, ...]
        rollouts["gen"].append([rel(x) for i in r.get("reqs") or [] if i in req_done for x in (req_done[i]["t0"], req_done[i]["t1"])])
        # which of the rollout's tasks made each turn (see capture/tools.py `subs`); all 0 for a single-task rollout
        rollouts["gen_sub"].append([req_done[i].get("sub") or 0 for i in r.get("reqs") or [] if i in req_done])
        ro_split.append({ni[n]: [round(v[0], 3), round(v[1], 3)] for n, v in split.items()})
    rollouts["split"] = ro_split

    wall = sum(b - a for a, b in zip(rollouts["t0"], rollouts["t1"]))
    summ = {"calls": len(tot), "rollouts": len(ro_recs), "limits": limits}
    if ro_recs:
        gen, wait, run = sum(rollouts["gen_s"]), sum(rollouts["wait_s"]), sum(rollouts["run_s"])
        summ["calls_per_rollout"] = round(sum(rollouts["n_tools"]) / len(ro_recs), 2)
        # known for any loop, with or without tool records
        summ["rollout_phases"] = {
            "generate": round(gen / wall, 4) if wall else None,
            "before_first_turn": round(sum(rollouts["pre_s"]) / wall, 4) if wall else None,
            "between_turns": round(sum(rollouts["between_s"]) / wall, 4) if wall else None,
            "after_last_turn": round(sum(rollouts["post_s"]) / wall, 4) if wall else None,
        }
        summ["rollout_wall_s_mean"] = round(wall / len(ro_recs), 2)
        # requests in flight per rollout while it generates: 1 for a single-agent loop, about N for a team of N
        summ["requests_in_flight"] = round(sum(rollouts["req_s"]) / gen, 2) if gen else None
        summ["tasks_per_rollout"] = round(sum(len(set(x)) or 1 for x in rollouts["gen_sub"]) / len(ro_recs), 2)
        summ["rollout_time_share"] = {
            "generate": round(gen / wall, 4) if wall else None,
            "tool_wait": round(wait / wall, 4) if wall else None,
            "tool_run": round(run / wall, 4) if wall else None,
            "other": round(max(0.0, wall - gen - wait - run) / wall, 4) if wall else None,
        }
        by = collections.defaultdict(lambda: [0.0, 0.0])
        for sp in ro_split:
            for i, (w, x) in sp.items():
                by[names[i]][0] += w
                by[names[i]][1] += x
        summ["rollout_time_share_by_tool"] = {n: {"wait": round(v[0] / wall, 4), "run": round(v[1] / wall, 4)} for n, v in by.items()} if wall else {}
    summ["by_tool"] = {
        n: {"calls": len(v["run"]), "failed": v["fail"], "wait_p50_s": _q(v["wait"], 0.5), "wait_p90_s": _q(v["wait"], 0.9),
            "wait_max_s": round(max(v["wait"]), 3), "run_p50_s": _q(v["run"], 0.5), "run_p90_s": _q(v["run"], 0.9),
            "run_max_s": round(max(v["run"]), 3), "wait_total_s": round(sum(v["wait"]), 1), "run_total_s": round(sum(v["run"]), 1)}
        for n, v in per_name.items() if v["run"]
    }  # fmt: skip
    keep = lambda r, keys: {k: v for k, v in (r.get("a") or {}).items() if k in keys}  # noqa: E731
    split = [(r, *wait_run(r)) for r in tot]
    summ["worst_waits"] = [{"name": r["name"], "t": rel(r["tq"]), "wait_s": round(w, 2), "run_s": round(x, 2), **keep(r, ("db", "outcome", "slots"))}
                           for r, w, x in sorted(split, key=lambda s: -s[1])[:8]]  # fmt: skip
    summ["slowest_runs"] = [{"name": r["name"], "t": rel(r["t0"]), "run_s": round(x, 2), "wait_s": round(w, 2), **keep(r, ("db", "outcome", "slots", "fp"))}
                            for r, w, x in sorted(split, key=lambda s: -s[2])[:8]]  # fmt: skip
    return (tools if recs else None), rollouts, series, summ
