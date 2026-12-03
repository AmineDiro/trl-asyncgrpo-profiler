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


def task_names(rollout):
    """{rollout id: {task index: name}} from the `tname` records: the names the user gave the asyncio tasks of a
    rollout (the last one, if a task was renamed). Rollouts whose tasks have no name are absent."""
    out = collections.defaultdict(dict)
    for r in rollout:
        if r["k"] == "tname" and r.get("ro") is not None and r.get("sub") is not None:
            out[r["ro"]][r["sub"]] = str(r["name"])
    return out


def _overlap(iv, others):
    """Seconds of (a, b) covered by the sorted, non-overlapping intervals `others`."""
    a, b = iv
    return sum(max(0.0, min(b, d) - max(a, c)) for c, d in others if d > a and c < b)


def build_task_waits(rollout, req_done, T0, END, ts):
    """
    Task waits: a task of a rollout parked on something that is not a call (a teammate's message, an event, a future).
    From the `twait` records: hand-written `tool_span(kind="wait")` spans (`src` span) and the stretches the task
    sampler saw a task parked at one place (`src` sampled, lengths in whole sampling periods).

    Returns (table, series, summary) or (None, None, None). The table lists the waits and, per site, their count,
    median, longest and share of task time. Task time is the sum over the tasks of every rollout of the rollout's
    wall time: four agents in a 60 s rollout are 240 task-seconds. `time` splits it into generating, parked,
    calls waiting for a limit, calls running, done (after the task's last activity) and other.
    """
    ro_recs = {r["id"]: r for r in rollout if r["k"] == "rollout" and r["t1"] >= T0 and r["t0"] <= END}
    recs = sorted((r for r in rollout if r["k"] == "twait" and r["t1"] >= T0 and r["t0"] <= END), key=lambda r: r["t0"])
    if not ro_recs:
        return None, None, None
    rel = lambda t: round(t - T0, 4)  # noqa: E731

    # a sampled wait that a hand-written span of the same task already describes is not counted a second time
    spans = collections.defaultdict(list)
    for r in recs:
        if r.get("src") == "span" and r.get("ro") is not None:
            spans[(r["ro"], r.get("sub"))].append((r["t0"], r["t1"]))
    merged = {}
    for k, ivs in spans.items():
        out = []
        for a, b in sorted(ivs):
            if out and a <= out[-1][1]:
                out[-1][1] = max(out[-1][1], b)
            else:
                out.append([a, b])
        merged[k] = out
    kept, covered_n = [], 0
    for r in recs:
        if r.get("src") != "span" and r.get("ro") is not None:
            mine = merged.get((r["ro"], r.get("sub")))
            if mine and _overlap((r["t0"], r["t1"]), mine) > 0.5 * (r["t1"] - r["t0"]):
                covered_n += 1
                continue
        kept.append(r)

    sites = sorted({r["site"] for r in kept})
    si = {n: i for i, n in enumerate(sites)}
    attrs, table = [], {k: [] for k in ("t0", "t1", "site", "ro", "g", "sub", "src", "attr")}
    for r in kept:
        table["t0"].append(rel(r["t0"]))
        table["t1"].append(rel(r["t1"]))
        table["site"].append(si[r["site"]])
        table["ro"].append(-1 if r.get("ro") is None else r["ro"])
        table["g"].append(-1 if r.get("g") is None else r["g"])
        table["sub"].append(-1 if r.get("sub") is None else r["sub"])
        table["src"].append(0 if r.get("src") == "span" else 1)
        a = r.get("a")
        if a:
            attrs.append(a)
            table["attr"].append(len(attrs))
        else:
            table["attr"].append(0)
    table["sites"], table["attrs"] = sites, attrs

    # ---- task time: per task of each rollout, what its seconds went to
    by_task = collections.defaultdict(lambda: {"req": [], "wait": [], "cwait": [], "crun": []})
    for rid, r in ro_recs.items():
        for i in r.get("reqs") or []:
            q = req_done.get(i)
            if q is not None:
                by_task[(rid, q.get("sub") or 0)]["req"].append((q["t0"], q["t1"]))
    for r in kept:
        key = (r.get("ro"), r.get("sub"))
        if key in by_task:
            by_task[key]["wait"].append((r["t0"], r["t1"]))
    for r in rollout:
        if r["k"] != "tool" or (r.get("a") or {}).get("nested") or (r.get("a") or {}).get("outer"):
            continue
        key = (r.get("ro"), r.get("sub") if r.get("sub") is not None else 0)
        if key in by_task:
            by_task[key]["cwait"].append((r["tq"], r["t0"]))
            by_task[key]["crun"].append((r["t0"], r["t1"]))
    tot = collections.Counter()
    names_of = task_names(rollout)
    per_name = collections.defaultdict(collections.Counter)  # task name -> its seconds per bucket, over all rollouts
    for (rid, sub), t in by_task.items():
        r = ro_recs[rid]
        wall = r["t1"] - r["t0"]
        clip = lambda ivs: sorted((max(a, r["t0"]), min(b, r["t1"])) for a, b in ivs if b > r["t0"] and a < r["t1"] and b > a)  # noqa: E731
        req, wait, cwait, crun = clip(t["req"]), clip(t["wait"]), clip(t["cwait"]), clip(t["crun"])
        # each second of the task goes to one bucket, in this order
        gen = covered(req)[0]
        g_run = covered(sorted(req + crun))[0]
        g_run_cw = covered(sorted(req + crun + cwait))[0]
        g_all = covered(sorted(req + crun + cwait + wait))[0]
        last = max([b for _, b in req + crun + cwait + wait], default=r["t0"])
        done = max(0.0, r["t1"] - last)
        tot["task_s"] += wall
        tot["generate"] += gen
        tot["call_run"] += g_run - gen
        tot["call_wait"] += g_run_cw - g_run
        tot["parked"] += g_all - g_run_cw
        tot["done"] += done
        tot["other"] += max(0.0, wall - g_all - done)
        name = names_of.get(rid, {}).get(sub)
        if name is not None:
            pn = per_name[name]
            pn["tasks"] += 1
            pn["task_s"] += wall
            pn["generate"] += gen
            pn["call_run"] += g_run - gen
            pn["call_wait"] += g_run_cw - g_run
            pn["parked"] += g_all - g_run_cw
            pn["done"] += done
            pn["other"] += max(0.0, wall - g_all - done)
    task_s = tot["task_s"]

    rows = []
    groups = collections.defaultdict(list)
    own_names = collections.defaultdict(set)
    for r in kept:
        key = (r["site"], r.get("src") == "span", r.get("sub") is None)
        groups[key].append(r["t1"] - r["t0"])
        if r.get("tn"):
            own_names[key].add(r["tn"])
    for (site, span, own), d in groups.items():
        # `own`: the wait of a task that made no request and no call, which is the rollout's own task waiting for the
        # tasks it started; it is listed and is in no share
        tn = own_names.get((site, span, own))
        rows.append({"site": site, "src": "span" if span else "sampled", "own_task": own, "task_name": next(iter(tn)) if tn and len(tn) == 1 else None,
                     "count": len(d), "total_task_s": round(sum(d), 1),
                     "share": None if own or not task_s else round(sum(d) / task_s, 4), "p50_s": _q(d, 0.5), "p90_s": _q(d, 0.9),
                     "max_s": round(max(d), 3)})  # fmt: skip
    rows.sort(key=lambda g: -g["total_task_s"])
    table["rows"] = rows[:40]
    time = {k: round(tot[k] / task_s, 4) for k in ("generate", "parked", "call_wait", "call_run", "done", "other")} if task_s else None
    table["task_s"], table["tasks"], table["time"] = round(task_s, 1), len(by_task), time
    table["covered_sampled"] = covered_n
    # the same split per task name (an agent's role, when the user named the tasks), largest first; at most 12 names
    table["by_name"] = [
        {"name": n, "tasks": int(c["tasks"]), **{k: round(c[k] / c["task_s"], 4) for k in ("generate", "parked", "call_wait", "call_run", "done", "other")}}
        for n, c in sorted(per_name.items(), key=lambda kv: -kv[1]["task_s"])[:12] if c["task_s"]
    ] or None  # fmt: skip

    series = None
    counted = [r for r in kept if r.get("sub") is not None]
    if counted and ts:
        ev = sorted([(r["t0"], 1) for r in counted] + [(r["t1"], -1) for r in counted])
        t, acc, run = [e[0] for e in ev], [], 0
        for _, w in ev:
            run += w
            acc.append(run)
        first, last = counted[0]["t0"], max(r["t1"] for r in counted)
        series = []
        for x in ts:
            i = bisect.bisect_right(t, x) - 1
            series.append((acc[i] if i >= 0 else 0) if first - 1 <= x <= last + 1 else None)
    summ = {"tasks": len(by_task), "task_s": round(task_s, 1), "time": time, "waits": len(kept), "sites": rows[:8]}
    return (table if kept or task_s else None), series, summ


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
    # a sandbox's host calls are kept past END, as its rollout, its phases and its inside records are
    recs = sorted((r for r in rollout if r["k"] == "tool" and r["t1"] >= T0 and (r["tq"] <= END or (r.get("a") or {}).get("src") == "sandbox")),
                  key=lambda r: r["tq"])  # fmt: skip
    ro_recs = [r for r in rollout if r["k"] == "rollout" and r["t1"] >= T0 and r["t0"] <= END]
    # A limit exists only when the user declared one (set_tool_limit) or the capture found one that calls went
    # through (a semaphore's value, an executor's max_workers). Nothing is inferred from how many calls ran at once.
    limits = {r["pool"]: r["n"] for r in rollout if r["k"] == "tool_limit"}
    limits_auto = sorted({r["pool"] for r in rollout if r["k"] == "tool_limit" and r.get("auto")})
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
    tools["limits_auto"] = limits_auto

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
    rollouts = {k: [] for k in ("id", "g", "t0", "t1", "gen_s", "req_s", "n_req", "n_tools", "wait_s", "run_s", "ok", "gen", "gen_sub", "gen_tok", "gen_st", "names",
                                "pre_s", "between_s", "post_s")}
    per_name = {n: {"wait": [], "run": [], "fail": 0} for n in names}
    for r in tot:
        w, x = wait_run(r)
        per_name[r["name"]]["wait"].append(w)
        per_name[r["name"]]["run"].append(x)
        per_name[r["name"]]["fail"] += 0 if r["ok"] else 1
    ro_split = []  # per rollout: {name: [wait, run]}
    names_of = task_names(rollout)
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
        # each turn's prompt and completion tokens as flat [p, c, ...], and its HTTP status (None where not recorded)
        rollouts["gen_tok"].append([req_done[i].get(k) for i in r.get("reqs") or [] if i in req_done for k in ("p", "c")])
        rollouts["gen_st"].append([req_done[i].get("st") for i in r.get("reqs") or [] if i in req_done])
        # {task index: name} for the tasks the user named (asyncio task names), None when none has one
        rollouts["names"].append({str(k): v for k, v in sorted(names_of[r["id"]].items())} if r["id"] in names_of else None)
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
