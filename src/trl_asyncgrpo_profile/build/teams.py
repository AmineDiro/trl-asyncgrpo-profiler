"""
`extra/teams.json`: the team view of the `async_grpo_teams` example (capture/teams.py). One row per team (TRL
rollout), each agent's time cut into states, the rounds and who held each barrier, the board's own costs, the
Podman exec overhead, CPU per process / thread class / box, and the rollout worker's stacks per second. The bundle
holds it as a small index plus the per-call detail in chunks of whole teams (`split_teams`), so the viewer opens a run
of any size at once and loads a team's calls when the team is opened.

Every agent's time in its team is cut in time order into one state per instant:

- `model`: a model call in flight (the rollout's vLLM request); `tokenize` and `tok_queue`: rendering the chat
  template on the tokenize thread, and waiting for that thread.
- `exec_start`: `podman exec` before the command's bash started (the box's BASH_ENV stamp); `bash`, `file`
  (`read_file`/`write_file`), `board` (a `legion-tool` call) for the rest of the call. A board call is cut further,
  from the script's own timing: `board_lock` (waiting for the board's fcntl lock), `board_io` (reading and writing
  the board file), `board_poll` (`wait` sleeping between polls), `exec_end` (after the script exited until the host
  call returned); the order inside one call is drawn, not measured (only the sums are).
- `team_wait`: the agent's round is over and a teammate's is not (the round's barrier).
- `start`, `grade`, `stop`: the box's start (with the board CLI install), the verifier, the box's removal.
- `other`: none of these: the agent's own code on the event loop (parsing, bookkeeping), the event loop being busy
  with other work, a thread-pool queue.
"""

import bisect
import collections
import concurrent.futures
import json
import os
import re

from .util import jl, quantile


KINDS = ["model", "tokenize", "tok_queue", "exec_start", "bash", "file", "board", "board_lock", "board_io", "board_poll",
         "exec_end", "team_wait", "start", "grade", "stop", "other"]  # fmt: skip
K = {k: i for i, k in enumerate(KINDS)}
# the thread function each tracked exec ran under (the example's names), to the state it is
EXEC_KIND = {"board_exec": "board", "file_exec": "file", "sandbox_exec": "bash", "sandbox_grade": "grade", "Container.start": "start",
             "Container.stop": "stop"}  # fmt: skip
# a stack whose innermost frame is one of these is a thread waiting, not running
_IDLE_LEAF = re.compile(r"^(select|poll|epoll|wait|_wait|_try_wait|sleep|acquire|_wait_for_tstate_lock|recv|recv_into|readinto|accept|"
                        r"get|_communicate|run_forever|_run_once|join|park|futex)\b")  # fmt: skip


def _r(x, n=3):
    return None if x is None else round(x, n)


def _q(v):
    return {"n": len(v), "p50": quantile(v, 0.5), "p90": quantile(v, 0.9), "max": _r(max(v)) if v else None, "sum": _r(sum(v), 2)}


def _exec_kind(rec):
    tool = ((rec.get("a") or {}).get("tool") or "").rsplit(".", 2)
    tail = ".".join(tool[-2:]) if len(tool) >= 2 and tool[-2][:1].isupper() else tool[-1]
    if rec["name"] == "start":
        return "start"
    if rec["name"] == "stop":
        return "stop"
    return EXEC_KIND.get(tail, "bash")


def build_teams(raw, rollout, done, T0, END, ts, proc_series):
    rounds = [r for r in rollout if r["k"] == "tround"]
    if not rounds:
        return None
    rel = lambda t: None if t is None else t - T0  # noqa: E731
    ros = {r["id"]: r for r in rollout if r["k"] == "rollout"}
    names = collections.defaultdict(dict)
    for r in rollout:
        if r["k"] == "tname":
            names[r["ro"]][r["sub"]] = r["name"]
    by_ro = collections.defaultdict(lambda: collections.defaultdict(list))
    for r in rollout:
        k = r["k"]
        if k in ("tround", "tboard", "tsh", "tteam", "tcmd") or (k == "tool" and r.get("ro") is not None):
            by_ro[r.get("ro")][k].append(r)
    tok_name = lambda n: "apply_chat_template" in n  # noqa: E731

    seg = {c: [] for c in ("team", "sub", "t0", "t1", "kind", "ref")}
    calls = {c: [] for c in ("team", "sub", "t0", "t1", "p", "c", "st", "open")}
    # model calls per (rollout, agent). A finished rollout lists its calls (`reqs`); a rollout still running when the
    # capture ended has no record yet, so its calls come from the request records: their `ro`, or for captures made
    # before requests carried it, the chat-template render (a `tool` record with `ro` and `sub`) that ended last in the
    # half second before the call started, since an agent renders its prompt right before each call
    t_cap = max((r.get("t1") or r.get("t0") or 0 for r in rollout if r["k"] in ("req", "req0", "tround", "tool")), default=0)
    claimed = {rid for r in ros.values() for rid in r.get("reqs") or ()}
    started = {r["id"]: r for r in rollout if r["k"] == "req0"}
    open_ros = {ro for ro in by_ro if ro is not None and ro not in ros and by_ro[ro]["tround"]}
    open_calls = collections.defaultdict(list)  # ro -> [req, with t1 None when it never finished]
    tok_recs = sorted((r for o in open_ros for r in by_ro[o]["tool"] if (r.get("a") or {}).get("src") == "thread"
                       and "apply_chat_template" in r["name"] and r.get("sub") is not None), key=lambda r: r["t1"])  # fmt: skip
    tok_t1 = [r["t1"] for r in tok_recs]
    for rid in sorted(set(started) | set(done)):
        if rid in claimed:
            continue
        q = {**started.get(rid, {}), **done.get(rid, {})}
        ro, sub = q.get("ro"), q.get("sub")
        if ro is None:  # only when one open rollout's agent rendered a prompt then; else it stays unattributed
            j, cand = bisect.bisect_right(tok_t1, q["t0"]) - 1, set()
            while j >= 0 and tok_t1[j] >= q["t0"] - 0.5:
                tr = tok_recs[j]
                if sub is None or tr["sub"] == sub:
                    cand.add((tr["ro"], tr["sub"]))
                j -= 1
            if len(cand) == 1:
                ro, sub = cand.pop()
        if ro in open_ros and sub is not None:
            open_calls[ro].append(q)
    hold_split, hold_to = collections.Counter(), [0.0]  # what the agents that held the barriers did in their rounds
    toks = {c: [] for c in ("team", "sub", "tq", "t0", "t1")}
    execs = {c: [] for c in ("team", "sub", "t0", "t1", "kind", "name", "rc", "ok", "sh", "rt_err", "board", "infl", "txt", "to")}
    cmds = {c: [] for c in ("cmd", "head", "tail", "n_out")}  # AGPROF_SANDBOX_ARGS=1: each exec's command and output
    board = {c: [] for c in ("team", "sub", "cmd", "args", "ps", "t0", "t1", "lw", "ln", "lwx", "lh", "rs", "rb", "ws", "wb", "ss", "sn", "n", "rc", "err", "x")}
    teams = []
    all_execs = []  # (t0, t1) of every exec, for the execs in flight when one starts
    for ro in sorted(by_ro, key=lambda x: (ros.get(x) or {}).get("t0", 0) if x is not None else 0):
        recs = by_ro[ro]
        if ro is None or not recs["tround"]:
            continue
        for r in recs["tool"]:
            if (r.get("a") or {}).get("src") == "sandbox":
                all_execs.append((r["t0"], r["t1"]))
    all_execs.sort()
    ex_t0 = [a for a, _ in all_execs]
    ex_t1 = sorted(b for _, b in all_execs)


    def in_flight(t):
        return bisect.bisect_right(ex_t0, t) - bisect.bisect_right(ex_t1, t)

    def ro_start(x):
        return (ros.get(x) or {}).get("t0") or min([r["t0"] for r in by_ro[x]["tool"] + by_ro[x]["tround"]] or [0])

    for ro in sorted((x for x in by_ro if x is not None), key=ro_start):
        recs = by_ro[ro]
        if not recs["tround"] and not recs["tteam"]:
            continue
        rr = ros.get(ro) or {}
        team = len(teams)
        tt = (recs["tteam"] or [{}])[-1]
        # the agents: those with rounds, board calls or a name (`actor`); the rollout's other tasks are not agents
        subs = sorted({r["sub"] for r in recs["tround"]} | {v for v in (tt.get("names") or {}).values() if v is not None} | set(names[ro]))
        nm = {s: names[ro].get(s) or f"agent {s}" for s in subs}
        t_start = rr.get("t0") or min(r["t0"] for r in recs["tool"] or recs["tround"])
        # a team still running at the end of the capture ends there
        t_end = rr.get("t1") or (t_cap if ro in open_ros else max([r["t1"] for r in recs["tool"] or recs["tround"]] + [tt.get("t") or 0]))
        # rounds: per round index, each agent's (t0, t1), the barrier and who held it
        R = collections.defaultdict(dict)
        for r in recs["tround"]:
            R[r["r"]][r["sub"]] = (r["t0"], r["t1"])
        rounds_out = []
        for i in sorted(R):
            per = R[i]
            t0 = min(a for a, _ in per.values())
            bar = max(b for _, b in per.values())
            crit = max(per, key=lambda s: per[s][1])
            ends = sorted(b for _, b in per.values())
            second = ends[-2] if len(ends) > 1 else ends[-1]
            # a team still running at the end: a round some agents never finished is held by one of them up to the end
            running = [x for x in subs if x not in per] if ro in open_ros else []
            if running:
                bar, crit, second = t_end, running[0], t_end
            rounds_out.append({"r": i, "t0": t0, "t1": bar, "crit": crit, "second": second, "per": per, "open": bool(running)})
        # each agent's records
        per_agent = collections.defaultdict(list)  # sub -> [(t0, t1, kind, ref)]
        for q in [done.get(rid) for rid in rr.get("reqs") or ()] + open_calls.get(ro, []):
            if q is None or (q.get("t1") is None and ro not in open_ros):
                continue
            s = q.get("sub")
            ci = len(calls["t0"])
            q1 = q.get("t1") if q.get("t1") is not None else t_end
            for c, v in (("team", team), ("sub", s), ("t0", _r(rel(q["t0"]))), ("t1", _r(rel(q1))), ("p", q.get("p")), ("c", q.get("c")), ("st", q.get("st")), ("open", q.get("t1") is None)):
                calls[c].append(v)
            per_agent[s].append((q["t0"], q1, "model", ci))
        sh = collections.defaultdict(list)
        for r in recs["tsh"]:
            sh[r["sub"]].append(r["t"])
        for v in sh.values():
            v.sort()
        texts = {(r.get("sub"), round(r["t0"], 3)): r for r in recs["tcmd"]}
        boards = collections.defaultdict(list)
        for b in recs["tboard"]:
            boards[b["sub"]].append(b)
        for v in boards.values():
            v.sort(key=lambda b: b["t0"])
        for r in recs["tool"]:
            a = r.get("a") or {}
            s = r.get("sub")
            if a.get("src") == "thread" and tok_name(r["name"]):
                ti = len(toks["t0"])
                for c, v in (("team", team), ("sub", s), ("tq", _r(rel(r["tq"]))), ("t0", _r(rel(r["t0"]))), ("t1", _r(rel(r["t1"])))):
                    toks[c].append(v)
                if r["t0"] - r["tq"] > 0.0005:
                    per_agent[s].append((r["tq"], r["t0"], "tok_queue", ti))
                per_agent[s].append((r["t0"], r["t1"], "tokenize", ti))
                continue
            if a.get("src") != "sandbox":
                continue
            kind = _exec_kind(r)
            xi = len(execs["t0"])
            st = None
            if kind in ("bash", "file", "board", "grade"):  # the first bash start stamp inside the exec
                v = sh.get(s, ())
                j = bisect.bisect_left(v, r["t0"])
                st = v[j] if j < len(v) and v[j] <= r["t1"] else None
            bi = None
            if kind in ("board", "bash"):  # a board CLI call that ran inside this exec makes it a board call
                bi = next((b for b in boards.get(s, ()) if r["t0"] - 0.02 <= (b.get("ps") or b["t0"]) and b["t1"] <= r["t1"] + 0.02 and "_x" not in b), None)
                if bi is not None:
                    bi["_x"], kind = xi, "board"
            for c, v in (("team", team), ("sub", s), ("t0", _r(rel(r["t0"]))), ("t1", _r(rel(r["t1"]))), ("kind", kind), ("name", r["name"]),
                         ("rc", a.get("rc")), ("ok", r.get("ok")), ("sh", _r(st - r["t0"], 4) if st is not None else None),
                         ("rt_err", a.get("rt_err")), ("board", None), ("infl", in_flight(r["t0"])), ("txt", None), ("to", a.get("rc") in (124, 137))):  # fmt: skip
                execs[c].append(v)
            tx = texts.get((s, round(r["t0"], 3)))
            if tx is not None:
                execs["txt"][xi] = len(cmds["cmd"])
                for c in cmds:
                    cmds[c].append(tx.get(c))
            if bi is not None:
                bidx = len(board["t0"])
                execs["board"][xi] = bidx
                bi["_b"] = bidx
                for c in board:
                    if c == "team":
                        board[c].append(team)
                    elif c == "x":
                        board[c].append(xi)
                    elif c in ("ps", "t0", "t1"):
                        board[c].append(_r(rel(bi.get(c)), 4))
                    else:
                        board[c].append(bi.get(c))
            if kind == "board" and bi is not None:
                # podman exec + bash + python start, then the script's own time cut by what it measured, then the exit
                b0 = st if st is not None else r["t0"]  # the command's bash started (podman exec before it)
                parts = [(r["t0"], b0, "exec_start"), (b0, max(b0, bi["t0"]), "board")]  # then bash and python start
                cur = max(b0, bi["t0"])
                for k_, dur in (("board_lock", bi.get("lw") or 0), ("board_io", (bi.get("rs") or 0) + (bi.get("ws") or 0)), ("board_poll", bi.get("ss") or 0)):
                    if dur > 0:
                        parts.append((cur, min(cur + dur, bi["t1"]), k_))
                        cur = min(cur + dur, bi["t1"])
                if cur < bi["t1"]:
                    parts.append((cur, bi["t1"], "board"))
                if bi["t1"] < r["t1"]:
                    parts.append((bi["t1"], r["t1"], "exec_end"))
                for a0, a1, k_ in parts:
                    if a1 > a0:
                        per_agent[s].append((a0, a1, k_, xi))
            elif st is not None and kind in ("bash", "file", "board"):
                per_agent[s].append((r["t0"], st, "exec_start", xi))
                per_agent[s].append((st, r["t1"], kind, xi))
            else:
                per_agent[s].append((r["t0"], r["t1"], kind, xi))
        # board calls no exec claimed (none expected): kept, with no exec
        for b in recs["tboard"]:
            if "_b" not in b:
                bidx = len(board["t0"])
                for c in board:
                    board[c].append(team if c == "team" else None if c == "x" else _r(rel(b.get(c)), 4) if c in ("ps", "t0", "t1") else b.get(c))
        # each agent's timeline: records in time order, clipped so none overlaps, `team_wait` after its round ends until
        # the barrier, `other` in every gap of its team's span
        agents_out, split, crit_split, tail_split = [], {}, collections.Counter(), collections.Counter()
        for s in subs:
            ivs = sorted(per_agent.get(s, ()))
            for rd in rounds_out:
                if s in rd["per"] and rd["t1"] > rd["per"][s][1]:
                    ivs.append((rd["per"][s][1], rd["t1"], "team_wait", rd["r"]))
            ivs.sort(key=lambda x: (x[0], K[x[2]]))
            out, cur = [], t_start
            for a0, a1, k_, ref in ivs:
                a0, a1 = max(a0, cur), min(a1, t_end)
                if a1 <= a0:
                    continue
                if a0 > cur + 1e-4:
                    out.append((cur, a0, "other", None))
                out.append((a0, a1, k_, ref))
                cur = a1
            if t_end > cur + 1e-4:
                out.append((cur, t_end, "other", None))
            sp = collections.Counter()
            for a0, a1, k_, ref in out:
                seg["team"].append(team)
                seg["sub"].append(s)
                seg["t0"].append(_r(rel(a0), 4))
                seg["t1"].append(_r(rel(a1), 4))
                seg["kind"].append(K[k_])
                seg["ref"].append(ref)
                sp[k_] += a1 - a0
            split[s] = {k: _r(v, 2) for k, v in sp.items()}
            for rd in rounds_out:
                if rd["crit"] != s:
                    continue
                rs, rt = collections.Counter(), collections.Counter()  # this round's split and tail
                for a0, a1, k_, _ in out:
                    o = min(a1, rd["t1"]) - max(a0, rd["t0"])
                    if o > 0:
                        crit_split[k_] += o
                        rs[k_] += o
                        if k_ not in ("model", "tokenize", "tok_queue", "team_wait") and _ is not None and execs["to"][_]:
                            hold_to[0] += o
                    o = min(a1, rd["t1"]) - max(a0, rd["second"])
                    if o > 0:
                        tail_split[k_] += o
                        rt[k_] += o
                rd["split"] = {k_: v for k_ in KINDS for v in [_r(rs[k_], 2)] if v}
                rd["tail"] = {k_: v for k_ in KINDS for v in [_r(rt[k_], 2)] if v}
            n_model = sum(1 for x in per_agent.get(s, ()) if x[2] == "model")
            agents_out.append({"sub": s, "name": nm[s], "n_model": n_model, "split": split[s]})
        first = rounds_out[0]["t0"] if rounds_out else t_end
        last = rounds_out[-1]["t1"] if rounds_out else t_end
        # the team's wall along its critical path: before the first round, each round as its slowest agent spent it,
        # after the last barrier
        path = {"setup": _r(first - t_start, 2), **{k: _r(v, 2) for k, v in crit_split.items() if v}, "after": _r(t_end - last, 2)}
        hold_split.update(crit_split)
        teams.append({
            "i": team, "ro": ro, "t0": _r(rel(t_start)), "t1": _r(rel(t_end)), "wall": _r(t_end - t_start, 2), "ok": rr.get("ok"),
            "error": tt.get("error"), "err_class": tt.get("err_class"), "grades": tt.get("grades"), "open": ro in open_ros,
            "board": os.path.basename(tt.get("board") or "").rstrip("/") or None,
            "rounds_s": _r(last - first, 2), "setup_s": _r(first - t_start, 2), "after_s": _r(t_end - last, 2),
            "agents": agents_out, "path": path, "tail": {k: _r(v, 2) for k, v in tail_split.items()},
            "rounds": [{"r": rd["r"], "t0": _r(rel(rd["t0"])), "t1": _r(rel(rd["t1"])), "crit": rd["crit"], "open": rd["open"], "wait_tail": _r(rd["t1"] - rd["second"], 2),
                        "per": {str(s): [_r(rel(a)), _r(rel(b))] for s, (a, b) in rd["per"].items()}, "split": rd.get("split", {}), "tail": rd.get("tail", {})}
                       for rd in rounds_out],
            "n_board": len(recs["tboard"]), "n_sh": len(recs["tsh"]),
        })  # fmt: skip

    # run-wide
    walls = [t["wall"] for t in teams if t["rounds"]]
    agent_time, path_time = collections.Counter(), collections.Counter()
    for t in teams:
        if not t["rounds"]:
            continue
        for a in t["agents"]:
            for k, v in a["split"].items():
                agent_time[k] += v
        for k, v in t["path"].items():
            path_time[k] += v or 0
    sh_by_kind = collections.defaultdict(list)
    for i, k in enumerate(execs["kind"]):
        if execs["sh"][i] is not None:
            sh_by_kind[k].append(execs["sh"][i])
    # exec start overhead against the execs in flight on the node when it started
    buckets = collections.defaultdict(list)
    for i, v in enumerate(execs["sh"]):
        if v is not None:
            n = execs["infl"][i]
            b = "1-4" if n <= 4 else "5-16" if n <= 16 else "17-48" if n <= 48 else "49+"
            buckets[b].append(v)
    bstats = {}
    for cmd in sorted(set(c for c in board["cmd"] if c)):
        ix = [i for i, c in enumerate(board["cmd"]) if c == cmd]
        x = [board["x"][i] for i in ix]
        wall = [execs["t1"][j] - execs["t0"][j] for j in x if j is not None]
        bstats[cmd] = {
            "wall": _q(wall), "script": _q([board["t1"][i] - board["t0"][i] for i in ix]),
            "start": _q([board["ps"][i] - execs["t0"][board["x"][i]] for i in ix if board["x"][i] is not None and board["ps"][i] is not None]),
            "py_start": _q([board["t0"][i] - board["ps"][i] for i in ix if board["ps"][i] is not None]),
            "end": _q([execs["t1"][board["x"][i]] - board["t1"][i] for i in ix if board["x"][i] is not None]),
            "lock_wait": _q([board["lw"][i] or 0 for i in ix]), "lock_held": _q([board["lh"][i] or 0 for i in ix]),
            "io": _q([(board["rs"][i] or 0) + (board["ws"][i] or 0) for i in ix]), "read_kb": _q([(board["rb"][i] or 0) / 1024 for i in ix]),
            "poll": _q([board["ss"][i] or 0 for i in ix]), "errors": collections.Counter(board["err"][i] for i in ix if board["err"][i]),
        }  # fmt: skip
    rt_errs = collections.Counter(e for e in execs["rt_err"] if e)
    tos = [i for i, x in enumerate(execs["to"]) if x]
    timeouts = {"n": len(tos), "s": _r(sum(execs["t1"][i] - execs["t0"][i] for i in tos), 1), "teams": len({execs["team"][i] for i in tos}),
                "exec_s": _r(sum(execs["t1"][i] - execs["t0"][i] for i in range(len(execs["t0"])) if execs["kind"][i] not in ("start", "stop")), 1),
                "list": [{"team": execs["team"][i], "sub": execs["sub"][i], "name": execs["name"][i], "s": _r(execs["t1"][i] - execs["t0"][i], 1),
                          "cmd": (cmds["cmd"][execs["txt"][i]] or "")[:300] if execs["txt"][i] is not None else None} for i in tos]}  # fmt: skip
    team_errs = collections.Counter(t["err_class"] or t["error"] for t in teams if t["error"])
    http_err = collections.Counter(r.get("err") for r in rollout if r["k"] == "http_err")
    mw = [calls["t1"][i] - calls["t0"][i] for i in range(len(calls["t0"]))]
    rates = [calls["c"][i] / mw[i] for i in range(len(mw)) if calls["c"][i] and mw[i] > 0.05]
    # decode rate by the model calls in flight at a call's midpoint (this client is the server's only one)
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
    at_cap = [i for i, c in enumerate(calls["c"]) if c and c == cap] if cap >= 1024 else []
    summary = {
        "teams": len(teams), "teams_with_rounds": len(walls), "wall": _q(walls),
        "agent_time": {k: _r(v, 1) for k, v in agent_time.most_common()}, "path_time": {k: _r(v, 1) for k, v in path_time.most_common()},
        "model": {**_q(mw), "tok_s": _q(rates), "c": _q([c for c in calls["c"] if c]), "p": _q([p for p in calls["p"] if p])},
        "tokenize": {"run": _q([toks["t1"][i] - toks["t0"][i] for i in range(len(toks["t0"]))]), "queue": _q([toks["t0"][i] - toks["tq"][i] for i in range(len(toks["t0"]))])},
        "exec_start": {k: _q(v) for k, v in sh_by_kind.items()}, "exec_start_by_inflight": {k: _q(v) for k, v in sorted(buckets.items())},
        "exec_count": dict(collections.Counter(execs["kind"])), "board": bstats,
        "rt_errors": dict(rt_errs), "team_errors": dict(team_errs), "http_errors": dict(http_err),
        "timeouts": timeouts,
        "decode_by_running": {k: _q(by_run[k]) for k in ("1-3", "4-15", "16-31", "32+") if by_run[k]},
        "at_cap": {"cap": cap, "n": len(at_cap), "s": _r(sum(mw[i] for i in at_cap), 1), "model_s": _r(sum(mw), 1)},
        "holder": {k: _r(v, 1) for k, v in hold_split.most_common()}, "holder_timeouts": _r(hold_to[0], 1),
        "barrier_wait": _q([rd["wait_tail"] for t in teams for rd in t["rounds"]]),
    }  # fmt: skip
    # time no record covers, over every agent's time outside barrier waits: near 1% when model calls, tokenize and
    # execs are all joined (between two of them an agent only runs a few ms of its loop)
    busy = sum(v for k, v in agent_time.items() if k != "team_wait")
    summary["unattributed"] = _r(agent_time.get("other", 0) / busy, 4) if busy else None
    summary["findings"] = findings(summary, teams)
    return {"kinds": KINDS, "teams": teams, "seg": seg, "calls": calls, "toks": toks, "execs": execs, "cmds": cmds, "board": board,
            "summary": summary, "cpu": build_cpu(raw, rollout, T0, ts, proc_series), "stacks": build_stacks(raw, T0),
            "box_spy": build_box_spy(raw, T0)}  # fmt: skip


DETAIL = ("seg", "calls", "toks", "execs", "cmds", "board")


def split_teams(T, budget=4 << 20):
    """`build_teams` as the bundle stores it: an index the viewer loads with the run (`extra/teams.json`: kinds, team
    rows, summary, CPU, the worker's stacks, the most sampled box processes, `detail`) and the per-call detail in chunks
    of whole teams (`extra/teams/detail-NNNN.json`: `seg`, `calls`, `toks`, `execs`, `cmds`, `board`, `box_spy`), loaded
    when a team is opened. `detail` lists each chunk's entry and team range [t0, t1). A chunk holds only its teams'
    rows and its indexes (`seg.ref`, `execs.txt`, `execs.board`, `board.x`) point into its own tables; `team` stays the
    index into `teams`. Returns (index, [(entry, chunk)])."""
    n = len(T["teams"])
    # every table is written team after team, so a team's rows are one range: from the `team` column, and for `cmds`
    # from the execs that point into it
    start = {}
    for tab in ("seg", "calls", "toks", "execs", "board"):
        col, s = T[tab]["team"], [0] * (n + 1)
        assert all(a <= b for a, b in zip(col, col[1:])), f"teams: {tab} rows are not in team order"
        for t in col:
            s[t + 1] += 1
        for i in range(n):
            s[i + 1] += s[i]
        start[tab] = s
    s = [0] * (n + 1)
    for i in range(n):
        s[i + 1] = s[i] + sum(1 for v in T["execs"]["txt"][start["execs"][i] : start["execs"][i + 1]] if v is not None)
    start["cmds"] = s
    team_of_board, procs = {}, collections.defaultdict(list)
    for t in T["teams"]:
        team_of_board.setdefault(t["board"], t["i"])
    for p in (T.get("box_spy") or {}).get("procs") or ():
        if p["team"] in team_of_board:
            procs[team_of_board[p["team"]]].append(p)

    def cut(tab, a, b):
        return {c: v[start[tab][a] : start[tab][b]] for c, v in T[tab].items()}

    ranges, a, acc = [], 0, 0
    for i in range(n):
        acc += sum(len(dumps(cut(tab, i, i + 1))) for tab in DETAIL) + len(dumps(procs.get(i, [])))
        if acc >= budget or i == n - 1:
            ranges.append((a, i + 1))
            a, acc = i + 1, 0
    ref_tab = {K["model"]: "calls", K["tokenize"]: "toks", K["tok_queue"]: "toks", K["team_wait"]: None}  # else an exec
    chunks, detail = [], []
    for k, (a, b) in enumerate(ranges):
        C = {tab: cut(tab, a, b) for tab in DETAIL}
        off = {tab: start[tab][a] for tab in DETAIL}
        C["seg"]["ref"] = [r if r is None or ref_tab.get(kd, "execs") is None else r - off[ref_tab.get(kd, "execs")] for r, kd in zip(C["seg"]["ref"], C["seg"]["kind"])]
        C["execs"]["txt"] = [None if v is None else v - off["cmds"] for v in C["execs"]["txt"]]
        C["execs"]["board"] = [None if v is None else v - off["board"] for v in C["execs"]["board"]]
        C["board"]["x"] = [None if v is None else v - off["execs"] for v in C["board"]["x"]]
        C["box_spy"] = [p for i in range(a, b) for p in procs.get(i, ())]
        chunks.append((f"extra/teams/detail-{k:04d}.json", C))
        detail.append({"entry": chunks[-1][0], "t0": a, "t1": b})
    index = {k: v for k, v in T.items() if k not in DETAIL and k != "box_spy"}
    index["detail"] = detail
    B = T.get("box_spy")
    if B:
        # the worker-threads tab's table of box processes: the most sampled, their innermost frame in place of stacks
        top = sorted(B["procs"], key=lambda p: -(p.get("n") or 0))[:40]
        index["box_spy"] = {"rate": B["rate"], "skipped": B["skipped"], "n": len(B["procs"]),
                            "top": [{**{k: v for k, v in p.items() if k != "top"}, "leaf": p["top"][0][0].split(";")[-1] if p["top"] else None} for p in top]}  # fmt: skip
    return index, chunks


def _add(vals):  # a sum the way the viewer's reduce adds (Python's sum of floats rounds differently since 3.12)
    s = 0
    for v in vals:
        s += v
    return s


def lean_teams(index):
    """The teams index without what the All teams overview does not draw, so it is the only read before that view. Each
    team's rounds, agents and box CPU go to a member per detail chunk (`extra/teams/rows-NNNN.json`: {"rounds",
    "agents", "boxes"}, one list per team of the chunk's range, named by the chunk's `rows`), read with the chunk when a
    team is opened; the CPU samples (`extra/teams/cpu.json`) and the rollout worker's stacks (`extra/teams/stacks.json`)
    go to members named in `more`, read by the views that draw them. The index keeps per team the counts the overview
    shows (`n_rounds`, `n_agents`, `n_model`, `tails`), per timed-out call its agent's name, and in `box_cpu` the CPU
    sampler's clock for a team's boxes. Returns (index, [(entry, member)])."""
    teams, cpu = index["teams"], index.get("cpu")
    for x in (index["summary"].get("timeouts") or {}).get("list", []):
        x["agent"] = next((a["name"] for a in teams[x["team"]]["agents"] if a["sub"] == x["sub"]), x["sub"])
    boxes = collections.defaultdict(dict)
    for k, b in ((cpu or {}).get("boxes") or {}).items():
        boxes[b.get("ro")][k] = b
    out = {k: v for k, v in index.items() if k not in ("teams", "cpu", "stacks")}
    out["teams"] = [{k: v for k, v in t.items() if k not in ("rounds", "agents")} for t in teams]
    for r, t in zip(out["teams"], teams):
        r.update(n_rounds=len(t["rounds"]), n_agents=len(t["agents"]), n_model=sum(a["n_model"] for a in t["agents"]),
                 tails=_add(x.get("wait_tail") or 0 for x in t["rounds"]))  # fmt: skip
    members, out["detail"] = [], [dict(d) for d in index["detail"]]
    for k, d in enumerate(out["detail"]):
        ts = teams[d["t0"] : d["t1"]]
        d["rows"] = f"extra/teams/rows-{k:04d}.json"
        members.append((d["rows"], {"rounds": [t["rounds"] for t in ts], "agents": [t["agents"] for t in ts], "boxes": [boxes.get(t["ro"], {}) for t in ts]}))
    if cpu:
        out["box_cpu"] = {k: cpu.get(k) for k in ("t", "box_how", "n_boxes")}
    out["more"] = {k: f"extra/teams/{k}.json" for k in ("cpu", "stacks") if index.get(k) is not None}
    members = members + [(e, index[k]) for k, e in out["more"].items()]
    whole = _stacks_all(index.get("stacks"))
    if whole:
        out["more"]["stacks_all"] = "extra/teams/stacks_all.json"
        members.append((out["more"]["stacks_all"], whole))
    return out, members


def _stacks_all(K, classes=("MainThread", "tokenize", "sandbox")):
    """The All teams overview's flame of the rollout worker (teams.js: tmStackTable over the whole capture, these thread
    classes), summed here so the overview does not read every second's rows: each (thread, stack) once with its
    samples, in the order the viewer meets them, with the frames and stacks they use."""
    if not K or not K.get("rows"):
        return None
    want, rows, n, busy, idle = {K["threads"].index(c) for c in classes if c in K["threads"]}, K["rows"], {}, 0, 0
    for j in range(len(rows["t"])):
        th, st = rows["th"][j], rows["stack"][j]
        if th not in want:
            continue
        n[(th, st)] = n.get((th, st), 0) + rows["n"][j]
        if K["idle"][st]:
            idle += rows["n"][j]
        else:
            busy += rows["n"][j]
    sid, fid = {}, {}
    for _, st in n:
        sid.setdefault(st, len(sid))
    stacks = [[fid.setdefault(f, len(fid)) for f in K["stacks"][st]] for st in sid]
    return {"threads": K["threads"], "frames": [K["frames"][f] for f in fid], "stacks": stacks, "pairs": [[th, sid[st], v] for (th, st), v in n.items()],
            "busy": busy, "idle": idle, "rate": K.get("rate")}  # fmt: skip


def dumps(o):
    return json.dumps(o, separators=(",", ":"), allow_nan=False, default=lambda x: None)


def _pct(a, b):
    return round(100 * a / b) if b else 0


def findings(S, teams):
    """The bottleneck lines at the top of the view, largest first, each with its numbers."""
    out = []
    at, pt = S["agent_time"], S["path_time"]
    tot_a, tot_p = sum(at.values()) or 1, sum(pt.values()) or 1
    w = S["wall"]
    if w["n"]:
        top = [(k, v) for k, v in sorted(pt.items(), key=lambda kv: -kv[1]) if v][:4]
        out.append({"h": f"Team wall p50 {w['p50']:.0f} s, p90 {w['p90']:.0f} s over {w['n']} teams",
                    "p": "Along each team's critical path (setup, then every round as its slowest agent spent it, then grading): "
                         + ", ".join(f"{k} {_pct(v, tot_p)}%" for k, v in top) + "."})  # fmt: skip
    wait = at.get("team_wait", 0)
    if wait:
        bw = S["barrier_wait"]
        out.append({"h": f"Agents wait for teammates {_pct(wait, tot_a)}% of their time",
                    "p": f"At round barriers the slowest agent finishes {bw['p50']:.0f} s (p50), {bw['p90']:.0f} s (p90) after the second slowest. "
                         f"Over every agent's time: model calls {_pct(at.get('model', 0), tot_a)}%, bash {_pct(at.get('bash', 0), tot_a)}%, "
                         f"board {_pct(sum(at.get(k, 0) for k in ('board', 'board_lock', 'board_io', 'board_poll')), tot_a)}%, "
                         f"podman exec start {_pct(at.get('exec_start', 0), tot_a)}%, tokenize {_pct(at.get('tokenize', 0) + at.get('tok_queue', 0), tot_a)}%."})  # fmt: skip
    h = S["holder"]
    if h:
        tot_h = sum(h.values()) or 1
        ex = sum(v for k, v in h.items() if k not in ("model", "tokenize", "tok_queue", "team_wait", "other"))
        out.append({"h": f"The agent the others wait for spends {_pct(h.get('model', 0), tot_h)}% of its round in model calls, {_pct(ex, tot_h)}% in tool execs",
                    "p": f"Summed over every round's slowest agent: tool execs {ex:.0f} s, of which {S['holder_timeouts']:.0f} s ({_pct(S['holder_timeouts'], tot_h)}% of the rounds) in calls that hit their timeout; "
                         f"tokenize {_pct(h.get('tokenize', 0) + h.get('tok_queue', 0), tot_h)}%, unattributed (capture gap) {_pct(h.get('other', 0), tot_h)}%."})  # fmt: skip
    d = S["decode_by_running"]
    if len(d) > 1:
        out.append({"h": "Decode rate per call falls with the model calls in flight: " + ", ".join(f"{k}: {v['p50']:.0f} tok/s" for k, v in d.items()),
                    "p": "p50 of completion tokens over call wall, by how many model calls were in flight at the call's midpoint (n per bucket: "
                         + ", ".join(f"{k} {v['n']}" for k, v in d.items()) + ")."})  # fmt: skip
    c = S["at_cap"]
    if c["n"]:
        out.append({"h": f"{c['n']} model calls hit the {c['cap']}-token completion cap: {c['s']:.0f} s, {_pct(c['s'], c['model_s'])}% of all model-call time",
                    "p": "Their completions stop at max_tokens; the agent then works from a cut-off answer."})
    m = S["model"]
    if m["n"]:
        out.append({"h": f"Model calls: {m['n']} calls, p50 {m['p50']:.1f} s, decode {m['tok_s']['p50'] or 0:.0f} tok/s per call (p50)",
                    "p": f"Completion tokens p50 {m['c']['p50']}, p90 {m['c']['p90']}; prompt tokens p50 {m['p']['p50']}."})
    es = S["exec_start"]
    allv = [v for k in es for v in [es[k]["p50"]] if v is not None]
    if allv:
        b = S["exec_start_by_inflight"]
        out.append({"h": "podman exec start: " + ", ".join(f"{k} p50 {es[k]['p50'] * 1000:.0f} ms" for k in es if es[k]["p50"] is not None),
                    "p": "From the host call to the command's bash starting, by execs in flight on the node: "
                         + ", ".join(f"{k}: p50 {v['p50'] * 1000:.0f} ms, p90 {v['p90'] * 1000:.0f} ms (n={v['n']})" for k, v in b.items()) + "."})  # fmt: skip
    bd = S["board"]
    if bd:
        lw = sum(v["lock_wait"]["sum"] or 0 for v in bd.values())
        n = sum(v["wall"]["n"] for v in bd.values())
        wall = sum(v["wall"]["sum"] or 0 for v in bd.values())
        poll = sum(v["poll"]["sum"] or 0 for v in bd.values())
        out.append({"h": f"Board: {n} calls, {wall:.0f} s in all; lock wait {lw:.1f} s, wait polls {poll:.0f} s",
                    "p": "; ".join(f"{k}: {v['wall']['n']} calls, p50 {v['wall']['p50'] or 0:.2f} s (script {v['script']['p50'] or 0:.3f} s, python start {v['py_start']['p50'] or 0:.3f} s, exec start {v['start']['p50'] or 0:.2f} s), lock wait max {v['lock_wait']['max'] or 0:.3f} s"
                                   for k, v in bd.items())})  # fmt: skip
    t = S["tokenize"]
    if t["run"]["n"]:
        out.append({"h": f"Tokenize: {t['run']['n']} renders, run p50 {t['run']['p50'] * 1000:.0f} ms, queue p50 {t['queue']['p50'] * 1000:.0f} ms, p90 {t['queue']['p90'] * 1000:.0f} ms",
                    "p": f"Run {t['run']['sum']:.0f} s and queue {t['queue']['sum']:.0f} s in all, on one tokenize thread."})
    to = S["timeouts"]
    if to["n"]:
        out.insert(1, {"h": f"{to['n']} tool calls hit their timeout: {to['s']:.0f} s, {_pct(to['s'], to['exec_s'])}% of all exec time, in {to['teams']} teams",
                       "p": "Their teammates wait at the next barrier meanwhile. " + "; ".join(f"{x['name']} {x['s']:.0f} s" + (f": {x['cmd'][:80]!r}" if x["cmd"] else "") for x in to["list"][:3])})  # fmt: skip
    errs = {**S["rt_errors"], **{f"team: {k}": v for k, v in S["team_errors"].items()}, **{f"vLLM: {k}": v for k, v in S["http_errors"].items()}}
    if errs:
        out.append({"h": "Failures: " + ", ".join(f"{k} x{v}" for k, v in errs.items()), "p": ""})
    return out


def build_cpu(raw, rollout, T0, ts, proc_series):
    """CPU on one 1 s grid: the rollout worker's thread classes, its reaped children (the podman CLI), the runtime's
    processes, each box, and the sidecar's per-process series (vLLM, trainer ranks, rollout worker)."""
    from ..capture.teams_sampler import thread_class

    recs = []
    for f in sorted(os.listdir(os.path.join(raw, "ext"))) if os.path.isdir(os.path.join(raw, "ext")) else ():
        if f.startswith("teams-") and f.endswith(".jsonl") and not f.startswith("teams-sampler"):
            recs += jl(os.path.join(raw, "ext", f))
    cpu = [r for r in recs if r["k"] == "tcpu"]
    if not cpu:
        return None
    names = {}
    for r in rollout:
        if r["k"] == "tthr" and r.get("nid") is not None:
            names[str(r["nid"])] = thread_class(r["name"])
    boxes = {r["key"]: r for r in recs if r["k"] == "tbox"}
    board_ro = {r["board"]: r["ro"] for r in rollout if r["k"] == "tteam"}
    cpu.sort(key=lambda r: r["t"])
    t = [round(r["t"] - T0, 2) for r in cpu]
    thr, rt, box = collections.defaultdict(lambda: [0.0] * len(cpu)), collections.defaultdict(lambda: [0.0] * len(cpu)), collections.defaultdict(lambda: [0.0] * len(cpu))
    own, kids, nbox = [], [], []
    for i, r in enumerate(cpu):
        dt = r.get("dt") or 1.0
        for tid, v in (r.get("thr") or {}).items():
            thr[names.get(str(tid), "unnamed")][i] += v / dt
        for k, v in (r.get("rt") or {}).items():
            rt[k][i] += v / dt
        for k, v in (r.get("box") or {}).items():
            box[k][i] += v / dt
        own.append(round(r["own"] / dt, 3))
        kids.append(round(r["kids"] / dt, 3))
        nbox.append(sum(1 for _ in (r.get("box") or {})))
    rnd = lambda v: [round(x, 3) for x in v]  # noqa: E731
    box_tot = [round(sum(col), 3) for col in zip(*box.values())] if box else [0] * len(cpu)
    proc = None
    if proc_series and ts:
        proc = {"t": [round(x - T0, 2) for x in ts], "cores": {k: [None if x is None else round(x / 100, 3) for x in v["cpu_pct"]] for k, v in proc_series.items()
                                                                 if any(k.startswith(p) for p in ("rollout", "vllm", "trainer_r", "accelerate", "sampler"))}}  # fmt: skip
    hows = collections.Counter(r.get("how") for r in boxes.values())
    return {
        "t": t, "own": own, "kids": kids, "threads": {k: rnd(v) for k, v in sorted(thr.items(), key=lambda kv: -sum(kv[1]))},
        "runtime": {k: rnd(v) for k, v in rt.items()}, "box_total": box_tot,
        # every box, sparse: [[tick index, cores], ...] where it used any
        "boxes": {k: {"cores": [[i, round(v, 3)] for i, v in enumerate(box[k]) if v > 0], "ro": board_ro.get((boxes.get(k) or {}).get("team")),
                      "agent": (boxes.get(k) or {}).get("agent")} for k in box},  # fmt: skip
        "box_how": dict(hows), "n_boxes": len(boxes), "proc": proc,
        "errors": [r.get("err") for r in recs if r["k"] == "tcpu_err"][:5],
    }


def build_box_spy(raw, T0, top=12):
    """py-spy of the Python processes inside the boxes (`tbspy`): one entry per process, its box, command, the time it
    was seen and its sampler ended, the samples and its top innermost-last stacks."""
    recs, d = [], os.path.join(raw, "ext")
    for f in sorted(os.listdir(d)) if os.path.isdir(d) else ():
        if f.startswith("teams-") and f.endswith(".jsonl") and not f.startswith("teams-sampler"):
            recs += [r for r in jl(os.path.join(d, f)) if r["k"] in ("tbspy", "tbspy_end", "tbspy_skip")]
    ends = {r["pid"]: r for r in recs if r["k"] == "tbspy_end"}
    spies = [r for r in recs if r["k"] == "tbspy"]

    def read(r):
        """One process's samples (stack -> count) and the end of its sampler's log."""
        cnt = collections.Counter()
        path = os.path.join(raw, r["file"])
        for line in open(path, errors="replace") if os.path.exists(path) else ():
            st, _, n = line.rstrip("\n").rpartition(" ")
            if st and n.isdigit():
                cnt[st] += int(n)
        log = (open(path + ".log", errors="replace").read()[-300:] if os.path.exists(path + ".log") else "").strip()
        return cnt, log

    # thousands of small files (GBs in a long run): read on threads, the file system's latency is most of the cost
    with concurrent.futures.ThreadPoolExecutor(16) as pool:
        got = list(pool.map(read, spies))
    out = []
    for r, (cnt, log) in zip(spies, got):
        e = ends.get(r["pid"], {})
        team, _, agent = r["key"].partition("/")
        out.append({"key": r["key"], "team": team, "agent": agent, "pid": r["pid"], "cmd": r.get("cmd"), "t0": _r(r["t"] - T0, 2),
                    "t1": _r(e["t"] - T0, 2) if e else None, "rc": e.get("rc"), "n": sum(cnt.values()),
                    "top": [[k, v] for k, v in cnt.most_common(top)], "why": None if cnt else (log or e.get("why") or "no samples")})  # fmt: skip
    if not out:
        return None
    return {"procs": out, "rate": 50, "skipped": sum(r["k"] == "tbspy_skip" for r in recs)}


def build_stacks(raw, T0):
    """The rollout worker's py-spy stacks per second and thread class: frames, stacks (frame indices root first),
    rows (`t`, `th`, `stack`, `n`, `idle`)."""
    recs = []
    d = os.path.join(raw, "ext")
    for f in sorted(os.listdir(d)) if os.path.isdir(d) else ():
        if f.startswith("teams-") and f.endswith(".jsonl") and not f.startswith("teams-sampler"):
            recs += [r for r in jl(os.path.join(d, f)) if r["k"] in ("tsd", "tstk", "tspy")]
    spy = [r for r in recs if r["k"] == "tspy"]
    sd = {r["i"]: r["s"] for r in recs if r["k"] == "tsd"}
    rows = [r for r in recs if r["k"] == "tstk"]
    if not rows:
        return {"runs": len(spy), "why": next((r.get("why") for r in spy if r.get("why")), "no py-spy run") if spy else "no py-spy run"} if spy else None
    frames, fidx, stacks, sidx, idle = [], {}, [], {}, []
    out = {c: [] for c in ("t", "th", "stack", "n")}
    ths = []
    for r in rows:
        s = r["i"]
        if s not in sidx:
            fs = [x for x in sd.get(s, "").split(";") if x]
            ids = []
            for fr in fs:
                if fr not in fidx:
                    fidx[fr] = len(frames)
                    frames.append(fr)
                ids.append(fidx[fr])
            sidx[s] = len(stacks)
            stacks.append(ids)
            # frames read "Class.method (file.py:line)"; an idle pool thread's leaf is its `_worker` (blocked in the C queue get)
            leaf = fs[-1].split(" (")[0].rsplit(".", 1)[-1] if fs else ""
            idle.append(bool(_IDLE_LEAF.match(leaf)) or (leaf == "_worker" and "futures/thread.py" in fs[-1]))
        if r["th"] not in ths:
            ths.append(r["th"])
        out["t"].append(round(r["t"] - T0, 1))
        out["th"].append(ths.index(r["th"]))
        out["stack"].append(sidx[s])
        out["n"].append(r["n"])
    return {"frames": frames, "stacks": stacks, "idle": idle, "threads": ths, "rows": out, "rate": spy[0]["rate"] if spy else None,
            "runs": len(spy), "failed": sum(1 for r in spy if r.get("why")), "why": next((r.get("why") for r in spy if r.get("why")), None)}  # fmt: skip
