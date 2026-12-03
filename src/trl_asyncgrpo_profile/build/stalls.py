"""
The `stall` records of one event loop (capture/stalls.py) -> what the viewer's Event loop tab draws, or None when the
loop has none (older captures).

    {"loop": "asyncio" | "uvloop", "frames": [label], "stacks": [[[frame index, ...] root to leaf, b, f]],
     "stalls": [{"t", "d", "win", "cpu", "rq", "off", "oth", "n", "task", "tasks", "busy", "st": [[stack index, samples]]}]}

`t` is seconds from the run's start and `d` the stall's length. `cpu`, `rq` and `off` are the shares of the stall the
loop thread spent on a CPU, runnable but waiting for a core, and off CPU, over the measured window `win` (null without
schedstat); `oth` the CPU the process's other threads used in that window, in cores; `busy` [thread name, seconds on CPU]
the busiest of them. A stack's `b` is how
many outer frames are the loop's own, and `f` is the index of its innermost callback frame outside the standard library
(-1: none).
"""

import collections


def build_stalls(recs, T0, END):
    recs = sorted((r for r in recs if r.get("k") == "stall" and isinstance(r.get("t0"), (int, float)) and isinstance(r.get("t1"), (int, float))
                   and r["t1"] >= T0 and r["t0"] <= END), key=lambda r: r["t0"])  # fmt: skip
    if not recs:
        return None
    frames, fidx, stacks, sidx = [], {}, [], {}
    out = []
    for r in recs:
        st = []
        for s, b, f, n in r.get("stacks") or ():
            key = (s, b, f)
            if key not in sidx:
                ids = []
                for label in s.split(";"):
                    if label not in fidx:
                        fidx[label] = len(frames)
                        frames.append(label)
                    ids.append(fidx[label])
                sidx[key] = len(stacks)
                stacks.append([ids, b, f])
            st.append([sidx[key], n])
        d = r["t1"] - r["t0"]
        win, cpu, rq = r.get("win"), r.get("cpu"), r.get("rq")
        shares = None
        if win and cpu is not None and rq is not None:
            c, q = min(1.0, cpu / win), min(1.0, rq / win)
            shares = [round(c, 3), round(min(1.0 - c, q), 3), round(max(0.0, 1.0 - c - q), 3)]
        tasks = r.get("tasks") or []
        oth = r.get("oth")
        out.append({"t": round(r["t0"] - T0, 3), "d": round(d, 4), "win": win, "oth": round(oth / win, 3) if win and oth is not None else None, "cpu": shares and shares[0], "rq": shares and shares[1], "off": shares and shares[2],
                    "n": r.get("n", 0), "task": tasks[0][0] if tasks else None, "tasks": tasks, "busy": r.get("busy"), "st": st})  # fmt: skip
    loops = collections.Counter(r.get("loop") for r in recs)
    return {"loop": loops.most_common(1)[0][0], "frames": frames, "stacks": stacks, "stalls": out}
