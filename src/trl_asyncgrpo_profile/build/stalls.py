"""
The `stall` records of one event loop (capture/stalls.py) -> what the viewer's Event loop stalls tab draws, or None when the
loop has none (older captures).

    {"loop": "asyncio" | "uvloop", "frames": [label], "stacks": [[[frame index, ...] root to leaf, b, f]],
     "stalls": [{"t", "d", "win", "cpu", "rq", "off", "oth", "n", "task", "tasks", "busy", "st": [[stack index, samples]],
                 "dump": [[thread name, status, stack index], ...], "pd": [seconds, seconds], "gil", "gst",
                 "gc": [generation 0, 1, 2 collections]}]}

`t` is seconds from the run's start and `d` the stall's length. `cpu`, `rq` and `off` are the shares of the stall the
loop thread spent on a CPU, runnable but waiting for a core, and off CPU, over the measured window `win` (null without
schedstat); `oth` the CPU the process's other threads used in that window, in cores; `busy` [thread name, seconds on CPU]
the busiest of them. A stack's `b` is how
many outer frames are the loop's own, and `f` is the index of its innermost callback frame outside the standard library
(-1: none).

`dump` is the stall's py-spy dump, every thread with py-spy's status (`idle`, `active`, `active+gil`), the loop thread
first and named "loop: <name>"; read from the dump file in `d` (the log's directory). `pd` is when it ran: [seconds from
the stall's start to py-spy's start, seconds py-spy took]. `gil` is the thread py-spy saw holding the GIL, when it is
not the loop thread, and `gst` its stack. `gc` counts the garbage collections per generation from the last heartbeat the
watchdog saw on time before the stall to the record (null: not recorded).
"""

import collections
import os
import re
import sys

_HEAD = re.compile(r"== beat (\d+) t0 ([0-9.]+) t1 ([0-9.]+) rc (\S+)")
_THREAD = re.compile(r'Thread (\S+) \(([^)]*)\)(?:: "(.*)")?')
_FRAME = re.compile(r"    (.*) \((.*?)(?::(\d+))?\)$")
_STDLIB = set(sys.stdlib_module_names)


def _tid(t):
    try:
        return int(t, 16) if t.lower().startswith("0x") else int(t)
    except ValueError:
        return None


def parse_pyspy(text):
    """The companion's file -> {beat: (t0, t1, [(thread id, name, status, [label] root to leaf, f)])}; `f` is the
    innermost frame outside the standard library and this package (-1: none). py-spy prints paths relative to
    sys.path, so a frame is the standard library's when its first path part is a standard module."""
    out, cur, threads = {}, None, None
    for line in text.splitlines():
        m = _HEAD.match(line)
        if m:
            threads = []
            out[int(m.group(1))] = (float(m.group(2)), float(m.group(3)), threads)
            cur = None
            continue
        m = _THREAD.match(line)
        if m and threads is not None:
            cur = (m.group(1), m.group(3) or m.group(1), m.group(2), [], [])
            threads.append(cur)
            continue
        m = _FRAME.match(line)
        if m and cur is not None:
            path = m.group(2)
            top = re.split(r"[/.]", path, maxsplit=1)[0]
            cur[3].append(f"{m.group(1)} ({path}:{m.group(3)})" if m.group(3) else f"{m.group(1)} ({path})")
            cur[4].append(top not in _STDLIB and not path.startswith(("<", "trl_asyncgrpo_profile/")))
    for t0, t1, ths in out.values():
        ths[:] = [(tid, name, st, labels[::-1], max((i for i, a in enumerate(apps[::-1]) if a), default=-1)) for tid, name, st, labels, apps in ths]
    return out


def build_stalls(recs, T0, END, d=None):
    recs = sorted((r for r in recs if r.get("k") == "stall" and isinstance(r.get("t0"), (int, float)) and isinstance(r.get("t1"), (int, float))
                   and r["t1"] >= T0 and r["t0"] <= END), key=lambda r: r["t0"])  # fmt: skip
    if not recs:
        return None
    frames, fidx, stacks, sidx, files = [], {}, [], {}, {}

    def stack(labels, b, f):
        key = (";".join(labels), b, f)
        if key not in sidx:
            ids = []
            for label in labels:
                if label not in fidx:
                    fidx[label] = len(frames)
                    frames.append(label)
                ids.append(fidx[label])
            sidx[key] = len(stacks)
            stacks.append([ids, b, f])
        return sidx[key]

    out = []
    for r in recs:
        st = [[stack(s.split(";"), b, f), n] for s, b, f, n in r.get("stacks") or ()]
        dump, pd, gil, gst = [], None, None, None
        spy = r.get("spy")
        if d is not None and isinstance(spy, list) and len(spy) == 2 and isinstance(spy[0], str) and "/" not in spy[0]:
            if spy[0] not in files:
                try:
                    with open(os.path.join(d, spy[0]), "rb") as fh:
                        files[spy[0]] = parse_pyspy(fh.read().decode("utf-8", "replace"))
                except OSError:
                    files[spy[0]] = {}
            got = files[spy[0]].get(spy[1])
            if got is not None:
                t0, t1, ths = got
                # [native id, Python ident]: py-spy prints the first, or the second in hex where it cannot map it
                loop = set(r["lt"]) if isinstance(r.get("lt"), list) else set()
                pd = [round(t0 - r["t0"], 3), round(t1 - t0, 3)]
                for tid, name, status, labels, f in sorted(ths, key=lambda x: _tid(x[0]) not in loop):  # the loop thread first
                    k = stack(labels, 0, f)
                    is_loop = _tid(tid) in loop
                    dump.append([("loop: " if is_loop else "") + name, status, k])
                    if "gil" in status and not is_loop:
                        gil, gst = name, k
        dur = r["t1"] - r["t0"]
        win, cpu, rq = r.get("win"), r.get("cpu"), r.get("rq")
        shares = None
        if win and cpu is not None and rq is not None:
            c, q = min(1.0, cpu / win), min(1.0, rq / win)
            shares = [round(c, 3), round(min(1.0 - c, q), 3), round(max(0.0, 1.0 - c - q), 3)]
        tasks = r.get("tasks") or []
        oth = r.get("oth")
        gc = r.get("gc") if isinstance(r.get("gc"), list) and len(r["gc"]) == 3 else None
        out.append({"t": round(r["t0"] - T0, 3), "d": round(dur, 4), "win": win, "oth": round(oth / win, 3) if win and oth is not None else None, "cpu": shares and shares[0], "rq": shares and shares[1], "off": shares and shares[2],
                    "n": r.get("n", 0), "task": tasks[0][0] if tasks else None, "tasks": tasks, "busy": r.get("busy"), "st": st,
                    "dump": dump, "pd": pd, "gil": gil, "gst": gst, "gc": gc})  # fmt: skip
    loops = collections.Counter(r.get("loop") for r in recs)
    return {"loop": loops.most_common(1)[0][0], "frames": frames, "stacks": stacks, "stalls": out}
