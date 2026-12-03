"""
Stacks from the host on a real container: start a box that runs an agent-like Python process (it thinks, then runs a
Python tool through `subprocess.Popen(..., shell=True)`), ask the box for its pid namespace the way the kit's install
exec does, sample it with capture/sandbox_stacks.py, and print what came back.

    python tests/stacks_real.py OUT --run "<command that runs the box in the foreground>" --ns "<command printing pidns>"

tests/stacks_real.sbatch runs it on rootless Podman (crun) and on Apptainer.
"""

import argparse
import asyncio
import collections
import json
import os
import subprocess
import sys
import time

from trl_asyncgrpo_profile.capture import sandbox_stacks as stk
from trl_asyncgrpo_profile.capture import tools
from trl_asyncgrpo_profile.capture.sandbox import Box
from trl_asyncgrpo_profile.capture.spanlog import SpanLog


async def main(a):
    os.environ.setdefault("AGPROF_SANDBOX_STACKS", "1")
    log = SpanLog(os.path.join(a.out, "ext"), f"envsrv-{a.name}")
    tools._activate(log)
    box = Box(0, "a0000001", "env")
    t_run = time.time()
    p = subprocess.Popen(a.run, shell=True)
    pidns = None
    for _ in range(120):
        await asyncio.sleep(0.5)
        r = subprocess.run(a.ns, shell=True, capture_output=True, text=True)
        if r.stdout.strip().startswith("pid:["):
            pidns = r.stdout.strip().splitlines()[0]
            break
    print(f"{a.name}: pidns {pidns} after {time.time() - t_run:.1f} s", flush=True)
    await stk.start(None, box, {"pidns": pidns, "uid": 0, "d": "/tmp"})
    stk.agent(None, box, True)  # the box starts its agent 8 s in: a process started in the agent window
    while p.poll() is None:
        await asyncio.sleep(0.2)
    stk.agent(None, box, False)
    await stk.stop(None, box)
    for _ in range(100):
        log._f.flush()
        recs = [json.loads(x) for x in open(os.path.join(log.out, f"{log.lane}.jsonl"))]
        if any(r["k"] == "sbstk" and "chunks" in r for r in recs):
            break
        await asyncio.sleep(0.1)
    log.close()
    tools._activate(None)
    st = [r for r in recs if r["k"] == "sbstk"]
    chunks = [r for r in recs if r["k"] == "istk"]
    print(f"{a.name}: box exit {p.returncode}; sbstk {st}")
    frames = collections.Counter()
    by_pid = collections.defaultdict(list)
    for r in chunks:
        by_pid[r["pid"]].append(r)
        for line in open(os.path.join(log.out, r["file"])):
            stack, _, n = line.rstrip("\n").rpartition(" ")
            frames[stack.split(";")[-1]] += int(n)
    for pid, rs in sorted(by_pid.items()):
        print(f"  box pid {pid} anc {rs[0]['anc']}: {len(rs)} chunks, {sum(r['n'] for r in rs)} samples, "
              f"{rs[0]['t0'] - t_run:.1f} s -> {rs[-1]['t1'] - t_run:.1f} s")
    for f, n in frames.most_common(8):
        print(f"  {n:5d}  {f}")
    want = {"agent_think", "tool_work"}
    seen = {w for w in want if any(f.startswith(w + " ") for f in frames)}
    tool = [r for r in chunks if any(line.split(";")[-1].startswith("tool_work") for line in open(os.path.join(log.out, r["file"])))]
    agent = [r for r in chunks if r not in tool]
    ok = seen == want and st[0]["on"] and tool and agent and all(agent[0]["pid"] in r["anc"] for r in tool)
    print(f"{a.name}: {'OK' if ok else 'FAIL'}: frames {sorted(seen)} of {sorted(want)}; the tool's ancestry holds the agent: {bool(tool) and all(agent[0]['pid'] in r['anc'] for r in tool)}")
    return 0 if ok else 1


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--name", required=True)
    ap.add_argument("--run", required=True)
    ap.add_argument("--ns", required=True)
    sys.exit(asyncio.run(main(ap.parse_args())))
