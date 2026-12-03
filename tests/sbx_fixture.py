"""
A capture directory with the inside of the sandboxes, written record by record in the formats of docs/SANDBOX.md
(what the OpenEnv server under `agprof exec --out` and the rollout child write, the in-box kit's records included): six
Harbor trials of mini-swe-agent, model calls through the capture proxy, tool calls and processes inside each box.

- trials 0-2: Apptainer boxes on the host's clock; 0 and 1 share an image (cold, then warm start), 2 waits 3 s for a
  start slot; trial 0 has a tool call that exits 3; trial 1 runs `cd ... && pytest` (named after pytest)
- trial 3: an HF sandbox whose clock is 37.25 s ahead, bounded by its pulls
- trial 4: an Apptainer box the OpenEnv server never stopped (the capture ends before), and its TRL rollout's result was
  lost (`ext.trial` null): joined by time
- trial 5: an HF sandbox whose clock jumped between pulls (durations only), with no TRL rollout
- stacks (py-spy chunk files under ext/stacks/): trial 0 sampled from the host through `nsenter -U`, trial 3 sampled
  inside the HF sandbox (chunks on its clock), trial 1 asked for but off (ptrace denied)
- the OpenEnv server itself: its event loop stalls 80 ms every 1.5 s and once for 1.2 s (at T + 13), its loop thread's CPU
  a second at a time (40 %, 90 % from T + 12 to T + 15), and its own py-spy run (T + 20 to T + 50 at 100 Hz) with
  1,000 samples of the loop's thread, 300 of them idle in the selector, and 1,000 of a pool thread the builder drops

    python tests/sbx_fixture.py OUT [--ext-only] [--servers N]
    (--ext-only: just the OpenEnv server's file, no trainer, no TRL; --servers N: N - 1 more OpenEnv servers, with their loop's
    stalls and CPU only)
"""

import json
import os
import sys


T = 1_800_000_000.0
AGENT = "mini-swe-agent"


def _h(i, kind):
    return f"{kind}{i:0{8 - len(kind)}x}"


class Box:
    """One trial in one sandbox, written as the OpenEnv server's records."""

    def __init__(self, out, sb, trial, cap, t, backend, image, *, start_wait=0.0, start_s=1.0, off=0.0, calls=4,
                 tools=(), stop=True, jump=False, rtt=0.004, stacks=None):  # fmt: skip
        self.out, self.sb, self.trial, self.off, self.rtt, self.jump = out, sb, trial, off, rtt, jump
        self.pid = 300
        self.py_tools, self.files = [], {}
        R = out.append
        R({"k": "trial", "trial": trial, "task": _h(sb, "task"), "agent": AGENT, "installed": True, "keys": [cap], "ro": None, "t": t})
        R({"k": "tev", "ev": "start", "t": t, "ro": trial})
        R({"k": "sbx0", "sb": sb, "trial": trial, "role": "env", "backend": backend, "image": image, "t": t})
        R({"k": "tev", "ev": "environment-start", "t": t + 0.01, "ro": trial})
        t_ask = t + 0.01
        t0 = t_ask + start_wait
        t_up = t0 + start_s
        self.tool("start", "start", t_ask, t0, t_up)
        # install exec of the kit (not a tool record): its bracket, the box's PID 1 start (40 % into the start)
        R({"k": "sbkit", "sb": sb, "trial": trial, "t0": t_up + 0.002, "t1": t_up + 0.08, "ok": True,
           "in_state": "full" if backend == "hf-sandbox" else "no-cgroup", "in_clk": round(t_up + 0.041 + off, 6),
           "pidns": "pid:[4026532352]", "in_pid1": t0 + 0.4 * start_s + off, "btime": int(T - 86400), "cg_own": backend == "hf-sandbox"})  # fmt: skip
        self.proc("sh", t_up + 0.03, None, 1, cpu=0.05, rss=1 << 20)  # the poller
        self.tool("exec uv", "setup", t_up + 0.1, t_up + 0.1, t_up + 2.6)
        self.proc("uv", t_up + 0.15, t_up + 2.55, 1, cpu=1.1, rss=80 << 20)
        self.tool("upload_dir", "setup", t_up + 2.6, t_up + 2.6, t_up + 2.7)
        a0 = t_up + 2.8
        R({"k": "tev", "ev": "agent-start", "t": a0, "ro": trial})
        # the agent-run exec: bash (it sources the hook: one command for the whole run), the agent process under it
        x = a0 + 0.02
        bash = self.cmd("set", x, None, 1, "sh")
        agent = self.proc("python3", x + 0.03, None, ("c", bash), cpu=None, rss=120 << 20)
        x += 0.4
        tools = list(tools) or [("ls", 0.02, 0), ("cat", 0.01, 0), ("python3", 2.1, 0), ("grep", 0.05, 0)]
        for k in range(calls):
            d = 0.9 + 0.3 * (k % 3)
            R({"k": "preq", "cap": cap, "t0": x, "t1": x + d, "p": 900 + 150 * k, "c": 60 + 10 * k, "st": 200, "ro": trial})
            x += d + 0.05
            for name, wall, rc in tools[k % len(tools): k % len(tools) + 1] if k < calls - 1 else ():
                self.tool_call(agent, name, x, wall, rc)
                x += wall + 0.12
        x += 0.3
        if stacks:
            how, _, why = stacks.partition(":")
            R({"k": "sbstk", "sb": sb, "t": t_up + 0.1, "on": not why, "how": None if why else how, "why": why or None, "rate": 20, "chunk_s": 5})
            if not why:
                a_pid, bash_pid = self.procs[agent]["pid"], self.cmds[bash]["pid"]
                self.chunks(a_pid, [bash_pid], x0=a0 + 1.1, x1=x, kind="agent", host=how != "inside")
                for pid, anc, c0, c1 in self.py_tools:
                    self.chunks(pid, anc + [a_pid, bash_pid], c0, c1, kind="tool", host=how != "inside")
        self.cmds[bash].update(t1=x + off, t1_hi=x + 0.45 + off, u=0.01, s=0.01)
        self.procs[agent].update(t1=x - 0.02 + off, t1_hi=x + 0.4 + off, u=1.1, s=0.15)
        a1 = x + 0.05
        self.tool(f"exec {AGENT}", "agent", a0, a0, a1, rc=0)
        for p in range(int(t_up + 10), int(a1), 10):  # the 30 s pull, every 10 s here
            self.pull(p, p + rtt)
        R({"k": "tev", "ev": "agent-end", "t": a1, "ro": trial})
        self.tool("download_dir", "download", a1, a1, a1 + 0.2)
        if not stop:  # the server died: no grade, no stop, no final pull, so processes still running never came back
            self.procs = [p for p in self.procs if p["t1"] is not None]
            out += self.flush()
            return
        g0 = a1 + 0.25
        R({"k": "tev", "ev": "verification-start", "t": g0, "ro": trial})
        self.tool("upload_dir", "grade", g0, g0, g0 + 0.1)
        self.tool("exec bash", "grade", g0 + 0.1, g0 + 0.1, g0 + 3.2, rc=0)
        sh = self.proc("bash", g0 + 0.12, g0 + 3.15, 1, cpu=0.02)
        self.proc("pytest", g0 + 0.2, g0 + 3.1, ("p", sh), cpu=2.4, rss=210 << 20)
        self.tool("download_dir", "grade", g0 + 3.2, g0 + 3.2, g0 + 3.3)
        d0 = g0 + 3.35
        self.pull(d0, d0 + rtt)
        for p in self.procs:  # the final pull lists what still runs: last seen then
            if p["t1"] is None:
                p["t1"] = d0 + off
        self.tool("stop", "teardown", d0, d0 + rtt, d0 + 0.6)
        R({"k": "sbx", "sb": sb, "trial": trial, "t_ask": t_ask, "t_up": t_up, "t_ready": t_up + 0.08, "t_down0": d0,
           "t_down1": d0 + 0.6, "ok": True, "err": None, "n_exec": 5, "in_state": "full" if backend == "hf-sandbox" else "no-cgroup",
           "in_bytes": 48211})  # fmt: skip
        R({"k": "tev", "ev": "end", "t": d0 + 0.62, "ro": trial})
        out += self.flush()

    cmds, procs = None, None

    def chunks(self, pid, anc, x0, x1, kind, host):
        """py-spy chunks of 5 s at 20 Hz of one process, back to back from x0 to x1 (host times)."""
        k, t = 0, x0
        while t < x1 - 0.05:
            t1 = min(x1, t + 5.0)
            n = max(1, int((t1 - t) * 20))
            stacks = AGENT_STACKS if kind == "agent" else TOOL_STACKS
            name = f"envsrv-100-sb{self.sb}-p{pid}-{k}.txt"
            text, left = "", n
            for j, (st, share) in enumerate(stacks):
                c = left if j == len(stacks) - 1 else int(round(n * share))
                c, left = min(c, left), left - min(c, left)
                if c:
                    text += f"{st} {c}\n"
            self.files[name] = text
            sh = 0.0 if host else self.off
            self.out.append({"k": "istk", "sb": self.sb, "pid": pid, "anc": anc, "t0": t + sh, "t1": t1 + sh,
                             "clk": "host" if host else "sb", "n": n, "file": f"stacks/{name}"})  # fmt: skip
            k, t = k + 1, t1 + 0.03

    def tool(self, name, phase, tq, t0, t1, rc=None):
        a = {"src": "sandbox", "phase": phase, "sb": self.sb}
        if rc is not None or name.startswith("exec"):
            a["rc"] = 0 if rc is None else rc
        if self.off and name.startswith("exec"):
            a["in_ms"] = round((t1 - t0 - self.rtt) * 1000)
        self.out.append({"k": "tool", "name": name, "tq": tq, "t0": t0, "t1": t1, "ok": rc in (None, 0), "ro": self.trial, "a": a})

    def pull(self, t0, t1):
        off = self.off + (900.0 if self.jump and t0 > self.out[0]["t"] + 12 else 0.0)  # the clock jumps 15 min
        self.out.append({"k": "sbpull", "sb": self.sb, "t0": t0, "t1": t1, "in_clk": round((t0 + t1) / 2 + off, 6), "bytes": 2048, "ok": True})

    def _new(self):
        self.pid += 1
        return self.pid

    def cmd(self, name, t0, t1, ppid, src, rc=0, u=0.0, s=0.0):
        if self.cmds is None:
            self.cmds, self.procs = [], []
        pid = self._new()
        self.cmds.append({"k": "icmd", "sb": self.sb, "src": src, "pid": pid, "ppid": self._pid(ppid), "t0": t0 + self.off,
                          "t1": None if t1 is None else t1 + self.off, "rc": rc, "u": u, "s": s, "name": name})  # fmt: skip
        if src == "sh":  # the bash hook: no exit code, the end from the poller (last seen alive, then seen gone)
            self.cmds[-1].update(rc=None, t1_hi=None if t1 is None else t1 + 0.4 + self.off)
        return len(self.cmds) - 1

    def proc(self, comm, t0, t1, ppid, cpu=0.0, rss=8 << 20, pid=None):
        if self.procs is None:
            self.cmds, self.procs = [], []
        pid = pid or self._new()
        self.procs.append({"k": "iproc", "sb": self.sb, "pid": pid, "ppid": self._pid(ppid), "comm": comm, "t0": t0 + self.off,
                           "t1": None if t1 is None else t1 + self.off, "t1_hi": None if t1 is None else t1 + 0.45 + self.off,
                           "u": None if cpu is None else round(cpu * 0.9, 3), "s": None if cpu is None else round(cpu * 0.1, 3),
                           "rss": rss, "open": t1 is None})  # fmt: skip
        return len(self.procs) - 1

    def _pid(self, ref):
        """A parent: ("c", command index), ("p", process index) or a raw pid."""
        if isinstance(ref, tuple):
            return (self.cmds if ref[0] == "c" else self.procs)[ref[1]]["pid"]
        return ref

    def tool_call(self, agent, name, t0, wall, rc):
        """One tool call of mini-swe-agent: `subprocess.Popen(cmd, shell=True)` (the Python hook's record, named by
        the shell string's first word) and what runs under it."""
        ap = ("p", agent)
        i = self.cmd(name, t0, t0 + wall, ap, "py", rc=rc, u=0.004, s=0.002)
        me = self.cmds[i]["pid"]
        if name == "python3":
            me_p = self.proc("sh", t0 + 0.002, t0 + wall - 0.002, ap, cpu=0.01, pid=me)
            py = self.proc("python3", t0 + 0.01, t0 + wall - 0.01, ("p", me_p), cpu=wall - 0.15, rss=30 << 20)
            self.cmds[i].update(u=round(wall - 0.2, 3), s=0.04)
            self.py_tools.append((self.procs[py]["pid"], [me], t0 + 1.0, t0 + wall - 0.01))
        elif name == "bash":  # bash -c 'sleep 3' or bash -c '...; exit 3': the nested bash logs itself
            j = self.cmd("sleep" if rc == 0 else "exit", t0 + 0.004, t0 + wall - 0.003, ("c", i), "sh", rc=rc)
            if wall > 0.5:
                self.proc("sleep", t0 + 0.006, t0 + wall - 0.004, ("c", j), cpu=0.001)
        elif name == "cd":  # cd /app && pytest -q: named after its longest child
            me_p = self.proc("sh", t0 + 0.002, t0 + wall - 0.002, ap, cpu=0.01, pid=me)
            self.proc("pytest", t0 + 0.02, t0 + wall - 0.02, ("p", me_p), cpu=wall * 0.7, rss=90 << 20)

    def flush(self):
        out = (self.cmds or []) + (self.procs or [])
        self.cmds = self.procs = None
        return out


_AGENT = "<module> (mini-swe-agent:8);main (minisweagent/run/mini.py:85);run (minisweagent/agents/default.py:77);step (minisweagent/agents/default.py:90)"
AGENT_STACKS = [
    (_AGENT + ";query (minisweagent/agents/default.py:95);query (minisweagent/models/litellm_model.py:60);completion (litellm/main.py:1200)"
     ";post (httpx/_client.py:1144);send (httpx/_client.py:914);handle_request (httpcore/_sync/connection_pool.py:216);read (ssl.py:1103)", 0.55),
    (_AGENT + ";execute_actions (minisweagent/agents/default.py:120);execute (minisweagent/environments/local.py:30);run (subprocess.py:550)"
     ";communicate (subprocess.py:1209);_communicate (subprocess.py:2115);select (selectors.py:415)", 0.3),
    (_AGENT + ";query (minisweagent/agents/default.py:95);parse_action (minisweagent/agents/default.py:140);findall (re/__init__.py:217)", 0.1),
    ("<module> (mini-swe-agent:8);main (minisweagent/run/mini.py:85);_bootstrap (threading.py:1032);run (threading.py:1012);wait (threading.py:355)", 0.05),
]  # fmt: skip
TOOL_STACKS = [("<module> (solve.py:14);fib (solve.py:6);fib (solve.py:6);fib (solve.py:6)", 0.7), ("<module> (solve.py:14);fib (solve.py:6)", 0.3)]


SRV_STACKS = [  # the OpenEnv server's loop thread: idle in the selector, a blocking pkill in stop, a fork in start
    ("<module> (openenv:10);run (asyncio/runners.py:194);Runner.run (asyncio/runners.py:118);run_until_complete (asyncio/base_events.py:687)"
     ";run_forever (asyncio/base_events.py:654);_run_once (asyncio/base_events.py:1990);select (selectors.py:468)", 300),
    ("<module> (openenv:10);run (asyncio/runners.py:194);Runner.run (asyncio/runners.py:118);run_until_complete (asyncio/base_events.py:687)"
     ";_run_once (asyncio/base_events.py:2042);_run (asyncio/events.py:88);SingularityEnvironment.stop (harbor/environments/singularity/singularity.py:695)"
     ";run (subprocess.py:550);communicate (subprocess.py:1209);_communicate (subprocess.py:2115);select (selectors.py:415)", 500),
    ("<module> (openenv:10);run (asyncio/runners.py:194);Runner.run (asyncio/runners.py:118);run_until_complete (asyncio/base_events.py:687)"
     ";_run_once (asyncio/base_events.py:2042);_run (asyncio/events.py:88);SingularityEnvironment.start (harbor/environments/singularity/singularity.py:401)"
     ";create_subprocess_exec (asyncio/subprocess.py:224)", 200),
]  # fmt: skip


LOOP_BASE = "_run_module_as_main (runpy.py:198);run (asyncio/runners.py:194);run_forever (asyncio/base_events.py:641);_run_once (asyncio/base_events.py:1987);_run (asyncio/events.py:88)"


def stalls_of(t0s, d, stacks, task):
    """`stall` records (capture/stalls.py) at t0s, of d seconds, sampled as `stacks` [(callback frames, blocking frame index in
    them or -1, samples)]: on CPU 80%, waiting for a core 15%."""
    nb = LOOP_BASE.count(";") + 1
    return [{"k": "stall", "t0": t, "t1": t + d, "loop": "asyncio", "n": sum(c for _, _, c in stacks), "win": d, "cpu": 0.8 * d, "rq": 0.15 * d,
             "oth": 0.02 * d, "stacks": [[LOOP_BASE + ";" + cb, nb, nb + f if f >= 0 else -1, c] for cb, f, c in stacks],
             "tasks": [[task, sum(c for _, _, c in stacks)]], "busy": ["ThreadPoolExecutor-0_0", 0.01]} for t in t0s]  # fmt: skip


def server_loop(name="envsrv-100"):
    """The OpenEnv server's own records: loop stalls, loop-thread CPU, its py-spy run; and its flame file's text."""
    recs = [{"k": "lag", "t0": T + 0.5 + 1.5 * i, "t1": T + 0.58 + 1.5 * i} for i in range(40)]
    recs.append({"k": "lag", "t0": T + 13.0, "t1": T + 14.2})
    # the stalls' stacks: the long one in a tar extraction, the short ones in json
    recs += stalls_of([T + 13.0], 1.2, [("Trial.run (harbor/trial/trial.py:420);_untar (harbor/environments/base.py:77)", 1, 45),
                                        ("Trial.run (harbor/trial/trial.py:420);dumps (json/__init__.py:231)", 0, 12)], "Task-12: Trial.run")
    recs += stalls_of([T + 0.5 + 1.5 * i for i in range(40)], 0.08, [("Session.step (openenv/core/env_server/http_server.py:301);dumps (json/__init__.py:231)", 0, 3)],
                      "Task-40: Session.step")  # fmt: skip
    recs += [{"k": "lcpu", "t0": T + i, "t1": T + i + 1, "cpu": 0.9 if 12 <= i < 15 else 0.4} for i in range(60)]
    recs += [{"k": "srvstk", "t": T + 20, "on": True, "how": "fixed", "rate": 100},
             {"k": "srvstk", "t": T + 50, "how": "fixed", "t0": T + 20, "t1": T + 50, "rate": 100, "rc": 0, "file": f"flame_{name}.txt", "why": None}]  # fmt: skip
    text = "".join(f"thread (100): MainThread;{st} {n}\n" for st, n in SRV_STACKS)
    text += "thread (101): ThreadPoolExecutor-0_0;Thread._bootstrap (threading.py:1032);_worker (concurrent/futures/thread.py:89);Queue.get (queue.py:171) 1000\n"
    return recs, text


def server_name(k, hosts):
    """Server k's log name: `envsrv-<pid>` (older captures), or with `hosts` `envsrv-<host>-<pid>` on two hosts, node-a
    and node-b, in turn, so servers 0 and 1 have the same pid on different hosts."""
    return f"envsrv-node-{'ab'[k % 2]}-{100 + k // 2}" if hosts else f"envsrv-{100 + k}"


def write(path, ext_only=False, servers=1, hosts=False):
    """Write the capture into `path` (a new directory); return the expected facts the tests check. `servers`: env
    servers, each with its cap of 4 sandboxes; `hosts`: logs named with their host (see server_name), and server 1 runs
    trials 3-5 (server 0 the rest) and has a flame of its own."""
    os.makedirs(os.path.join(path, "ext"), exist_ok=True)
    srv = [{"k": "pid", "pid": 100, "ppid": 1}, {"k": "sbsrv", "t": T, "caps": {"MAX_CONCURRENT_ENVS": 4}, "stacks_every": 3}]
    trials = [_h(i, "a") for i in range(6)]
    caps = [_h(i, "c") for i in range(6)]
    fail_tools = [("ls", 0.02, 0), ("bash", 0.03, 3), ("python3", 2.1, 0), ("bash", 3.05, 0), ("grep", 0.05, 0)]
    specs = [
        dict(t=T + 2, backend="singularity", image="11111111", start_s=8.0, calls=6, tools=fail_tools, stacks="host-nsenter"),
        dict(t=T + 4, backend="singularity", image="11111111", start_s=1.2, calls=5, tools=[("cd", 1.4, 0), ("cat", 0.01, 0), ("python3", 2.1, 0)],
             stacks="host:ptrace denied"),
        dict(t=T + 5, backend="singularity", image="22222222", start_wait=3.0, start_s=1.5, calls=4),
        dict(t=T + 12, backend="hf-sandbox", image="33333333", start_s=6.0, off=37.25, calls=5, rtt=0.012, stacks="inside"),
        dict(t=T + 20, backend="singularity", image="11111111", start_s=1.1, calls=5, stop=False),
        dict(t=T + 40, backend="hf-sandbox", image="33333333", start_s=4.0, off=5.0, calls=4, jump=True, rtt=0.015),
    ]  # fmt: skip
    pre, moved = [], []
    os.makedirs(os.path.join(path, "ext", "stacks"), exist_ok=True)
    for sb, (th, cap, spec) in enumerate(zip(trials, caps, specs)):
        recs = []
        box = Box(recs, sb, th, cap, **spec)
        (moved if hosts and servers > 1 and sb >= 3 else pre).extend(recs)
        for name, text in box.files.items():
            with open(os.path.join(path, "ext", "stacks", name), "w") as f:
                f.write(text)
    when = lambda r: r.get("t", r.get("t0", r.get("tq", r.get("t_down1", 0)))) or 0  # noqa: E731
    loop, flame = server_loop(server_name(0, hosts))
    with open(os.path.join(path, "ext", f"flame_{server_name(0, hosts)}.txt"), "w") as f:
        f.write(flame)
    srv += sorted(pre + loop, key=when)
    with open(os.path.join(path, "ext", f"{server_name(0, hosts)}.jsonl"), "w") as f:
        f.write("\n".join(json.dumps(r) for r in srv) + "\n")
    for k in range(1, servers):  # another server: 20 stalls of 0.1 s * k, its loop thread at 0.2
        other = [{"k": "pid", "pid": 100 + k, "ppid": 1}, {"k": "sbsrv", "t": T, "caps": {"MAX_CONCURRENT_ENVS": 4}, "stacks_every": 3},
                 *({"k": "lag", "t0": T + 1 + 3 * i, "t1": T + 1.1 + 3 * i + 0.1 * (k - 1)} for i in range(20)),
                 *({"k": "lcpu", "t0": T + i, "t1": T + i + 1, "cpu": 0.2} for i in range(60))]  # fmt: skip
        if k == 1 and hosts:  # the other host's first server: trials 3-5, and it sampled itself too
            loop1, flame1 = server_loop(server_name(1, hosts))
            with open(os.path.join(path, "ext", f"flame_{server_name(1, hosts)}.txt"), "w") as f:
                f.write(flame1)
            other = other[:2] + sorted(other[2:] + moved + [r for r in loop1 if r["k"] == "srvstk"], key=when)
        with open(os.path.join(path, "ext", f"{server_name(k, hosts)}.jsonl"), "w") as f:
            f.write("\n".join(json.dumps(r) for r in other) + "\n")
    if ext_only:
        return {"trials": trials}
    # the rollout child: five TRL rollouts, one per trial 0-4; rollout 4 lost its result (transport failure)
    ro = []
    ends = {}
    for r in srv + moved:
        if r["k"] in ("tev",) and r["ev"] in ("end", "agent-end"):
            ends[r["ro"]] = max(ends.get(r["ro"], 0), r["t"])
    for i in range(5):
        t0, t1 = specs[i]["t"] - 0.2, ends[trials[i]] + 0.8
        lost = i == 4
        ro.append({"k": "rollout", "id": i, "g": i // 2, "t0": t0, "t1": t1, "reqs": [], "ok": not lost})
        ro.append({"k": "tool", "name": "openenv session", "tq": t0 + 0.1, "t0": t0 + 0.1, "t1": t1 - 0.05, "ok": not lost, "ro": i,
                   "g": i // 2, "turn": -1, "sub": 0, "a": {"src": "sandbox", "phase": "session", **({"error": "transport"} if lost else {})}})  # fmt: skip
        ro.append({"k": "ext", "ro": i, "trial": None if lost else trials[i], "cap": None if lost else caps[i], "ok": not lost,
                   "err": "transport" if lost else None, "t0": t0 + 0.1, "t1": t1 - 0.05})  # fmt: skip
    # the rollout worker's loop: three stalls in a reward function
    ro += [{"k": "lag", "t0": T + 20 + 5 * i, "t1": T + 20.3 + 5 * i} for i in range(3)]
    ro += stalls_of([T + 20 + 5 * i for i in range(3)], 0.3, [("generate_one (trl/experimental/async_grpo/loop.py:512);score (reward.py:12)", 1, 14)],
                    "Task-7: AsyncRolloutLoop.generate_one")
    with open(os.path.join(path, "rollout.jsonl"), "w") as f:
        f.write("\n".join(json.dumps(r) for r in ro) + "\n")
    # trainer rank 0: seven steps of 10 s
    tr = [{"k": "pid", "pid": 1, "ppid": 0}]
    for s in range(0, 7):
        a = T + s * 10
        for name, x0, x1 in (("wait_data", a, a + 4), ("forward", a + 4, a + 6), ("backward", a + 6, a + 8.5), ("optimizer", a + 8.5, a + 9),
                             ("sync_pause", a + 9, a + 9.2), ("sync_transfer", a + 9.2, a + 9.8), ("step", a, a + 9.9)):  # fmt: skip
            tr.append({"k": "span", "lane": "trainer_r0", "name": name, "t0": x0, "t1": x1, "step": s, "attrs": None})
    with open(os.path.join(path, "trainer_r0.jsonl"), "w") as f:
        f.write("\n".join(json.dumps(r) for r in tr) + "\n")
    return {"trials": trials}


if __name__ == "__main__":
    write(sys.argv[1], ext_only="--ext-only" in sys.argv, servers=int(sys.argv[sys.argv.index("--servers") + 1]) if "--servers" in sys.argv else 1,
          hosts="--hosts" in sys.argv)
    print("wrote", sys.argv[1])
