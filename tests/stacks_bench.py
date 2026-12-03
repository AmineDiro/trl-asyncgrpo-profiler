"""
What stacks cost, measured on a box in its own namespaces (tests/sbx_stacks_box.py), sampled from the host:

1. slowdown of the sampled process: a CPU-bound Python loop's iterations per second, unsampled, then sampled at
   20 Hz (the default) and 100 Hz; and the samplers' own CPU (py-spy processes, as children of this process)
2. bundle growth: an agent-like Python process (model calls over HTTP to a thread that answers slowly, parsing,
   tokenizing and diffing stdlib files between calls, Python and shell tool calls through subprocess) sampled for STACKS_BENCH_S seconds (default 300), written as the OpenEnv server's log,
   built into a bundle; the compressed size of `extra/sbstacks.json` is the growth per sampled rollout

    PYTHONPATH=src:tests python tests/stacks_bench.py [OUT]
"""

import asyncio
import json
import os
import resource
import sys
import tempfile
import time
import zipfile

from trl_asyncgrpo_profile.build import bundle
from trl_asyncgrpo_profile.capture import sandbox_stacks as stk
from trl_asyncgrpo_profile.capture import tools
from trl_asyncgrpo_profile.capture.sandbox import Box
from trl_asyncgrpo_profile.capture.spanlog import SpanLog

import sbx_stacks_box as sbb


LOOP = """
import sys, time
def inner(i):
    return (i * 2654435761) % 1000003
def work(sec):
    n, t = 0, time.time()
    while time.time() - t < sec:
        for i in range(2000):
            inner(i)
        n += 1
    return n
sec = float(sys.argv[1])
work(1.0)   # warm up, and old enough to be sampled
print(work(sec) / sec)
"""

AGENT = r'''
import ast, difflib, glob, hashlib, http.server, json, os, random, re, subprocess, sys, threading, time, tokenize, urllib.request
random.seed(0)
END = time.time() + float(sys.argv[1])
TOOL = sys.argv[2]
SRC = sorted(glob.glob(os.path.join(os.path.dirname(os.__file__), "*.py")))

class Model(http.server.BaseHTTPRequestHandler):            # the model, in a thread: the agent waits on a socket
    def do_POST(self):
        self.rfile.read(int(self.headers["Content-Length"]))
        time.sleep(random.uniform(0.8, 3.0))
        cmd = random.choice(["ls -la /", "python3 %s %.1f" % (TOOL, random.uniform(0.5, 4)), "grep -rl def /usr/lib/python3 | head -50", "sleep 1"])
        body = json.dumps({"choices": [{"message": {"content": "THOUGHT: look\n```bash\n" + cmd + "\n```"}}]}).encode()
        self.send_response(200); self.send_header("Content-Length", str(len(body))); self.end_headers(); self.wfile.write(body)
    def log_message(self, *a):
        pass

srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Model)
threading.Thread(target=srv.serve_forever, daemon=True).start()

def query(history):
    req = urllib.request.Request(f"http://127.0.0.1:{srv.server_port}/v1/chat/completions", data=json.dumps(history[-20:]).encode(), method="POST",
                                 headers={"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(req))["choices"][0]["message"]["content"]

def parse_action(text):
    return re.findall(r"```bash\n(.*?)\n```", text, re.S)

def execute(cmd):
    return subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=60)

def read_file(path):
    with open(path) as f:
        return f.read()

def inspect_code(path):                                    # agent-side work between calls: parse, tokenize, diff
    text = read_file(path)
    tree = ast.parse(text)
    names = [n.name for n in ast.walk(tree) if isinstance(n, (ast.FunctionDef, ast.ClassDef))]
    toks = sum(1 for _ in tokenize.generate_tokens(iter(text.splitlines(True)).__next__))
    diff = list(difflib.unified_diff(text.splitlines()[:300], sorted(text.splitlines()[:300]), lineterm=""))
    return len(names), toks, len(diff)

def summarize(out):
    return hashlib.sha256(out.encode()).hexdigest() + str(len(re.findall(r"\w+", out)))

def step(history):
    text = query(history)
    for cmd in parse_action(text):
        r = execute(cmd)
        history.append({"role": "user", "content": summarize(r.stdout)[:200], "rc": r.returncode})
    history.append({"role": "assistant", "content": text, "seen": inspect_code(random.choice(SRC))})

def run():
    history = [{"role": "system", "content": "x" * 4000}]
    while time.time() < END:
        step(history)

run()
'''

TOOL = r'''
import sys, time
def fib(n):
    return n if n < 2 else fib(n - 1) + fib(n - 2)
def solve(sec):
    t = time.time()
    while time.time() - t < sec:
        fib(18)
solve(float(sys.argv[1]))
'''


async def run_in_box(tmp, script, args, rate=None, sampled=True, log=None, sb=0):
    if rate:
        os.environ["AGPROF_SANDBOX_STACKS_RATE"] = str(rate)
    env = sbb.make(sbb.NsBox, tmp, f"b{sb}-{rate}-{int(sampled)}")
    box = Box(sb, "a0000001", "env")
    await env.start(force_build=False)
    try:
        pidns = (await env.exec("readlink /proc/self/ns/pid")).stdout.strip()
        if sampled:
            await stk.start(env, box, {"pidns": pidns, "uid": 0, "d": str(tmp)})
        c0 = resource.getrusage(resource.RUSAGE_CHILDREN)
        t0 = time.time()
        stk.agent(env, box, True)
        r = await env.exec(f"python3 {script} {args}")
        stk.agent(env, box, False)
        t1 = time.time()
        if sampled:
            await stk.stop(env, box)
            for _ in range(100):
                log._f.flush()
                if any(r.get("chunks") is not None and r["sb"] == sb for r in map(json.loads, open(os.path.join(log.out, f"{log.lane}.jsonl"))) if r["k"] == "sbstk"):
                    break
                await asyncio.sleep(0.1)
        c1 = resource.getrusage(resource.RUSAGE_CHILDREN)
    finally:
        await env.stop(delete=True)
    # children: the box's own processes are not this process's children (nsenter's are); py-spy runs are
    cpu = (c1.ru_utime - c0.ru_utime) + (c1.ru_stime - c0.ru_stime)
    return r.stdout.strip(), t0, t1, cpu


def main():
    out = sys.argv[1] if len(sys.argv) > 1 else tempfile.mkdtemp(prefix="stkbench-")
    secs = float(os.environ.get("STACKS_BENCH_S", "300"))
    tmp = os.path.join(out, "boxes")
    os.makedirs(tmp, exist_ok=True)
    from pathlib import Path

    tmp = Path(tmp)
    (tmp / "loop.py").write_text(LOOP)
    (tmp / "agent.py").write_text(AGENT)
    (tmp / "tool.py").write_text(TOOL)
    os.environ["AGPROF_SANDBOX_STACKS"] = "1"

    # 1. slowdown
    log = SpanLog(os.path.join(out, "bench", "ext"), "envsrv-1")
    tools._activate(log)
    res = {}
    for sb, (label, rate, sampled) in enumerate((("off", None, False), ("20 Hz", 20, True), ("100 Hz", 100, True), ("off again", None, False))):
        it, t0, t1, cpu = asyncio.run(run_in_box(tmp, tmp / "loop.py", 20, rate, sampled, log, sb))
        res[label] = (float(it), cpu, t1 - t0)
        print(f"loop {label:9s}: {float(it):10.1f} iterations/s, CPU of this process's children {cpu:.2f} s over {t1 - t0:.1f} s", flush=True)
    base = (res["off"][0] + res["off again"][0]) / 2
    for label in ("20 Hz", "100 Hz"):
        spy = res[label][1] - (res["off"][1] + res["off again"][1]) / 2  # the children are the box's loop plus py-spy
        print(f"slowdown at {label}: {100 * (1 - res[label][0] / base):+.2f} % (unsampled runs differ by {100 * abs(res['off'][0] - res['off again'][0]) / base:.2f} %); "
              f"py-spy CPU {spy:.2f} s over {res[label][2]:.1f} s ({100 * spy / res[label][2]:.1f} % of a core)")
    log.close()
    tools._activate(None)

    # 2. bundle growth: one agent-like rollout sampled at 20 Hz for `secs`
    os.environ["AGPROF_SANDBOX_STACKS_RATE"] = "20"
    cap = os.path.join(out, "cap")
    log = SpanLog(os.path.join(cap, "ext"), "envsrv-2")
    tools._activate(log)
    t = time.time()
    log.rec("trial", trial="a0000001", task="t0000001", agent="agent-like", installed=True, keys=[], ro=None, t=t)
    log.rec("sbx0", sb=0, trial="a0000001", role="env", backend="ns-box", image="i0000001", t=t)
    _, t0, t1, cpu = asyncio.run(run_in_box(tmp, tmp / "agent.py", f"{secs} {tmp / 'tool.py'}", 20, True, log))
    log.rec("tool", name="exec python3", tq=t0, t0=t0, t1=t1, ok=True, ro="a0000001", a={"src": "sandbox", "phase": "agent", "sb": 0, "rc": 0})
    log.rec("sbx", sb=0, trial="a0000001", t_ask=t, t_up=t, t_ready=t0, t_down0=t1, t_down1=time.time(), ok=True, err=None, n_exec=2,
            in_state="not-installed:no kit", in_bytes=0)  # fmt: skip
    log.close()
    tools._activate(None)
    recs = [json.loads(x) for x in open(os.path.join(cap, "ext", "envsrv-2.jsonl"))]
    chunks = [r for r in recs if r["k"] == "istk"]
    raw = sum(os.path.getsize(os.path.join(cap, "ext", r["file"])) for r in chunks)
    path, manifest, _ = bundle.build_bundle(cap, cap + ".agprof")
    with zipfile.ZipFile(path) as z:
        info = z.getinfo("extra/sbstacks.json")
        K = json.loads(z.read("extra/sbstacks.json"))
        sbx = z.getinfo("extra/sandboxes.json")
    print(f"agent-like rollout: {t1 - t0:.0f} s, {len(chunks)} chunks, {sum(r['n'] for r in chunks)} samples, {raw / 1024:.0f} KB of raw py-spy files; "
          f"CPU of the box and py-spy together {cpu:.1f} s")
    print(f"bundle: extra/sbstacks.json {info.file_size / 1024:.1f} KB, {info.compress_size / 1024:.1f} KB compressed "
          f"({len(K['sb'])} rows, {len(K['stacks'])} stacks, {len(K['frames'])} frames); sandboxes.json {sbx.compress_size} B compressed")
    print("problems:", manifest["capture"]["build_problems"])
    ok = info.compress_size <= 60 * 1024 and not manifest["capture"]["build_problems"]
    print("bundle growth within 60 KB per sampled rollout:", ok)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
