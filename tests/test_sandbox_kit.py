"""
The in-box kit (`capture/sandbox_kit/`) and its parser (`capture/sandbox_parse.py`), in a local subprocess "box": a
temporary directory the kit is installed into with its real install command, real bash, dash and busybox sh, the real
mini-swe-agent `LocalEnvironment`, and every assertion made on what the parser reads back through the real pull command.

    uv run --no-project --with pytest --with mini-swe-agent==2.4.6 env PYTHONPATH=src pytest -q -rA tests/test_sandbox_kit.py
    (or: sbatch tests/kit.sbatch)

Measured overheads are printed (`-rA` shows them).
"""

import json
import os
import re
import shutil
import subprocess
import sys
import textwrap
import time

import pytest

from trl_asyncgrpo_profile.capture import sandbox_parse as sp

BASH = shutil.which("bash")
DASH = shutil.which("dash")
BUSYBOX = shutil.which("busybox")


def sh(cmd, env=None, **kw):
    return subprocess.run(["sh", "-c", cmd], env=env, capture_output=True, **kw)


@pytest.fixture
def kit(tmp_path):
    d = str(tmp_path / "box" / ".agprof")
    out = sh(sp.install_command(d), timeout=10)
    info = sp.parse_install(out.stdout)
    assert info is not None, out
    first_tick(d)
    yield info
    open(os.path.join(d, "stop"), "w").close()
    time.sleep(0.6)


def first_tick(d):
    # busybox `date` has no %N: the poller first spends up to 1.2 s finding when the second turns, then ticks
    t = time.time()
    while time.time() - t < 3 and "\nt " not in "\n" + open(os.path.join(d, "proc.log")).read():
        time.sleep(0.05)


def pull(state, final=False, shell=("sh",)):
    cmd = sp.pull_command(state, final)
    assert cmd.startswith("sh ")
    out = subprocess.run([*shell, "-c", " ".join(shell) + cmd[2:]], capture_output=True)
    return sp.parse_pull(state, out.stdout, final)


def env_with(info, python=False, args=False, **extra):
    env = dict(os.environ)
    env.pop("BASH_ENV", None)
    env.pop("PYTHONPATH", None)
    env.update(sp.agent_env(info, python=python, args=args))
    env.update(extra)
    return env


def by_kind(records, kind, src=None):
    return [r for r in records if r["kind"] == kind and (src is None or r.get("src") == src)]


BUSY = "python3 -c 'import time\nt=time.time()\nwhile time.time()-t<0.3: pass'"
TICK = 0.7  # wait this long after a command: the poller's next tick has seen it gone (its end)


# ---------------------------------------------------------------- install


def test_install_reports_the_box(kit):
    assert kit["d"].endswith("/.agprof") and os.path.isfile(kit["d"] + "/hook.sh")
    assert os.path.isfile(kit["d"] + "/py/sitecustomize.py") and os.path.isfile(kit["d"] + "/rec.sh")
    assert kit["uid"] == os.getuid() and kit["pidns"].startswith("pid:[")
    assert kit["clk_tck"] == os.sysconf("SC_CLK_TCK") and kit["pagesize"] == os.sysconf("SC_PAGE_SIZE")
    assert abs(kit["in_clk"] - time.time()) < 5 and kit["in_pid1"] < time.time()
    assert kit["rec"] > 0 and kit["bash"]
    assert oct(os.stat(kit["d"]).st_mode)[-4:] == "1777"


def test_install_readable_by_another_user_under_umask_077(tmp_path):
    # the install runs as root with root's umask; the agent may be another user, who must read the hook and the module
    out = sh("umask 077; " + sp.install_command(str(tmp_path / "k")), timeout=10)
    try:
        assert sp.parse_install(out.stdout) is not None, out
        for f in ("hook.sh", "py/sitecustomize.py", "rec.sh"):
            assert os.stat(tmp_path / "k" / f).st_mode & 0o444 == 0o444, f
        assert os.stat(tmp_path / "k" / "py").st_mode & 0o555 == 0o555
    finally:
        open(tmp_path / "k" / "stop", "w").close()


def test_install_fails_closed(tmp_path):
    ro = tmp_path / "ro"
    ro.mkdir()
    ro.chmod(0o555)
    out = sh(sp.install_command(str(ro / "x")), timeout=10)
    assert out.returncode == 0 and sp.parse_install(out.stdout) is None
    assert sp.parse_install("") is None and sp.parse_install(b"\xff\x00garbage") is None
    assert sp.parse_install("agprof ok\nd=/tmp/'; rm -rf /\n") is None


# ---------------------------------------------------------------- hook.sh


@pytest.mark.skipif(BASH is None, reason="no bash")
@pytest.mark.parametrize("epoch", [True, False], ids=["epochrealtime", "no-epochrealtime"])
def test_hook_ends_come_from_the_poller(kit, tmp_path, epoch):
    env = env_with(kit)
    if not epoch:  # bash before 5.0 has no EPOCHREALTIME: the hook falls back to /proc/uptime
        pre = os.path.join(kit["d"], "pre.sh")  # the hook itself as BASH_ENV, next to its log (sourced by hand it skips)
        with open(pre, "w") as f:
            f.write("unset EPOCHREALTIME\n" + open(kit["d"] + "/hook.sh").read())
        env["BASH_ENV"] = pre
    t = time.time()
    rcs = [subprocess.run(["bash", "-c", c], env=env).returncode for c in ["/bin/true", "sleep 1.2", "echo hi >/dev/null; exit 3", BUSY]]
    assert rcs == [0, 0, 3, 0]
    time.sleep(TICK)
    state = sp.new_state(kit)
    recs, p = pull(state)
    cmds = sorted(by_kind(recs, "icmd", "sh"), key=lambda r: r["t0"])
    assert p["ok"] and p["bad"] == 0
    assert [(r["name"], r["rc"]) for r in cmds] == [("true", None), ("sleep", None), ("echo", None), ("python3", None)]
    assert all(t - 1 < r["t0"] <= r["t1"] < r["t1_hi"] < time.time() + 1 for r in cmds)
    assert all(r["t1_hi"] - r["t1"] < 0.7 for r in cmds)  # within one tick of the poller (plus its walk)
    sleep = cmds[1]  # seen alive: last seen 0.7 s before it ended at most, seen gone after
    assert 0.5 < sleep["t1"] - sleep["t0"] <= 1.25 and sleep["t1_hi"] - sleep["t0"] >= 1.2 and sleep["u"] is not None
    assert cmds[0]["t1"] == cmds[0]["t0"] and cmds[0]["u"] is None  # never seen: ended before the next tick
    assert all(r["ppid"] == os.getpid() for r in cmds)


@pytest.mark.skipif(BASH is None, reason="no bash")
def test_hook_nested_bash_logs_each_once(kit):
    env = env_with(kit)
    subprocess.run(["bash", "-c", 'bash -c "ls / >/dev/null"; . "$BASH_ENV"; . "$BASH_ENV"; true'], env=env, check=True)
    time.sleep(TICK)
    cmds = by_kind(pull(sp.new_state(kit))[0], "icmd")
    assert sorted(r["name"] for r in cmds) == ["bash", "ls"]
    outer = next(r for r in cmds if r["name"] == "bash")
    inner = next(r for r in cmds if r["name"] == "ls")
    assert inner["ppid"] == outer["pid"] and outer["t0"] <= inner["t0"] <= inner["t1_hi"] <= outer["t1_hi"]  # bash < 5.0: 10 ms stamps


@pytest.mark.skipif(BASH is None, reason="no bash")
def test_hook_logs_the_bash_start_time(kit):
    # the start line ends with the bash's own start time (/proc/<pid>/stat field 22): the poller's key for that process
    out = subprocess.run(["bash", "-c", "cat /proc/$$/stat; true"], env=env_with(kit), capture_output=True, check=True).stdout.decode()
    s, pid, ppid, _, name, born = open(kit["d"] + "/cmd.log").read().split()
    assert (s, pid, ppid, name) == ("s", out.split()[0], str(os.getpid()), "cat") and born == out.rsplit(") ", 1)[1].split()[19]


@pytest.mark.skipif(BASH is None, reason="no bash")
def test_hook_bash_that_execs_a_bash_is_one_command(kit):
    # pi runs `/bin/bash -c <cmd>`: with `bash -c '...'` as the command, the outer bash execs the inner one (same pid,
    # same parent), and both log a start line
    env = env_with(kit)
    subprocess.run(["bash", "-c", "bash -c 'sleep 0.8 & sleep 1.2; wait'"], env=env, check=True)
    time.sleep(TICK)
    recs = pull(sp.new_state(kit))[0]
    cmds = by_kind(recs, "icmd")
    assert [(r["name"], r["rc"], r.get("noend")) for r in cmds] == [("bash", None, None)]
    c = cmds[0]
    assert c["t1"] - c["t0"] <= 1.25 and c["t1_hi"] - c["t0"] >= 1.2
    sleeps = [p for p in by_kind(recs, "iproc") if p["comm"] == "sleep" and p["ppid"] == c["pid"]]
    assert len(sleeps) == 2


def test_poller_keeps_a_process_latest_name(kit):
    # a process that changes its name after the poller first saw it (an exec here; Node's process.title does the same)
    p = subprocess.Popen(["bash", "-c", "sleep 1.2; exec sleep 1"])
    p.wait()
    time.sleep(TICK)
    procs = [r for r in by_kind(pull(sp.new_state(kit))[0], "iproc") if r["pid"] == p.pid]
    assert [r["comm"] for r in procs] == ["sleep"] and procs[0]["t1_hi"] - procs[0]["t0"] >= 2.2


@pytest.mark.skipif(BASH is None, reason="no bash")
def test_hook_chains_the_images_bash_env(tmp_path):
    img = tmp_path / "image_env.sh"
    marker = tmp_path / "marker"
    img.write_text(f"echo sourced >> {marker}\nIMAGE_VAR=from-image\ntest -z image-last-arg\n")
    out = sh(sp.install_command(str(tmp_path / "k")), env={**os.environ, "BASH_ENV": str(img)}, timeout=10)
    info = sp.parse_install(out.stdout)
    first_tick(str(tmp_path / "k"))
    try:
        assert info["bash_env"] == str(img)
        r = subprocess.run(["bash", "-c", 'echo "$IMAGE_VAR"'], env=env_with(info), capture_output=True)
        assert r.stdout == b"from-image\n" and marker.read_text() == "sourced\n"
        # `$?` and PIPESTATUS as the image's BASH_ENV left them, as without the hook (`$_` is not: docs/SANDBOX.md)
        q = ["bash", "-c", 'echo "$? ${PIPESTATUS[*]}"']
        off = subprocess.run(q, env={**env_with(info), "BASH_ENV": str(img)}, capture_output=True)
        on = subprocess.run(q, env=env_with(info), capture_output=True)
        assert on.stdout == off.stdout == b"1 1\n" and on.stderr == off.stderr == b""
        time.sleep(TICK)
        assert [c["name"] for c in by_kind(pull(sp.new_state(info))[0], "icmd")] == ["echo", "echo"]
    finally:
        open(tmp_path / "k" / "stop", "w").close()


@pytest.mark.skipif(BASH is None, reason="no bash")
def test_hook_command_with_its_own_exit_trap_or_exec_has_an_end(kit):
    env = env_with(kit)
    r = subprocess.run(["bash", "-c", "trap 'echo bye' EXIT; exit 2"], env=env, capture_output=True)
    assert r.stdout == b"bye\n" and r.returncode == 2
    subprocess.run(["bash", "-c", "exec /bin/true"], env=env, check=True)
    p = subprocess.Popen(["bash", "-c", "sleep 30"], env=env)  # still running at the final pull
    time.sleep(TICK)
    state = sp.new_state(kit)
    cmds = by_kind(pull(state)[0], "icmd")
    assert sorted(r["name"] for r in cmds) == ["exec", "trap"] and all(r["t1_hi"] and not r.get("noend") for r in cmds)
    cmds = by_kind(pull(state, final=True)[0], "icmd")
    p.kill()
    p.wait()
    assert [(r["name"], r["noend"], r["t1"]) for r in cmds] == [("sleep", True, None)]


@pytest.mark.skipif(BASH is None or DASH is None, reason="needs bash and dash")
def test_dash_and_bash_as_sh_ignore_it(kit, tmp_path):
    env = env_with(kit)
    (tmp_path / "bin").mkdir()
    os.symlink(BASH, tmp_path / "bin" / "sh")
    subprocess.run([DASH, "-c", "/bin/true; true"], env=env, check=True)
    subprocess.run([str(tmp_path / "bin" / "sh"), "-c", "/bin/true; true"], env=env, check=True)
    assert os.path.getsize(kit["d"] + "/cmd.log") == 0


@pytest.mark.skipif(BASH is None, reason="no bash")
def test_hook_is_byte_identical(kit, tmp_path):
    ro = tmp_path / "ro"  # the hook cannot write its log: still silent
    ro.mkdir()
    shutil.copy(kit["d"] + "/hook.sh", ro / "hook.sh")
    ro.chmod(0o555)
    orphan = f"3.2{os.getpid()}"  # a sleep no other test run on this node has
    cases = [
        (["bash", "-c", "python3 -c 'import os; os.kill(os.getpid(), 9)'"], None),  # bash execs the last command:
        (["bash", "-c", "python3 -c 'import os; os.kill(os.getpid(), 11)'"], None),  # rc -9 / -11, no "Killed" line
        (["bash", "-c", "cd /tmp && python3 -c 'import os; os.kill(os.getpid(), 9)'"], None),
        (["bash", "-c", "echo out; echo err >&2; true"], None),
        (["bash", "-c", "echo out; echo err >&2; exit 5"], None),
        (["bash", "-euo", "pipefail", "-c", "echo out; false | true; printf 'x%s' \"$UNSET_VAR\""], None),
        (["bash", "-c", "IFS=,; printf() { echo fake; }; read() { :; }; echo out; exit 7"], None),
        (["timeout", "0.5", "bash", "-c", "echo out; sleep 5"], None),
        (["bash", "-c", f"echo out; sleep {orphan}"], 0.5),  # killed by pid: no orphan, communicate() returns at once
        (["bash", "-c", 'echo "[$_] $?"'], None),  # the hook puts `$_` and `$?` back
    ]
    env_off = env_with(kit)
    env_off.pop("BASH_ENV")
    for argv, timeout in cases:
        outs, took = [], []
        for be in (None, kit["d"] + "/hook.sh", str(ro / "hook.sh")):
            env = dict(env_off) if be is None else dict(env_off, BASH_ENV=be)
            t = time.perf_counter()
            p = subprocess.Popen(argv, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
            try:
                o, e = p.communicate(timeout=timeout)
            except subprocess.TimeoutExpired:
                p.kill()
                o, e = p.communicate()
            took.append(time.perf_counter() - t)
            left = subprocess.run(["pgrep", "-f", f"^sleep {orphan}$"], capture_output=True).stdout
            subprocess.run(["pkill", "-f", f"^sleep {orphan}$"])
            outs.append((o, re.sub(rb"line 1: \d+ Killed", b"line 1: <pid> Killed", e), p.returncode, left))  # bash < 5.1: the child's pid
        # bash < 5.1 does not exec the last command of a list, hooked or not: then the orphan holds the pipe in all three
        assert timeout is None or all(x < max(timeout, took[0]) + 0.4 for x in took), (argv, took)
        assert outs[0] == outs[1] == outs[2], (argv, outs)
        assert outs[1][3] == b"", (argv, "a command outlived its bash")
    time.sleep(TICK)
    cmds = by_kind(pull(sp.new_state(kit), final=True)[0], "icmd")
    assert len(cmds) >= len(cases) and all(r["t1_hi"] and r["rc"] is None for r in cmds)


@pytest.mark.skipif(BASH is None, reason="no bash")
def test_hook_overhead_per_bash_c(kit):
    n = 300
    env_on, env_off = env_with(kit), env_with(kit)
    env_off.pop("BASH_ENV")
    loop = f"for i in $(seq {n}); do bash -c /bin/true; done"
    best = {}
    for _ in range(3):
        for name, env in (("off", env_off), ("on", env_on)):
            t = time.perf_counter()
            subprocess.run(["bash", "-c", loop], env=env, check=True)
            best[name] = min(best.get(name, 1e9), (time.perf_counter() - t) / n * 1e3)
    extra = best["on"] - best["off"]
    print(f"hook.sh: bash -c /bin/true {best['off']:.3f} ms plain, {best['on']:.3f} ms hooked, +{extra:.3f} ms per call")
    assert extra <= 2.0


@pytest.mark.skipif(BASH is None, reason="no bash")
def test_hook_command_text_only_on_opt_in(kit):
    secret = "echo TOKEN=hf_abc123 /home/u/private" + "x" * 200
    subprocess.run(["bash", "-c", secret + " >/dev/null"], env=env_with(kit), check=True)
    raw = open(kit["d"] + "/cmd.log").read()
    assert "TOKEN" not in raw and "private" not in raw
    subprocess.run(["bash", "-c", secret + " >/dev/null"], env=env_with(kit, args=True), check=True)
    time.sleep(TICK)
    off, on = sorted(by_kind(pull(sp.new_state(kit, args=True))[0], "icmd"), key=lambda r: r["t0"])  # records come in the order the commands ended
    assert "args" not in off and on["args"] == secret[:120]
    assert all("args" not in r for r in by_kind(pull(sp.new_state(kit))[0], "icmd"))  # the host did not opt in: dropped


# ---------------------------------------------------------------- Python hook


AGENT = """
import json, os, subprocess, sys, threading, time
from subprocess import Popen, run, PIPE
calls = []
def note(rc): calls.append(rc)
note(run("ls / >/dev/null", shell=True).returncode)
note(run(["true"]).returncode)
note(run("exit 3", shell=True).returncode)
note(run([sys.executable, "-c", "import time\\nt=time.time()\\nwhile time.time()-t<0.4: pass"]).returncode)
p = Popen(["sleep", "0.2"])
while p.poll() is None: time.sleep(0.01)
note(p.returncode)
with Popen(["sh", "-c", "exit 4"]) as p: pass
note(p.returncode)
try: run(["sleep", "5"], timeout=0.3)
except subprocess.TimeoutExpired: note(-9)
try: Popen(["/nonexistent/prog"])
except FileNotFoundError: note("fnf")
child = run([sys.executable, "-c", "import os,sys; print(os.environ.get('PYTHONPATH')); print(getattr(sys.modules.get('sitecustomize'), '__file__', None))"], stdout=PIPE, text=True).stdout.split()
note(0)
ts = [threading.Thread(target=lambda: run(["sleep", "0.1"])) for _ in range(3)]
[t.start() for t in ts]; [t.join() for t in ts]
pid = os.fork()
if pid == 0:
    run(["true"]); os._exit(0)
os.waitpid(pid, 0)
print(json.dumps({"calls": calls, "child": child, "hooked": "agprof" in open(sys.modules["sitecustomize"].__file__).read()}))
"""


def test_python_hook_logs_every_subprocess(kit, tmp_path):
    image = tmp_path / "image_site"  # the image's own sitecustomize, on the image's PYTHONPATH
    image.mkdir()
    (image / "sitecustomize.py").write_text(f"open({str(tmp_path / 'chained')!r}, 'a').write('x')\n")
    info = dict(kit, pythonpath=str(image))
    (tmp_path / "agent.py").write_text(AGENT)
    r = subprocess.run([sys.executable, str(tmp_path / "agent.py")], env=env_with(info, python=True), capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    out = json.loads(r.stdout.splitlines()[-1])
    assert out["hooked"] and out["calls"] == [0, 0, 3, 0, 0, 4, -9, "fnf", 0]
    assert out["child"] == [str(image), str(image / "sitecustomize.py")]  # child: the image's value and module only
    assert (tmp_path / "chained").read_text() == "xxx"  # the agent and its two Python children each ran the image's own
    cmds = by_kind(pull(sp.new_state(kit))[0], "icmd", "py")
    assert [(c["name"], c["rc"]) for c in cmds[:7]] == [
        ("ls", 0), ("true", 0), ("exit", 3), (os.path.basename(sys.executable), 0), ("sleep", 0), ("sh", 4), ("sleep", -9),
    ]  # fmt: skip
    assert len(cmds) == 7 + 1 + 3  # no line for the failed Popen, none from the forked copy
    busy = cmds[3]
    assert busy["u"] >= 0.35 and 0.38 < busy["t1"] - busy["t0"] < 0.8
    assert 0.29 < cmds[6]["t1"] - cmds[6]["t0"] < 0.6
    threaded = cmds[-3:]
    assert all(c["name"] == "sleep" and c["rc"] == 0 for c in threaded)
    assert sum(c["u"] is None for c in threaded) >= 1  # CPU left to the poller when children overlapped
    assert len({c["ppid"] for c in cmds}) == 1


def test_python_hook_fails_closed(kit, tmp_path):
    ro = tmp_path / "ro"
    (ro / "py").mkdir(parents=True)
    shutil.copy(kit["d"] + "/py/sitecustomize.py", ro / "py" / "sitecustomize.py")
    ro.chmod(0o555)
    code = "import subprocess,sys; r=subprocess.run(['sh','-c','echo out; echo err >&2; exit 6'],capture_output=True); print(r)"
    outs = [
        subprocess.run([sys.executable, "-c", code], env=env_with(dict(kit, d=d), python=True), capture_output=True)
        for d in (kit["d"], str(ro))
    ]
    plain = subprocess.run([sys.executable, "-c", code], env=env_with(kit), capture_output=True)
    assert outs[0].stdout == outs[1].stdout == plain.stdout and outs[0].stderr == outs[1].stderr == plain.stderr == b""


ASYNC_AGENT = """
import asyncio, inspect, json, os, subprocess, sys
async def a():
    p = await asyncio.create_subprocess_exec("true")
    await p.wait()
asyncio.run(a())  # reaped by asyncio's child watcher, never by Popen.wait or poll
for _ in range(3):
    subprocess.run([sys.executable, "-c", "import time\\nt=time.time()\\nwhile time.time()-t<0.2: pass"])
p = subprocess.Popen("ls / >/dev/null", -1, None, None, None, None, None, True, True)  # shell=True as a positional
p.wait()
print(json.dumps({"sig": str(inspect.signature(subprocess.Popen)), "pp": os.environ.get("PYTHONPATH")}))
"""


def test_python_hook_after_asyncio_and_public_signature(kit, tmp_path):
    (tmp_path / "agent.py").write_text(ASYNC_AGENT)
    plain = subprocess.run([sys.executable, "-c", "import inspect, subprocess; print(inspect.signature(subprocess.Popen))"],
                           env=env_with(kit), capture_output=True, text=True).stdout.strip()  # fmt: skip
    info = dict(kit, pythonpath=":" + str(tmp_path))  # an empty entry (the current directory) stays
    r = subprocess.run([sys.executable, str(tmp_path / "agent.py")], env=env_with(info, python=True), capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    out = json.loads(r.stdout.splitlines()[-1])
    assert out["sig"] == plain and out["pp"] == ":" + str(tmp_path)
    cmds = sorted(by_kind(pull(sp.new_state(kit), final=True)[0], "icmd", "py"), key=lambda c: c["t0"])
    busy = [c for c in cmds if c["name"] == os.path.basename(sys.executable)]
    assert [c["name"] for c in cmds] == ["true"] + [busy[0]["name"]] * 3 + ["ls"]
    assert len(busy) == 3 and all(c["u"] is not None and c["u"] >= 0.15 for c in busy)  # the asyncio child does not count


def test_python_hook_in_mini_swe_agent(kit, tmp_path):
    pytest.importorskip("minisweagent")
    image = tmp_path / "image_site"
    image.mkdir()
    (image / "sitecustomize.py").write_text(f"open({str(tmp_path / 'chained')!r}, 'a').write('x')\n")
    script = textwrap.dedent(f"""
        import json, sys, time
        from minisweagent.environments.local import LocalEnvironment
        env = LocalEnvironment()
        cmds = ["ls /", "cat /etc/hostname", "exit 3", "{sys.executable} -c 'import time\\nt=time.time()\\nwhile time.time()-t<0.4: pass'",
                "{sys.executable} -c 'import os,sys; print(os.environ.get(\\"PYTHONPATH\\"), sys.modules[\\"sitecustomize\\"].__file__)'"]
        res = [env.execute({{"command": c}}) for c in cmds]
        n = 200; t = time.perf_counter()
        for _ in range(n): env.execute({{"command": "true"}})
        print(json.dumps({{"rc": [r["returncode"] for r in res], "child": res[-1]["output"].split(), "ms": (time.perf_counter() - t) / n * 1e3}}))
    """)
    runs = {}
    for name, env in (("off", env_with(dict(kit, pythonpath=str(image)))), ("on", env_with(dict(kit, pythonpath=str(image)), python=True))):
        if name == "off":
            env["PYTHONPATH"] = str(image)
        r = subprocess.run([sys.executable, "-c", script], env=env, capture_output=True, text=True, cwd=tmp_path)
        assert r.returncode == 0, r.stderr
        runs[name] = json.loads(r.stdout.splitlines()[-1])
    on = runs["on"]
    assert on["rc"] == [0, 0, 3, 0, 0] and on["child"] == [str(image), str(image / "sitecustomize.py")]
    cmds = by_kind(pull(sp.new_state(kit))[0], "icmd", "py")
    assert len(cmds) == 5 + 200
    assert [(c["name"], c["rc"]) for c in cmds[:3]] == [("ls", 0), ("cat", 0), ("exit", 3)]
    assert cmds[3]["u"] >= 0.35
    extra = on["ms"] - runs["off"]["ms"]
    print(f"Python hook: execute('true') {runs['off']['ms']:.3f} ms plain, {on['ms']:.3f} ms hooked, {extra:+.3f} ms per call")
    assert extra <= 0.2


# ---------------------------------------------------------------- rec.sh


@pytest.mark.parametrize("shell", [pytest.param("dash", id="dash"), pytest.param("busybox", id="busybox")])
def test_poller_under_posix_shells(tmp_path, shell):
    if shutil.which(shell) is None:
        pytest.skip(f"no {shell} on this node")
    argv = [shell] if shell == "dash" else [shell, "sh"]
    out = subprocess.run(argv + ["-c", sp.install_command(str(tmp_path / "k")).replace("setsid sh ", f"setsid {' '.join(argv)} ")],
                         capture_output=True, timeout=10)  # fmt: skip
    info = sp.parse_install(out.stdout)
    assert info is not None, out
    try:
        check_poller(info, argv)
    finally:
        open(tmp_path / "k" / "stop", "w").close()


def check_poller(info, argv):
    state = sp.new_state(info)
    t = time.time()
    p = subprocess.Popen(["sleep", "1.2"])
    time.sleep(0.3)
    recs, pl = pull(state, shell=argv)
    assert pl["ok"] and pl["rec"] and pl["bad"] == 0
    p.wait()
    t_end = time.time()
    time.sleep(1.2)
    recs, pl = pull(state, final=True, shell=argv)
    assert pl["ok"] and pl["bad"] == 0
    row = next(r for r in recs if r["kind"] == "iproc" and r["pid"] == p.pid)
    assert row["comm"] == "sleep" and row["ppid"] == os.getpid()
    assert abs(row["t0"] - t) < 0.05  # from starttime: exact to a tick plus the clock bound
    assert row["t1"] <= t_end + 0.05 and t_end - 0.6 < row["t1"] and row["t1"] < row["t1_hi"] <= row["t1"] + 0.8
    assert row["rss"] > 0 and "open" not in row
    me = [r for r in recs if r["kind"] == "iproc" and r["pid"] == os.getpid()]
    assert me and me[0]["open"] and me[0]["t1_hi"] is None  # still running at the final pull
    time.sleep(0.7)
    assert not os.path.exists(f"/proc/{info['rec']}") or open(f"/proc/{info['rec']}/stat").read().split()[2] == "Z"


@pytest.mark.parametrize("n", [10, 50])
def test_poller_cpu(tmp_path, n):
    sleepers = [subprocess.Popen(["sleep", "100"]) for _ in range(n)]
    try:
        info = sp.parse_install(sh(sp.install_command(str(tmp_path / "k")), timeout=10).stdout)
        rp = info["rec"]
        time.sleep(1)
        f0 = open(f"/proc/{rp}/stat").read().rsplit(") ", 1)[1].split()
        time.sleep(20)
        f1 = open(f"/proc/{rp}/stat").read().rsplit(") ", 1)[1].split()
        ticks = sum(int(f1[i]) - int(f0[i]) for i in (11, 12, 13, 14))  # utime stime cutime cstime: incl. sleep children
        own = 0
        for d in os.listdir("/proc"):
            try:
                own += d.isdigit() and os.stat(f"/proc/{d}").st_uid == os.getuid()
            except FileNotFoundError:  # a process that exited while we listed them
                pass
        pct = ticks / os.sysconf("SC_CLK_TCK") / 20 * 100
        print(f"rec.sh at 0.5 s: {pct:.2f} % of one core with {n} sleepers ({own} processes of this uid visible)")
        assert pct <= 5
    finally:
        for s in sleepers:
            s.kill()
            s.wait()
        open(tmp_path / "k" / "stop", "w").close()


# ---------------------------------------------------------------- parser


def fake_state():
    return sp.new_state({"d": "/tmp/.agprof", "clk_tck": 100, "pagesize": 4096, "_off": (1000.0, 1000.0)})


def dump(cmd=b"", py=b"", proc=b"", live=None, offs=(0, 0, 0), end=True):
    out = b"== clock 50.00 1050.00 50.00\n== rec 9 1\n"
    for name, body, o in (("cmd.log", cmd, offs[0]), ("py.log", py, offs[1]), ("proc.log", proc, offs[2])):
        out += f"== {name} {o} {len(body)}\n".encode() + body + b"\n"
    if live is not None:
        out += f"== live 0 {len(live)}\n".encode() + live + b"\n"
    return out + (b"== end\n" if end else b"")


GOOD_CMD = b"s 10 1 1050.000001 ls\ns 12 1 1050.2 cat\n"
GOOD_PROC = (b"n 40.00 11 10 3900 sleep\nx 45.50 11 3900 45.00 120 7 300\ng 45.00 2000000 500000 3 1048576 2097152 1\n"
             b"n 50.00 10 1 4999 ls\nx 50.50 10 4999 50.00 1 2 30\nt 50.50 50.52\n")  # fmt: skip


def test_parser_reads_good_lines():
    recs, p = sp.parse_pull(fake_state(), dump(GOOD_CMD, b"s 20 5 1050.1 grep\ne 20 1050.2 -9 0.01 -\n", GOOD_PROC))
    assert p == {"ok": True, "in_clk": 1050.0, "in_res": 1e-6, "bytes": p["bytes"], "rec": True, "bad": 0}
    py, proc, res, cmd, cmd_proc, cat = recs
    # seen alive by the poller (its pid, born before its start line): last seen (not before its start), then seen gone
    assert cmd == {"kind": "icmd", "src": "sh", "pid": 10, "ppid": 1, "t0": 1050.000001, "name": "ls", "t1": 1050.000001,
                   "t1_hi": 1050.51, "rc": None, "u": 0.01, "s": 0.02}  # fmt: skip
    assert cmd_proc["kind"] == "iproc" and cmd_proc["pid"] == 10
    # never seen: gone at the first tick after its start
    assert cat == {"kind": "icmd", "src": "sh", "pid": 12, "ppid": 1, "t0": 1050.2, "name": "cat", "t1": 1050.2, "t1_hi": 1050.53,
                   "rc": None, "u": None, "s": None}  # fmt: skip
    assert py["rc"] == -9 and py["u"] == 0.01 and py["s"] is None and py["src"] == "py"
    assert proc == {"kind": "iproc", "pid": 11, "ppid": 10, "comm": "sleep", "t0": 1039.0, "t1": 1045.0, "t1_hi": 1045.51,
                    "u": 1.2, "s": 0.07, "rss": 300 * 4096}  # fmt: skip
    assert res == {"kind": "ires", "t": 1045.0, "cpu": 2.0, "thr": 0.5, "nthr": 3, "mem": 1048576, "peak": 2097152, "oom": 1}


def test_parser_brackets_an_end_with_the_clock_interval_edges():
    # epoch - uptime is known to [999.99, 1000.0] and uptime is cut to 10 ms: last seen at 50.00 can mean 1049.99 at
    # the earliest, gone by 50.50 can mean 1050.51 at the latest, so a real end anywhere in between is inside the bracket
    state = sp.new_state({"d": "/tmp/.agprof", "clk_tck": 100, "pagesize": 4096, "_off": (999.99, 1000.0)})
    proc = b"n 49.50 10 1 4990 sleep\nx 50.50 10 4990 50.00 0 0 30\nn 49.90 11 10 4990 cat\nx 50.40 11 4990 49.90 0 0 1\n"
    recs, _ = sp.parse_pull(state, dump(b"s 10 1 1049.9 sleep\n", b"", proc))
    cmd = by_kind(recs, "icmd")[0]
    assert (cmd["t1"], cmd["t1_hi"]) == (1049.99, 1050.51)
    # seen only at the tick it started in: its last sighting is not put before its start
    cat = next(r for r in by_kind(recs, "iproc") if r["pid"] == 11)
    assert cat["t1"] == cat["t0"] == 1049.895 and cat["t1_hi"] == 1050.41


def test_parser_tells_a_reused_pid_by_its_start_time():
    # two commands of one parent get pid 10 in one pull (ls born 40.00 s, cat 45.00 s): each its own end and CPU
    cmd = b"s 10 1 1040.001 ls 4000\ns 10 1 1045.001 cat 4500\n"
    proc = (b"n 40.20 10 1 4000 ls\nx 40.70 10 4000 40.20 1 1 30\nt 40.70 40.71\n"
            b"n 45.20 10 1 4500 cat\nx 46.20 10 4500 45.70 50 2 30\nt 46.20 46.21\n")  # fmt: skip
    cmds = by_kind(sp.parse_pull(fake_state(), dump(cmd, proc=proc), final=True)[0], "icmd")
    assert [(c["name"], c["t0"], c["t1"], c["t1_hi"], c["u"], c.get("noend")) for c in cmds] == [
        ("ls", 1040.001, 1040.2, 1040.71, 0.01, None), ("cat", 1045.001, 1045.7, 1046.21, 0.5, None)]
    # a bash that execs a bash: the same pid and start time twice is one command, whatever the parent
    cmds = by_kind(sp.parse_pull(fake_state(), dump(b"s 10 1 1040.001 bash 4000\ns 10 7 1040.01 ls 4000\n", proc=proc.split(b"n 45.20")[0]), final=True)[0], "icmd")
    assert [(c["name"], c["t1_hi"]) for c in cmds] == [("bash", 1040.71)]


@pytest.mark.parametrize("born", [b" 4000", b""], ids=["start-time", "no-start-time"])
def test_parser_does_not_end_a_command_with_an_older_process(born):
    # an older process with pid 10 (born 30.00 s) is gone as the bash with that pid starts (stamped 40.00 s): the
    # bash's end and CPU are its own. A start line without a start time (an older kit) is told apart by its stamp.
    cmd = b"s 10 1 1040.000 make" + born + b"\n"
    proc = (b"n 30.00 10 1 3000 oldproc\nt 30.00 30.01\n"
            b"x 40.20 10 3000 39.70 900 100 30\nn 40.20 10 1 4000 make\nx 48.20 10 4000 47.70 300 30 30\nt 48.20 48.21\n")
    cmds = by_kind(sp.parse_pull(fake_state(), dump(cmd, proc=proc), final=True)[0], "icmd")
    assert [(c["name"], c["t1"], c["t1_hi"], c["u"], c["s"]) for c in cmds] == [("make", 1047.7, 1048.21, 3.0, 0.3)]


def test_parser_reads_uptime_stamps_through_the_pollers_clock_line():
    # busybox: the install and the pulls read whole seconds (a 1 s wide bound), the poller's `c` line found the second
    # turning. A bash < 5.0 stamp (`u<uptime>`) in the same pull is read through the `c` line, not the 1 s bound.
    state = sp.new_state({"d": "/tmp/.agprof", "clk_tck": 100, "pagesize": 4096, "_off": (999.5, 1000.5)})
    out = dump(b"s 10 1 u50.00 sleep 4990\n", proc=b"c 49.98 1050.000000 50.00\nn 50.10 10 1 4990 sleep\n")
    recs, _ = sp.parse_pull(state, out.replace(b"== clock 50.00 1050.00 50.00", b"== clock 50.00 1050 50.00"), final=True)
    assert abs(by_kind(recs, "icmd")[0]["t0"] - 1050.005) < 0.001


def test_parser_survives_hostile_dumps():
    state = fake_state()
    garbage = b"\x00\xff\xfe binary \x1b[31m\n" * 1000 + b"s x y z\ne 1 2\n" + b"n 1 2 3 4 " + b"A" * 5000 + b"\n"
    forged = (b"n 40.00 12 1 100 ev il\nn 40.00 13 1 100 $(rm -rf /)\nn 40.00 14 1 100 \xe2\x9c\x93\n== proc.log 0 5\n"
              b"n 40.00 15 1 100 ok\nn 40.00 16 1 100 $(reboot)\nn 40.00 17 1 100 ../../etc\n")
    big = b"s 1 1 1.0 a\n" * (10 * 1024 * 1024 // 12)  # 10 MB
    cases = [
        None, 12, "", b"", b"\xff" * 100, b"== clock\n", dump(end=False), dump(garbage, garbage, garbage),
        dump(proc=forged), dump(cmd=big), dump(cmd=b"s 1 2 1050.1 ok"), dump(cmd=GOOD_CMD)[:-30],
        dump(cmd=GOOD_CMD).replace(b"== cmd.log 0 ", b"== cmd.log 0 9"), dump(cmd=GOOD_CMD).decode().replace("ls", "lé"),
        dump(cmd=b"s 10 1 1050.000001 ls\n", proc=b"x 50.5 10 99999999999999999999999 1 2 3 4\nt 99999999999999 1\n"),
    ]  # fmt: skip
    for out in cases:
        t = time.perf_counter()
        recs, p = sp.parse_pull(state, out, final=True)
        assert time.perf_counter() - t < 30
        for r in recs:
            assert r["kind"] in ("icmd", "iproc", "ires")
            for k in ("name", "comm"):
                assert r.get(k) is None or sp._NAME.fullmatch(r[k])
    forged_recs, _ = sp.parse_pull(fake_state(), dump(proc=forged), final=True)
    assert sorted((r["pid"], r["comm"]) for r in forged_recs) == [(14, None), (15, "ok"), (16, None), (17, None)]
    assert state["dropped"] > 0


def test_parser_reads_incrementally():
    state = fake_state()
    recs, p = sp.parse_pull(state, dump(b"s 10 1 1050.0 ls\ns 11 1 10", proc=b"t 49.9 49.95\n"))
    assert recs == [] and state["off"][0] == len(b"s 10 1 1050.0 ls\n")  # the cut line is read whole next time
    rest = b"s 11 1 1050.1 cat\n"
    recs, p = sp.parse_pull(state, dump(rest, proc=b"t 50.5 50.52\n", offs=(state["off"][0], 0, 14)))
    assert [(r["pid"], r["t1_hi"]) for r in recs] == [(10, 1050.53), (11, 1050.53)]
    assert state["off"][0] == len(b"s 10 1 1050.0 ls\n") + len(rest)
    assert sp.pull_command(state) == f"sh /tmp/.agprof/rec.sh pull {state['off'][0]} 0 {state['off'][2]} {sp.MAX_PULL}"
    assert sp.pull_command(state, final=True).endswith(" final")
    recs, p = sp.parse_pull(state, dump(b"s 13 1 1051.0 cat\n", proc=b"n 40.00 13 10 3900 cat\n", offs=(state["off"][0], 0, 0),
                                        live=b"l 13 3900 49.50 3 1 10\nl 13 39"), final=True)  # fmt: skip
    icmd, iproc = by_kind(recs, "icmd"), by_kind(recs, "iproc")
    assert icmd[0]["noend"] and iproc[0]["open"] and iproc[0]["t1"] == 1049.5 and iproc[0]["t1_hi"] is None


# ---------------------------------------------------------------- end to end


SCRIPTED_AGENT = """
import subprocess, sys
calls = [("ls", "ls / >/dev/null", True, 0), ("cat", "cat /etc/hostname >/dev/null", True, 0), ("exit", "exit 3", True, 3),
         (None, [sys.executable, "-c", "import time\\nt=time.time()\\nwhile time.time()-t<2: pass"], False, 0),
         ("bash", ["bash", "-c", "grep -c root /etc/passwd >/dev/null"], False, 0), ("bash", ["bash", "-c", "false"], False, 1),
         ("bash", ["bash", "-c", "sleep 0.3; exit 7"], False, 7), ("true", ["true"], False, 0)]
for name, cmd, shell, rc in calls:
    assert subprocess.run(cmd, shell=shell).returncode == rc
"""


@pytest.mark.skipif(BASH is None, reason="no bash")
def test_end_to_end_scripted_agent(kit, tmp_path):
    (tmp_path / "agent.py").write_text(SCRIPTED_AGENT)
    state = sp.new_state(kit)
    env = env_with(kit, python=True)
    agent = subprocess.Popen(["bash", "-c", f"set -o pipefail; {sys.executable} {tmp_path / 'agent.py'} 2>&1 | cat"], env=env)
    records = []
    while agent.poll() is None:  # the host's periodic pulls, run while the agent runs
        records += pull(state)[0]
        time.sleep(0.7)
    assert agent.returncode == 0
    recs, p = pull(state, final=True)
    records += recs
    assert p["ok"] and state["bad"] == 0
    py = by_kind(records, "icmd", "py")
    names = ["ls", "cat", "exit", os.path.basename(sys.executable), "bash", "bash", "bash", "true"]
    assert [(r["name"], r["rc"]) for r in py] == list(zip(names, [0, 0, 3, 0, 0, 1, 7, 0]))
    sh_cmds = by_kind(records, "icmd", "sh")
    agent_sh = next(r for r in sh_cmds if r["name"] == "set")  # the agent exec itself, as Harbor sends it
    assert agent_sh["ppid"] == os.getpid() and agent_sh["t1_hi"] >= max(r["t1"] for r in py)
    tools = sorted((r for r in sh_cmds if r is not agent_sh), key=lambda r: (r["t0"], r["pid"]))  # bash < 5.0: 10 ms stamps
    assert [(r["name"], r["rc"]) for r in tools] == [("grep", None), ("false", None), ("sleep", None)]
    assert all(t["pid"] == p_["pid"] for t, p_ in zip(tools, py[4:7]))  # the same bash, seen by both hooks
    busy = py[3]
    row = next(r for r in by_kind(records, "iproc") if r["pid"] == busy["pid"])
    assert abs(row["t0"] - busy["t0"]) < 0.03 and busy["t1"] - 0.55 < row["t1"] <= busy["t1"] + 0.02
    assert row["u"] >= 1.4 and busy["u"] >= 1.8  # the row's CPU is as of its last tick
    print(f"end to end: {len(py)} py icmd, {len(sh_cmds)} sh icmd, {len(by_kind(records, 'iproc'))} iproc, busy row t0 "
          f"{(row['t0'] - busy['t0']) * 1e3:+.1f} ms from its icmd")  # fmt: skip
