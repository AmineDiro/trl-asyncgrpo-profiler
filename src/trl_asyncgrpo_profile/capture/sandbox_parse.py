"""
The in-box kit (`sandbox_kit/`) from the host's side: the install command, the env vars for the agent run, the pull
command and a strict parser of what comes back. Stdlib only. Nothing here raises on what a sandbox prints: a line that
does not match its fixed format is counted and dropped, names are kept only when they match `[A-Za-z0-9._+-]{1,32}`.

    info = parse_install(exec(install_command()).stdout)       # None: not installed
    env = agent_env(info, python=True)                          # merged into the agent-run exec only
    state = new_state(info)
    records, pull = parse_pull(state, exec(pull_command(state)).stdout)          # every 30 s
    records, pull = parse_pull(state, exec(pull_command(state, final=True)).stdout, final=True)   # before stop

Records are dicts with `kind` in `icmd`, `iproc`, `ires`, times in the box's epoch seconds, CPU in seconds, RSS in
bytes. The caller adds `sb`.
"""

import functools
import os
import re
import shlex
from pathlib import Path

KIT = Path(__file__).parent / "sandbox_kit"
MAX_PULL = 2 << 20  # bytes per file per pull: at most 6 MB of logs per pull
MAX_LINES = 200_000  # per sandbox
MAX_OPEN = 20_000  # started and not yet ended, per log
BORN_S = 1.0  # a bash logs its start line within this long of its birth (a start line without a start time only)
_EOF = "__AGPROF_KIT_EOF__"
_CHAIN = "# agprof: the image's own BASH_ENV\n"  # hook.sh's line after which the install sources it, in place of the rest

_INT = r"-?\d{1,19}"
_T = r"u?\d{1,12}(?:[.,]\d{1,9})?"
_F = r"\d{1,12}(?:\.\d{1,9})?"
_NAME = re.compile(r"[A-Za-z0-9._+-]{1,32}")
_LINE = {
    ("cmd", "s"): re.compile(rf"s (\d{{1,10}}) (\d{{1,10}}) ({_T}) (\S{{1,32}})(?: (\d{{1,15}}|-))?"),
    ("py", "s"): re.compile(rf"s (\d{{1,10}}) (\d{{1,10}}) ({_F}) (\S{{1,32}})"),
    ("py", "e"): re.compile(rf"e (\d{{1,10}}) ({_F}) ({_INT}) ({_F}|-) ({_F}|-)"),
    ("a", "a"): re.compile(r"a (\d{1,10}) ([ -~]{0,120})"),
    ("proc", "n"): re.compile(rf"n ({_F}) (\d{{1,10}}) (\d{{1,10}}) (\d{{1,15}}) (\S{{1,32}})"),
    ("proc", "r"): re.compile(rf"r ({_F}) (\d{{1,10}}) (\d{{1,15}}) (\S{{1,32}})"),
    ("proc", "x"): re.compile(rf"x ({_F}) (\d{{1,10}}) (\d{{1,15}}) ({_F}) (\d{{1,15}}) (\d{{1,15}}) (\d{{1,15}})"),
    ("proc", "c"): re.compile(rf"c ({_F}) ({_F}) ({_F})"),
    ("proc", "g"): re.compile(rf"g ({_F})" + r" (\d{1,20}|-)" * 6),
    ("proc", "t"): re.compile(rf"t ({_F}) ({_F})"),
    ("live", "l"): re.compile(rf"l (\d{{1,10}}) (\d{{1,15}}) ({_F}) (\d{{1,15}}) (\d{{1,15}}) (\d{{1,15}})"),
}
_CLOCK = re.compile(rf"^c ({_F}) ({_F}) ({_F})$".encode(), re.M)
_INSTALL = {
    "d": re.compile(r"/[A-Za-z0-9._/+-]{1,200}"),
    "uid": re.compile(r"\d{1,10}"),
    "pidns": re.compile(r"pid:\[\d{1,20}\]"),
    "clock": re.compile(rf"{_F} {_F} {_F}"),
    "btime": re.compile(r"\d{1,12}"),
    "pid1": re.compile(r"\d{1,15}"),
    "clk_tck": re.compile(r"\d{1,6}"),
    "pagesize": re.compile(r"\d{1,9}"),
    "cg_own": re.compile(r"[01]"),
    "rec": re.compile(r"\d{1,10}"),
    "bash": re.compile(r"/[A-Za-z0-9._/+-]{1,200}"),
    "pythonpath": re.compile(r"[ -~]{0,4096}"),
    "bash_env": re.compile(r"[ -~]{0,4096}"),
}


@functools.lru_cache(maxsize=None)
def _kit(name):
    """A kit file's text, read once per process (install_command runs on the OpenEnv server's loop at every start)."""
    return (KIT / name).read_text()


def install_command(d=None, tag=None):
    """
    One `sh` script for one exec, as root, right after the sandbox starts: writes the kit into `d` (default
    `/tmp/.agprof-<tag>`, or `$HOME/.agprof-<tag>` when `/tmp` is not writable; the tag keeps two boxes that share a
    `/tmp` apart) with umask 022, so an agent user other than root can read it, makes `hook.sh` source the image's
    own `BASH_ENV` so it still runs, starts the poller in its own session, and prints the facts [`parse_install`] reads. Returns in well under a second.
    """
    sfx = f"-{tag}" if tag and re.fullmatch(r"[A-Za-z0-9]{1,16}", tag) else ""
    dirs = shlex.quote(d) if d else f'/tmp/.agprof{sfx} "${{HOME:-/root}}/.agprof{sfx}"'

    def cat(dest, text, mode=">"):
        assert _EOF not in text
        return f"cat {mode} \"$D/{dest}\" <<'{_EOF}'\n{text}{'' if text.endswith(chr(10)) else chr(10)}{_EOF}\n"

    head, mark, tail = _kit("hook.sh").partition(_CHAIN)
    assert mark
    return f"""umask 022
D=
for c in {dirs}; do mkdir -p "$c/py" 2>/dev/null && [ -w "$c" ] && D=$c && break; done
[ -n "$D" ] || {{ echo 'agprof no-dir'; exit 0; }}
{cat("py/sitecustomize.py", _kit("sitecustomize.py"))}{cat("rec.sh", _kit("rec.sh"))}{cat("hook.sh", head + mark)}chain=
if [ -n "${{BASH_ENV-}}" ] && [ "$BASH_ENV" != "$D/hook.sh" ]; then
  case $BASH_ENV in *"'"*) ;; *) chain=$BASH_ENV ;; esac
fi
if [ -n "$chain" ]; then printf '{{ builtin unset -v __agprof_u __agprof_w __agprof_t __agprof_s; }} 2>/dev/null\\n. %s\\n' "'$chain'" >> "$D/hook.sh"
else {cat("hook.sh", tail, ">>")}fi
: >> "$D/cmd.log"; : >> "$D/py.log"; : >> "$D/proc.log"
chmod 1777 "$D" 2>/dev/null; chmod 755 "$D/py" 2>/dev/null; chmod 666 "$D/cmd.log" "$D/py.log" 2>/dev/null
cg=0
[ "$(cat /proc/self/cgroup 2>/dev/null)" = "0::/" ] && [ -r /sys/fs/cgroup/cpu.stat ] && [ -r /sys/fs/cgroup/memory.current ] && cg=1
echo "agprof ok"
echo "d=$D"
echo "uid=$(id -u 2>/dev/null)"
echo "pidns=$(readlink /proc/self/ns/pid 2>/dev/null)"
read -r u1 _ < /proc/uptime; ep=$(date +%s.%N 2>/dev/null); case $ep in *[!0-9.]* | *. | '') ep=$(date +%s) ;; esac; read -r u2 _ < /proc/uptime
echo "clock=$u1 $ep $u2"
while read -r k v _; do [ "$k" = btime ] && echo "btime=$v"; done < /proc/stat
s1=; read -r s1 2>/dev/null < /proc/1/stat; set -- ${{s1##*) }}; echo "pid1=${{20-}}"
echo "clk_tck=$(getconf CLK_TCK 2>/dev/null || echo 100)"
echo "pagesize=$(getconf PAGESIZE 2>/dev/null || echo 4096)"
echo "cg_own=$cg"
echo "bash=$(command -v bash 2>/dev/null)"
printf 'pythonpath=%s\\n' "${{PYTHONPATH-}}"
printf 'bash_env=%s\\n' "${{BASH_ENV-}}"
rp=; read -r rp 2>/dev/null < "$D/rec.pid"
if [ -z "$rp" ] || [ ! -d "/proc/$rp" ]; then
  rm -f "$D/stop" "$D/done"
  if command -v setsid >/dev/null 2>&1; then setsid sh "$D/rec.sh" run $cg </dev/null >/dev/null 2>&1 &
  else sh "$D/rec.sh" run $cg </dev/null >/dev/null 2>&1 &
  fi
  rp=$!
fi
echo "rec=$rp"
"""


def parse_install(text):
    """The facts the install exec printed, or None when it did not install (no writable dir, no `sh`, cut output)."""
    try:
        if isinstance(text, bytes):
            text = text.decode("utf-8", "replace")
        lines = text[:65536].splitlines()
        if "agprof ok" not in lines:
            return None
        info = {}
        for line in lines:
            k, _, v = line.partition("=")
            if k in _INSTALL and k not in info and _INSTALL[k].fullmatch(v):
                info[k] = v
        if "d" not in info or ".." in info["d"].split("/"):
            return None
        for k in ("uid", "btime", "pid1", "clk_tck", "pagesize", "rec"):
            info[k] = int(info[k]) if k in info else None
        info["cg_own"] = info.get("cg_own") == "1"
        info["clk_tck"] = info["clk_tck"] or 100
        info["pagesize"] = info["pagesize"] or 4096
        clock = info.pop("clock", None)
        info["in_clk"] = info["in_pid1"] = info["in_res"] = None
        info["_off"] = None
        if clock:
            info["_off"] = _offset(None, clock.split())
            info["in_clk"], info["in_res"] = _clk(clock.split()[1])
            if info["pid1"] is not None:
                info["in_pid1"] = round(info["pid1"] / info["clk_tck"] + sum(info["_off"]) / 2, 3)
        return info
    except Exception:
        return None


def agent_env(info, python=False, args=False):
    """Env vars to merge into the agent-run exec: `BASH_ENV` always, `PYTHONPATH` for a Python agent (after the
    image's own value, which the hook puts back at once), `AGPROF_SANDBOX_ARGS=1` to also log command text."""
    d = info["d"]
    env = {"BASH_ENV": f"{d}/hook.sh"}
    if python:
        env["PYTHONPATH"] = f"{d}/py" + (os.pathsep + info["pythonpath"] if info.get("pythonpath") else "")
    if args:
        env["AGPROF_SANDBOX_ARGS"] = "1"
    return env


def new_state(info, args=False):
    """Everything the parser carries from one pull to the next: offsets, open commands and processes, clock, counters."""
    return {
        "d": info["d"], "tck": info["clk_tck"], "page": info["pagesize"], "args": args, "off": [0, 0, 0],
        "off_clk": info.get("_off"), "open": {"cmd": {}, "py": {}, "proc": {}}, "lines": 0, "bad": 0, "dropped": 0,
    }  # fmt: skip


def pull_command(state, final=False):
    """The exec that prints the new bytes of the three logs (and, when `final`, the live processes, then stops the poller)."""
    o = state["off"]
    return f"sh {shlex.quote(state['d'] + '/rec.sh')} pull {o[0]} {o[1]} {o[2]} {MAX_PULL}" + (" final" if final else "")


def _clk(ep):
    """A `date` reading and its resolution: busybox has no `%N`, so whole seconds (the clock was anywhere in the next 1 s)."""
    return float(ep), (1e-6 if "." in ep else 1.0)


def _offset(prev, clock):
    """
    Interval for epoch minus uptime from one clock line `<uptime> <epoch> <uptime>` (uptime has 10 ms steps; busybox
    `date` has whole seconds), intersected with the previous one; a new interval when they do not meet (the box clock
    was stepped).
    """
    u1, ep, u2 = (float(x) for x in clock)
    lo, hi = ep - u2 - 0.01, ep + _clk(clock[1])[1] - u1
    if prev is not None and max(lo, prev[0]) <= min(hi, prev[1]):
        lo, hi = max(lo, prev[0]), min(hi, prev[1])
    return lo, hi


def parse_pull(state, output, final=False):
    """
    Records from one pull's output, and a summary `{ok, in_clk, in_res, bytes, rec, bad}` for the `sbpull` record.
    Updates `state` in place: offsets advance to the last complete line of each log, so a line cut mid-write is read
    whole next time. A bash command (`src: "sh"`) ends when the poller sees its process (pid and start time) gone: `t1` last seen alive (its
    start when never seen), `t1_hi` the tick that found it gone, `rc` None. With `final`, commands still running come out
    with `t1=None` and `noend=True`, processes still running with `open=True` and no `t1_hi`.
    """
    pull = {"ok": False, "in_clk": None, "in_res": None, "bytes": 0, "rec": None, "bad": 0}
    records = []
    bad0 = state["bad"]
    try:
        data = output if isinstance(output, bytes) else output.encode("utf-8", "surrogateescape")
        pull["bytes"] = len(data)
        pos, sections = 0, {}
        names = ["clock", "rec", "cmd.log", "py.log", "proc.log"] + (["live"] if final else []) + ["end"]
        for name in names:
            nl = data.find(b"\n", pos)
            head = data[pos : nl if nl >= 0 else len(data)].decode("ascii", "replace").split(" ")
            if head[:2] != ["==", name]:
                break
            pos = nl + 1 if nl >= 0 else len(data)
            if name in ("clock", "rec", "end"):
                sections[name] = head[2:]
                continue
            if len(head) != 4 or not head[2].isdigit() or not head[3].isdigit():
                break
            off, n = int(head[2]), int(head[3])
            chunk = data[pos : pos + n]
            if len(chunk) != n or data[pos + n : pos + n + 1] != b"\n":
                state["bad"] += 1  # cut, or bytes changed length on the way: skip this chunk, read nothing after it
                if name != "live" and len(chunk) == n:
                    state["off"][names.index(name) - 2] = off + n
                break
            pos += n + 1
            sections[name] = (off, n, chunk)
        clock = sections.get("clock")
        if clock and len(clock) == 3 and all(re.fullmatch(_F, x) for x in clock):
            state["off_clk"] = _offset(state["off_clk"], clock)
            pull["in_clk"], pull["in_res"] = _clk(clock[1])
        if "proc.log" in sections:  # the poller's clock line before any stamp: on busybox it is finer than the pulls'
            chunk = sections["proc.log"][2]  # whole seconds, and `u<uptime>` stamps go through it; complete lines only
            for m in _CLOCK.finditer(chunk[: chunk.rfind(b"\n") + 1]):
                state["off_clk"] = _offset(state["off_clk"], [x.decode() for x in m.groups()])
        rec = sections.get("rec")
        if rec and len(rec) == 2:
            pull["rec"] = rec[1] == "1"
        for i, (name, log) in enumerate((("cmd.log", "cmd"), ("py.log", "py"), ("proc.log", "proc"))):
            if name not in sections:
                continue
            off, n, chunk = sections[name]
            last = chunk.rfind(b"\n")
            used = last + 1 if last >= 0 else (n if n >= MAX_PULL else 0)
            state["off"][i] = off + used
            records += _parse_log(state, log, chunk[: max(last, 0)])
        if final and "live" in sections:
            records += _parse_log(state, "live", sections["live"][2])
        pull["ok"] = "end" in sections
        if final:
            records += _close(state)
    except Exception:
        state["bad"] += 1
    pull["bad"] = state["bad"] - bad0
    return records, pull


def _epoch(state, t):
    """A hook stamp: `EPOCHREALTIME` as is, `u<uptime>` (bash without `EPOCHREALTIME`) through the clock interval."""
    t = t.replace(",", ".")
    if t[0] != "u":
        return float(t)
    return _up(state, float(t[1:]))


def _up(state, up, edge=None):
    """An uptime stamp on the epoch clock: the offset interval's middle; `edge="lo"` the earliest it can mean (a last
    sighting), `edge="hi"` the latest (seen gone: uptime is cut to 10 ms steps), so [lo, hi] always holds the real end."""
    if state["off_clk"] is None:
        return None
    lo, hi = state["off_clk"]
    return round(up + lo if edge == "lo" else up + 0.01 + hi if edge == "hi" else up + (lo + hi) / 2, 6)


def _after(seen, t0):
    """A last sighting read at the clock bound's early edge, never before the start it follows."""
    return seen if None in (seen, t0) else max(seen, t0)


def _name(v):
    return v if _NAME.fullmatch(v) else None


def _parse_log(state, log, chunk):
    out = []
    tck, opened = state["tck"], state["open"]
    for raw in chunk.split(b"\n"):
        if not raw:
            continue
        state["lines"] += 1
        if state["lines"] > MAX_LINES:
            state["dropped"] += 1
            continue
        line = raw.decode("ascii", "replace")
        pat = _LINE.get(("a", "a") if line[:1] == "a" else (log, line[:1]))
        m = pat.fullmatch(line) if pat and len(line) <= 400 else None
        if not m:
            state["bad"] += 1
            continue
        g = m.groups()
        try:
            kind = line[0]
            if kind == "a":
                if state["args"] and log in ("cmd", "py"):
                    pid = int(g[0])  # the latest command of that pid: its `s` line came just before
                    r = opened["py"].get(pid) if log == "py" else next((r for k, r in reversed(opened["cmd"].items()) if k[0] == pid), None)
                    if r is not None:
                        r["args"] = g[1]
            elif kind == "s":
                # bash commands are keyed by (pid, start time), so a reused pid is another command; a line without a
                # start time (kits before it was logged, or /proc unreadable) is keyed by (pid, None)
                pid = int(g[0])
                key = (pid, int(g[4]) if g[4] not in (None, "-") else None) if log == "cmd" else pid
                o = opened[log].get(key)
                if log == "cmd" and o is not None and (key[1] is not None or o["ppid"] == int(g[1])):
                    continue  # bash exec'd a bash (`bash -c "bash -c '...'"`): the same process, still the outer command
                if o is not None:  # pid reused before the end of the earlier one was logged
                    out.append(_noend(opened[log].pop(key)))
                if len(opened[log]) >= MAX_OPEN:
                    state["dropped"] += 1
                    continue
                r = {"kind": "icmd", "src": "sh" if log == "cmd" else "py", "pid": pid, "ppid": int(g[1])}
                r.update(t0=_epoch(state, g[2]) if log == "cmd" else float(g[2]), name=_name(g[3]))
                opened[log][key] = r
            elif kind == "e":
                r = opened[log].pop(int(g[0]), None)
                if r is None:
                    state["bad"] += 1
                    continue
                cpu = [float(x) if x != "-" else None for x in g[3:]]
                r.update(t1=float(g[1]), rc=int(g[2]), u=cpu[0], s=cpu[1])
                out.append(r)
            elif kind == "n":
                key = (int(g[1]), int(g[3]))
                if len(opened["proc"]) >= MAX_OPEN:
                    state["dropped"] += 1
                    continue
                opened["proc"][key] = {
                    "kind": "iproc", "pid": key[0], "ppid": int(g[2]), "comm": _name(g[4]),
                    "t0": _up(state, key[1] / tck), "seen": _up(state, float(g[0]), "lo"),
                }  # fmt: skip
            elif kind == "r":  # the process renamed itself (an exec, Node's process.title): keep its latest name
                r = opened["proc"].get((int(g[1]), int(g[2])))
                if r is not None:
                    r["comm"] = _name(g[3])
            elif kind in "xl":
                if kind == "x":
                    key, gone, last, cpu = (int(g[1]), int(g[2])), _up(state, float(g[0]), "hi"), float(g[3]), g[4:]
                else:
                    key, gone, last, cpu = (int(g[0]), int(g[1])), None, float(g[2]), g[3:]
                ck, seen = key, _up(state, last, "lo")
                c = opened["cmd"].get(key)
                if c is None:  # a start line without a start time: born no later than the bash's stamp nor more than
                    ck = (key[0], None)  # BORN_S before it (else an older process with that pid), on the clock bound's edges
                    c = opened["cmd"].get(ck)
                    lo, hi = _up(state, key[1] / tck, "lo"), _up(state, key[1] / tck, "hi")
                    if c is not None and (None in (c["t0"], lo) or not (c["t0"] - BORN_S <= hi and lo <= c["t0"] + 0.01)):
                        c = None
                if kind == "x" and c is not None:
                    del opened["cmd"][ck]  # the bash of a command (or what it exec'd) is gone: its end
                    c.update(t1=_after(seen, c["t0"]), t1_hi=gone, rc=None, u=int(cpu[0]) / tck, s=int(cpu[1]) / tck)
                    out.append(c)
                r = opened["proc"].pop(key, None)
                if r is None:
                    state["bad"] += kind == "x"
                    continue
                r.pop("seen")
                r.update(t1=_after(seen, r["t0"]), t1_hi=gone, u=int(cpu[0]) / tck, s=int(cpu[1]) / tck)
                r["rss"] = int(cpu[2]) * state["page"]
                if kind == "l":
                    r["open"] = True
                out.append(r)
            elif kind == "t":  # a command started before this tick whose pid the tick did not list ended in between
                lo, hi = state["off_clk"] or (0.0, 0.0)
                tick, alive = _up(state, float(g[0])), {k[0] for k in opened["proc"]}
                for key, c in list(opened["cmd"].items()):
                    gone = key not in opened["proc"] if key[1] is not None else key[0] not in alive
                    if tick is not None and c["t0"] is not None and c["t0"] < tick - (hi - lo) and gone:
                        del opened["cmd"][key]
                        c.update(t1=c["t0"], t1_hi=_up(state, float(g[1]), "hi"), rc=None, u=None, s=None)
                        out.append(c)
            elif kind == "c":  # the poller's own clock line, finer than the pull's on busybox
                state["off_clk"] = _offset(state["off_clk"], list(g))
            elif kind == "g":
                v = [int(x) if x != "-" else None for x in g[1:]]
                out.append({
                    "kind": "ires", "t": _up(state, float(g[0])), "cpu": v[0] / 1e6 if v[0] is not None else None,
                    "thr": v[1] / 1e6 if v[1] is not None else None, "nthr": v[2], "mem": v[3], "peak": v[4], "oom": v[5],
                })  # fmt: skip
        except Exception:
            state["bad"] += 1
    return out


def _noend(r):
    r.update(t1=None, rc=None, u=None, s=None, noend=True)
    return r


def _close(state):
    """At the final pull: what started and never logged an end."""
    out = []
    for log in ("cmd", "py"):
        out += [_noend(r) for r in state["open"][log].values()]
        state["open"][log].clear()
    for r in state["open"]["proc"].values():  # seen, then neither gone nor live: last seen at its first tick
        seen = r.pop("seen")
        r.update(t1=_after(seen, r["t0"]), t1_hi=None, u=None, s=None, rss=None, open=True)
        out.append(r)
    state["open"]["proc"].clear()
    return out
