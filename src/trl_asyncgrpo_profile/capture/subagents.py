"""
Per-worker subagent capture for `pi-swarm` (`pi + pi-subagents` and `pi --mode json` delegate workers).
Standard library only.

Privacy (bundles get shared): ONLY timestamps, numeric token counts, short code names (role like `worker`/`scout`,
tool names like `bash`/`read`/`write`/`subagent`), stop reasons, exit codes, and booleans (`ok`, `finished`, `leaked`)
are ever extracted. No prompt, task, command, tool argument, file path, or completion text is recorded.
"""

from __future__ import annotations

import json
import os
import re
from datetime import datetime
from pathlib import Path


_SAFE_NAME = re.compile(r"^[A-Za-z0-9._:/-]{1,48}$")
_META_RE = re.compile(r"^([A-Za-z0-9-]+)_([A-Za-z0-9._-]+)_meta\.json$")


def _safe(v, default=None):
    if v is None:
        return default
    s = str(v).strip()[:48]
    return s if _SAFE_NAME.fullmatch(s) else default


def parse_ts(entry: dict, message: dict | None = None) -> float | None:
    """Seconds since epoch from a pi session entry's ISO `timestamp` or a message's ms `timestamp`."""
    raw = entry.get("timestamp")
    if isinstance(raw, str) and raw:
        try:
            return datetime.fromisoformat(raw.replace("Z", "+00:00")).timestamp()
        except ValueError:
            pass
    elif isinstance(raw, (int, float)):
        return float(raw) / 1000.0 if raw > 1e11 else float(raw)
    if isinstance(message, dict):
        mts = message.get("timestamp")
        if isinstance(mts, (int, float)):
            return float(mts) / 1000.0 if mts > 1e11 else float(mts)
    return None


def _is_leaked_call(content) -> bool:
    """True when the assistant's final text starts with a raw `<function=...>` or `<tool_call>` leak."""
    if isinstance(content, str):
        text = content
    elif isinstance(content, list):
        text = "".join(
            part.get("text") or ""
            for part in content
            if isinstance(part, dict) and part.get("type") == "text"
        )
    else:
        text = ""
    return text.lstrip().startswith(("<function=", "<tool_call>"))


def _has_text(content) -> bool:
    if isinstance(content, str):
        return bool(content.strip())
    if isinstance(content, list):
        return any(
            isinstance(part, dict) and part.get("type") == "text" and bool((part.get("text") or "").strip())
            for part in content
        )
    return False


def _tool_names(content) -> list[str]:
    if not isinstance(content, list):
        return []
    out = []
    for part in content:
        if isinstance(part, dict) and part.get("type") == "toolCall":
            nm = _safe(part.get("name"), "tool")
            if nm:
                out.append(nm)
    return out


def is_pi_session(path: Path) -> bool:
    try:
        with path.open("r", encoding="utf-8", errors="replace") as f:
            first = f.readline()
            return bool(first) and json.loads(first).get("type") == "session"
    except (OSError, ValueError, AttributeError):
        return False


def parse_pi_session(path: Path, *, is_orchestrator: bool = False) -> dict | None:
    """Parse one pi session JSONL (or `pi --mode json` event stream) into privacy-safe timing events."""
    t_open = None
    t_user = None
    t_first = None
    t_last = None
    prev_ts = None
    last_asst_ts = None
    last_tool_ts = None
    pending_subagent_launch = False
    events = []

    turns = 0
    n_tools = 0
    p_tok = 0
    c_tok = 0
    r_tok = 0
    last_stop = None
    last_has_text = False
    last_leaked = False

    try:
        fh = path.open("r", encoding="utf-8", errors="replace")
    except OSError:
        return None

    with fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                entry = json.loads(line)
            except ValueError:
                continue
            if not isinstance(entry, dict):
                continue
            etype = entry.get("type")
            msg = entry.get("message") if isinstance(entry.get("message"), dict) else None
            ts = parse_ts(entry, msg)
            if ts is not None:
                if t_first is None or ts < t_first:
                    t_first = ts
                if t_last is None or ts > t_last:
                    t_last = ts

            if etype == "session":
                if ts is not None:
                    t_open = ts
                    prev_ts = ts
                continue

            if etype in ("model_change", "thinking_level_change", "session_info"):
                if ts is not None and (prev_ts is None or ts > prev_ts):
                    prev_ts = ts
                continue

            if etype in ("custom", "custom_message"):
                ctype = entry.get("customType")
                if is_orchestrator and ctype in ("subagent-notify", "subagent-notify-pending") and ts is not None:
                    # If the orchestrator waited asynchronously without an explicit subagent_wait toolResult yet,
                    # attribute the wait from the previous tool/assistant timestamp up to the notification.
                    if pending_subagent_launch and prev_ts is not None and ts > prev_ts + 0.05:
                        events.append({"k": "wait", "t0": round(prev_ts, 4), "t1": round(ts, 4), "name": "subagent_wait", "ok": True})
                    pending_subagent_launch = False
                    prev_ts = ts
                continue

            if etype not in ("message", "message_end") or msg is None:
                continue

            role = msg.get("role")
            if role == "user":
                if ts is not None:
                    if t_user is None:
                        t_user = ts
                    prev_ts = ts
                continue

            if role == "system":
                if ts is not None and prev_ts is None:
                    prev_ts = ts
                continue

            if role == "assistant":
                turns += 1
                usage = msg.get("usage") if isinstance(msg.get("usage"), dict) else {}
                inp = int(usage.get("input") or 0)
                out = int(usage.get("output") or 0)
                reas = int(usage.get("reasoning") or 0)
                p_tok += inp
                c_tok += out
                r_tok += reas
                content = msg.get("content")
                stop = _safe(msg.get("stopReason"))
                last_stop = stop
                last_has_text = _has_text(content)
                last_leaked = _is_leaked_call(content)
                tnames = _tool_names(content)
                if ts is not None:
                    m0 = prev_ts if prev_ts is not None and prev_ts <= ts else ts
                    events.append({
                        "k": "model",
                        "t0": round(m0, 4),
                        "t1": round(ts, 4),
                        "p": inp,
                        "c": out,
                        "r": reas,
                        "stop": stop,
                        "tools": tnames[:8] if tnames else None,
                    })
                    last_asst_ts = ts
                    last_tool_ts = ts
                    prev_ts = ts
                continue

            if role == "toolResult":
                n_tools += 1
                tname = _safe(msg.get("toolName"), "tool") or "tool"
                ok = not bool(msg.get("isError"))
                if ts is not None:
                    base = last_tool_ts if last_tool_ts is not None and last_tool_ts <= ts else (last_asst_ts if last_asst_ts is not None and last_asst_ts <= ts else ts)
                    if is_orchestrator and tname == "subagent_wait":
                        events.append({"k": "wait", "t0": round(base, 4), "t1": round(ts, 4), "name": tname, "ok": ok})
                        pending_subagent_launch = False
                    else:
                        events.append({"k": "tool", "t0": round(base, 4), "t1": round(ts, 4), "name": tname, "ok": ok})
                        if is_orchestrator and tname == "subagent":
                            pending_subagent_launch = True
                    last_tool_ts = ts
                    prev_ts = ts
                continue

    if t_first is None or (turns == 0 and not events):
        return None

    finished = last_stop == "stop" and last_has_text and not last_leaked
    return {
        "t_open": round(t_open, 4) if t_open is not None else None,
        "t_user": round(t_user, 4) if t_user is not None else None,
        "t0": round(t_first, 4),
        "t1": round(t_last, 4) if t_last is not None else round(t_first, 4),
        "turns": turns,
        "n_tools": n_tools,
        "p_tok": p_tok,
        "c_tok": c_tok,
        "r_tok": r_tok,
        "stop": last_stop,
        "finished": finished,
        "leaked": last_leaked,
        "events": events,
    }


def _read_meta_map(agent_dir: Path) -> dict[str, dict]:
    """Read role, exit code, acceptance status, and reasoning effort from `subagent-artifacts/*_meta.json` (no text)."""
    out = {}
    art_dir = agent_dir / "pi" / "sessions" / "subagent-artifacts"
    if not art_dir.is_dir():
        return out
    try:
        entries = sorted(art_dir.iterdir())
    except OSError:
        return out
    for p in entries:
        if not p.name.endswith("_meta.json") or not p.is_file():
            continue
        m = _META_RE.match(p.name)
        fallback_id = m.group(1) if m else None
        fallback_role = _safe(m.group(2)) if m else None
        try:
            d = json.loads(p.read_text(encoding="utf-8", errors="replace"))
        except (OSError, ValueError):
            continue
        if not isinstance(d, dict):
            continue
        rid = str(d.get("runId") or fallback_id or "")
        if not rid:
            continue
        role = _safe(d.get("agent")) or fallback_role or "worker"
        model = str(d.get("model") or "")
        effort = _safe(model.rsplit(":", 1)[1]) if ":" in model else None
        acc = d.get("acceptance") if isinstance(d.get("acceptance"), dict) else {}
        out[rid] = {
            "role": role,
            "exit_code": d.get("exitCode") if isinstance(d.get("exitCode"), int) else None,
            "effort": effort,
            "acceptance": _safe(acc.get("effectiveAcceptance") or acc.get("status")),
        }
    return out


def collect_trial(agent_dir: str | os.PathLike) -> dict | None:
    """Extract a privacy-safe `tswarm` payload from a Harbor trial's downloaded `agent/` directory, or None."""
    root = Path(agent_dir)
    if not root.is_dir():
        return None

    # Orchestrator pi session: top-level JSONL under agent/pi/sessions/
    orch = None
    pi_sess_dir = root / "pi" / "sessions"
    if pi_sess_dir.is_dir():
        cands = [p for p in sorted(pi_sess_dir.glob("*.jsonl")) if is_pi_session(p)]
        if cands:
            best = max(cands, key=lambda p: p.stat().st_size)
            orch = parse_pi_session(best, is_orchestrator=True)

    meta_map = _read_meta_map(root)

    # Subagent child sessions: agent/subagent-sessions/<runId>/run-*/session.jsonl or agent/workers/*.jsonl
    child_files: list[tuple[str, Path]] = []
    sub_dir = root / "subagent-sessions"
    if sub_dir.is_dir():
        for p in sorted(sub_dir.rglob("*.jsonl")):
            if is_pi_session(p):
                rel = p.relative_to(sub_dir).parts
                rid = rel[0] if len(rel) >= 2 else p.stem
                child_files.append((rid, p))
    worker_dir = root / "workers"
    if worker_dir.is_dir():
        for p in sorted(worker_dir.glob("*.jsonl")):
            child_files.append((p.stem, p))

    children = []
    for rid, p in child_files:
        parsed = parse_pi_session(p, is_orchestrator=False)
        if parsed is None:
            continue
        meta = meta_map.get(rid) or {}
        children.append({
            "role": meta.get("role") or "worker",
            "exit_code": meta.get("exit_code"),
            "effort": meta.get("effort"),
            "acceptance": meta.get("acceptance"),
            **parsed,
        })

    if orch is None and not children:
        return None

    # Sort children by start time and assign clean numbered actor names: worker-1, scout-1, scout-2, ...
    children.sort(key=lambda c: (c.get("t_open") or c["t0"], c["t0"]))
    role_counts: dict[str, int] = {}
    actors = []
    if orch is not None:
        actors.append({
            "sub": 0,
            "name": "orchestrator",
            "role": "orchestrator",
            **orch,
        })
    for idx, ch in enumerate(children, start=1 if orch is not None else 0):
        role = ch["role"]
        role_counts[role] = role_counts.get(role, 0) + 1
        actors.append({
            "sub": idx,
            "name": f"{role}-{role_counts[role]}",
            **ch,
        })

    t0 = min(a["t0"] for a in actors)
    t1 = max(a["t1"] for a in actors)
    return {
        "clk": "sb",
        "t0": round(t0, 4),
        "t1": round(t1, 4),
        "n_children": len(children),
        "actors": actors,
    }
