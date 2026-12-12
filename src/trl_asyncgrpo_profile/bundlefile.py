"""
Read, check and annotate `.agprof` bundles with the standard library only (see docs/FORMAT.md), so the commands that
look at bundles run on a machine without numpy or any ML package. Writing a bundle from a capture is in `build/`.
"""

import array
import json
import os
import zipfile


FORMAT = 1
TYPECODES = {"f64": "d", "f32": "f", "i32": "i", "u32": "I", "u8": "B"}


class Fail(Exception):
    """An expected failure: the message is one line telling the user what to do. The CLI prints it without a traceback."""


def open_bundle(path):
    if not os.path.exists(path):
        raise Fail(f"{path}: no such file")
    try:
        z = zipfile.ZipFile(path)
    except zipfile.BadZipFile:
        raise Fail(f"{path}: not a .agprof bundle (not a zip file)") from None
    if "manifest.json" not in z.namelist():
        z.close()
        raise Fail(f"{path}: not a .agprof bundle (no manifest.json inside)")
    return z


def read_manifest(path):
    with open_bundle(path) as z:
        return json.loads(z.read("manifest.json"))


def read_findings(path):
    with open_bundle(path) as z:
        return json.loads(z.read("findings.json")) if "findings.json" in z.namelist() else None


def index_row(path, file=None):
    """The bundle's row in a run index: the manifest's summary, what ran in sandboxes if any, and where the file is."""
    with open_bundle(path) as z:
        m = json.loads(z.read("manifest.json"))
        row, ex = dict(m["summary"]), m.get("extras") or {}
        load = lambda k: load_extra(z, ex[k]) if k in ex else None  # noqa: E731
        if "sandboxes" in ex and "commands" not in row:  # a bundle built before the build counted them
            row.update(sandbox_counts(load))
        if row.get("step_mean") is None:
            row.update(nostep_row(z, m, load("rollouts")))
    row["file"] = file or os.path.basename(path)
    return row


def sandbox_counts(load):
    """The run table's counts for a run with sandboxes: sandboxes, rollouts and commands run inside them. `load(key)`
    returns an extra, or None."""
    ro, sb = load("rollouts"), load("sandboxes")
    if not sb:
        return {}
    C = load("sbcmds")
    row = {"sandboxes": len(sb["sb"]), "rollouts": len(ro["id"]) if ro else None, "commands": len(C["sb"]) if C else None}
    T = load("tools") if C is None else None
    if T:  # no in-box kit: the host's exec calls into the boxes are its commands
        row["commands"] = sum(1 for k, a in zip(T["name"], T["attr"]) if a and (T["attrs"][a - 1] or {}).get("src") == "sandbox" and T["names"][k].startswith("exec"))
        row["commands_host"] = True
    return row


def nostep_row(z, m, ro):
    """A run with fewer than two steps has no steady window: its trainer state and generated tokens over the whole run,
    and what the bundle says about why no step happened."""
    dur, S, out = m["meta"]["duration_s"] or 1, m["sections"], {}
    if "spans" in S:
        lanes, names, by = m["dict"]["lanes"], m["dict"]["names"], {}
        for c in S["spans"]["chunks"]:
            t = unpack(z.read(c["entry"]), S["spans"]["cols"], c["rows"])
            for a, b, ln, nm in zip(t["t0"], t["t1"], t["lane"], t["name"]):
                if lanes[ln] == "trainer_r0":
                    by[names[nm]] = by.get(names[nm], 0) + b - a
        if by:
            out.update(busy=round((by.get("forward", 0) + by.get("backward", 0) + by.get("optimizer", 0)) / dur, 4), wait=round(by.get("wait_data", 0) / dur, 4))
        scored = "score" in names
    tok = None
    if S.get("requests", {}).get("chunks"):
        tok = sum(max(0, x) for c in S["requests"]["chunks"] for x in unpack(z.read(c["entry"]), S["requests"]["cols"], c["rows"])["completion_tokens"])
    elif ro and ro.get("gen_tok"):  # model calls an agent made through a proxy or straight from the rollout: their completion tokens
        tok = sum(g[i] or 0 for g in ro["gen_tok"] for i in range(1, len(g), 2))
    if tok:
        out["tok_s"] = round(tok / dur)
    if not m["summary"].get("steps") and "spans" in S:
        hooks = m["capture"].get("hooks_ok") or []
        out["nostep_why"] = ("no rollout group was scored" if "loop.score" in hooks and not scored else None) if ro else "no rollout recorded"
    return out


MEMBER_LIMIT = 64 << 20  # a member over it fails `check`; JSON over ~512 MB is a string no browser can decode
PART_BYTES = 48 << 20
DUMP_ROWS = 128  # loop stalls per chunk of py-spy dumps (write_extra)
STEP_ROWS = 20000  # sandboxes lane steps per chunk (write_extra)


def split_parts(obj, n):
    """An extra too large for one member, in `n` parts: every list cut into `n` slices in order, everything else in
    the first part. Concatenating the lists of the parts gives `obj` back (`join_parts`), whatever the lists hold."""
    out = [{} for _ in range(n)]
    for k, v in obj.items():
        if isinstance(v, list):
            step = -(-len(v) // n)
            for j in range(n):
                out[j][k] = v[j * step : (j + 1) * step]
        else:
            out[0][k] = v
    return out


def join_parts(parts):
    out = {}
    for p in parts:
        for k, v in p.items():
            out[k] = out[k] + v if isinstance(v, list) and k in out else v
    return out


def _dumps(obj):
    return json.dumps(obj, separators=(",", ":"), allow_nan=False, default=lambda x: None)


COLUMN_EXTRAS = ("tools",)  # extras whose flat number lists are stored as binary columns (the viewer reads typed arrays)


def number_columns(val):
    """The keys of `val` that hold a list of plain numbers, no null or bool (stored as binary columns), with their
    dtype: i32 when every value is an int that fits, else f64. JSON's floats are doubles, so f64 keeps every value."""
    out, n = {}, None
    for k, v in val.items():
        if not isinstance(v, list) or not v or (n is not None and len(v) != n):
            continue
        if all(type(x) is int and -(2**31) < x < 2**31 for x in v):
            out[k] = "i32"
        elif all(type(x) in (int, float) and x == x and abs(x) != float("inf") for x in v):
            out[k] = "f64"
        else:
            continue
        n = len(v)
    return out


def intern_attrs(val):
    """A table whose `attr` column indexes `attrs` (1-based, 0 = none) with each distinct attribute object once."""
    if not isinstance(val.get("attrs"), list) or not isinstance(val.get("attr"), list):
        return val
    seen, attrs, remap = {}, [], [0]
    for a in val["attrs"]:
        key = json.dumps(a, sort_keys=True)
        if key not in seen:
            attrs.append(a)
            seen[key] = len(attrs)
        remap.append(seen[key])
    return {**val, "attrs": attrs, "attr": [remap[i] if i else 0 for i in val["attr"]]}


def write_extra(z, key, val):
    """Write one extra into the open zip `z` and return its manifest entry: extra/<key>.json; the teams as a lean index,
    detail chunks and the members the index names in `more` (build/teams.py: split_teams, lean_teams); a COLUMN_EXTRAS table as its number columns in .bin chunks plus the
    rest as JSON, {"json": entry, "cols": [...], "chunks": [{"entry", "rows"}]}; any other extra over PART_BYTES as
    parts (split_parts), its entry then {"parts": [...]}."""
    from .build.teams import lean_teams, split_teams  # standard library only, like this module

    entry = f"extra/{key}.json"
    if key == "teams" and ("seg" in val or "more" not in val):  # whole, or split before the lean index
        index, chunks = split_teams(val) if "seg" in val else (val, [])
        index, more = lean_teams(index)
        for name, chunk in chunks + more:
            z.writestr(name, _dumps(chunk))
        z.writestr(entry, _dumps(index))
        return entry
    if key == "loop_stalls" and isinstance(val, dict) and "dumps" not in val:
        # each stall's py-spy dump of every thread (most of the extra's bytes) in chunks, read when one is opened; the
        # stall keeps the dump's first row (the loop thread) and its length `nd`
        dumps = [s.get("dump") or [] for s in val.get("stalls") or []]
        val = {**val, "stalls": [{**s, "dump": d[:1], "nd": len(d)} for s, d in zip(val["stalls"], dumps)], "dump_rows": DUMP_ROWS, "dumps": []}
        for j, a in enumerate(range(0, len(dumps), DUMP_ROWS)):
            val["dumps"].append(f"extra/{key}/dump-{j:04d}.json")
            z.writestr(val["dumps"][-1], _dumps(dumps[a : a + DUMP_ROWS]))
    if key == "sandbox_overview" and isinstance(val.get("steps"), dict):
        # the sandboxes lane's steps (hundreds of thousands in a long run) in time chunks, read for a zoomed window
        # and the list's rows, read when the Sandboxes view is opened
        z.writestr(f"extra/{key}/rows.json", _dumps(val["ros"]))
        st, val = val["steps"], {**val, "steps": [], "ros": f"extra/{key}/rows.json"}
        for j, a in enumerate(range(0, len(st["t"]), STEP_ROWS)):
            val["steps"].append({"entry": f"extra/{key}/steps-{j:04d}.json", "t0": st["t"][a]})
            z.writestr(val["steps"][-1]["entry"], _dumps({k: v[a : a + STEP_ROWS] for k, v in st.items()}))
    if key == "page_overview" and isinstance(val.get("reqv"), dict):  # the Requests view's sample, read when it is opened
        z.writestr(f"extra/{key}/requests.json", _dumps(val["reqv"]))
        val = {**val, "reqv": f"extra/{key}/requests.json"}
    if key in COLUMN_EXTRAS and isinstance(val, dict):
        val = intern_attrs(val)
        cols = number_columns(val)
        if cols:
            rows = len(val[next(iter(cols))])
            per = max(1, (PART_BYTES // 8) // len(cols))
            chunks = []
            for j, a in enumerate(range(0, rows, per)):
                buf = bytearray()
                for k, dt in cols.items():
                    buf += array.array(TYPECODES[dt], val[k][a : a + per]).tobytes()
                    buf += bytes(-len(buf) % 8)
                chunks.append({"entry": f"extra/{key}/{j:04d}.bin", "rows": min(per, rows - a)})
                z.writestr(chunks[-1]["entry"], bytes(buf))
            rest = {k: v for k, v in val.items() if k not in cols}
            return {"json": write_extra(z, key, rest), "cols": [{"name": k, "dtype": dt} for k, dt in cols.items()], "chunks": chunks}
    text = _dumps(val)
    if len(text) <= PART_BYTES or not isinstance(val, dict):
        z.writestr(entry, text)
        return entry
    n = -(-len(text) // PART_BYTES)
    while True:
        parts = [_dumps(p) for p in split_parts(val, n)]
        if max(map(len, parts)) <= PART_BYTES or n > 64:
            break
        n += 1
    names = [f"extra/{key}/part-{j:04d}.json" for j in range(n)]
    for name, text in zip(names, parts):
        z.writestr(name, text)
    return {"parts": names}


def old_extras(z, m):
    """Extras of an open bundle in an older layout than write_extra's (teams not split or with no lean index, loop
    stalls with their dumps inline, a large extra in one member, a COLUMN_EXTRAS table all JSON): their keys."""
    names = set(z.namelist())
    split = any(n.startswith("extra/teams/detail-") for n in names)

    def old(k, ex):
        if k in COLUMN_EXTRAS:
            return not (isinstance(ex, dict) and "cols" in ex)
        if k == "loop_stalls" and isinstance(ex, dict):  # in parts: its dumps are still inline
            return True
        if not isinstance(ex, str) or ex not in names:
            return False
        if k == "teams" and (not split or "more" not in json.loads(z.read(ex))):
            return True
        if k == "loop_stalls" and "dumps" not in json.loads(z.read(ex)):
            return True
        return z.getinfo(ex).file_size > PART_BYTES

    return [k for k, ex in (m.get("extras") or {}).items() if old(k, ex)]


def missing_overviews(m):
    """The overview extras the builder writes now that a bundle of an older layout lacks: their keys."""
    ex = m.get("extras") or {}
    out = ["tools_overview"] if "tools" in ex and "tools_overview" not in ex else []
    if "sandboxes" in ex and "tools" in ex and "sbcmds" not in ex and "sandbox_overview" not in ex:
        out.append("sandbox_overview")
    if "series" in (m.get("sections") or {}) and "page_overview" not in ex:
        out.append("page_overview")
    return out


def read_table(z, sec):
    """A section's columns, its chunks end to end (lists)."""
    out = {}
    for c in sec["chunks"]:
        for k, v in unpack(z.read(c["entry"]), sec["cols"], c["rows"]).items():
            out.setdefault(k, []).extend(v)
    return out


def upgrade_bundle(path, out):
    """Rewrite a bundle of an older layout (`old_extras`) to `out` in the current one: the same members, those extras
    rewritten by `write_extra`. Returns False, writing nothing, when the bundle has no old extra."""
    with open_bundle(path) as src:
        m = json.loads(src.read("manifest.json"))
        keys, adds = old_extras(src, m), missing_overviews(m)
        if not keys and not adds:
            return False
        old = set()
        for k in keys:
            old.update(extra_members(m["extras"][k]))
        ex, sec, dur = m["extras"], m.get("sections") or {}, m["meta"]["duration_s"]
        vals = {k: load_extra(src, ex[k]) for k in keys}
        got = dict(vals)

        def val(k):
            if k not in got:
                got[k] = load_extra(src, ex[k]) if k in ex else None
            return got[k]

        new = {}
        if "tools_overview" in adds:
            from .build.tools_overview import tools_overview

            steps = json.loads(src.read(sec["steps"]["entry"])) if "steps" in sec else []
            new["tools_overview"] = tools_overview(val("tools"), val("rollouts"), val("task_waits"), steps, dur)
        if "sandbox_overview" in adds:
            from .build.sandbox_overview import sandbox_overview

            new["sandbox_overview"] = sandbox_overview(val("sandboxes"), val("tools"), val("rollouts"), dur)
        if "page_overview" in adds:
            from .build.page_overview import page_overview

            steps = json.loads(src.read(sec["steps"]["entry"])) if "steps" in sec else []
            sp = read_table(src, sec["spans"]) if "spans" in sec else {"t0": []}
            lanes, names = m["dict"]["lanes"], m["dict"]["names"]
            spans = [(lanes[sp["lane"][i]], names[sp["name"][i]], sp["t0"][i], sp["t1"][i]) for i in range(len(sp["t0"]))]
            req = read_table(src, sec["requests"]) if "requests" in sec else None
            new["page_overview"] = page_overview(read_table(src, sec["series"]), req, spans, steps, val("health_probes"), dur)
        tmp = out + ".tmp"
        with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as dst:
            for info in src.infolist():
                if info.filename != "manifest.json" and info.filename not in old:
                    dst.writestr(info.filename, src.read(info.filename))
            for k in keys:
                m["extras"][k] = write_extra(dst, k, vals.pop(k))
            for k, v in new.items():
                if v:
                    m["extras"][k] = write_extra(dst, k, v)
            dst.writestr("manifest.json", _dumps(m))
    os.replace(tmp, out)
    return True


def extra_members(ex):
    """The zip members of an extra, from its manifest entry."""
    if isinstance(ex, str):
        return [ex]
    if "cols" in ex:
        return extra_members(ex["json"]) + [c["entry"] for c in ex["chunks"]]
    return list(ex["parts"])


def load_extra(z, ex):
    """One extra of an open bundle: `ex` is its manifest entry (write_extra). Loop stalls come back with their dumps."""
    out = _load_extra(z, ex)
    if isinstance(out, dict) and "dumps" in out:
        full = [d for e in out.pop("dumps") for d in json.loads(z.read(e))]
        out.pop("dump_rows", None)
        for st, d in zip(out["stalls"], full):
            st["dump"] = d
            st.pop("nd", None)
    return out


def _load_extra(z, ex):
    if isinstance(ex, dict) and "cols" in ex:
        out = _load_extra(z, ex["json"])
        tabs = [unpack(z.read(c["entry"]), ex["cols"], c["rows"]) for c in ex["chunks"]]
        for c in ex["cols"]:
            out[c["name"]] = [x for t in tabs for x in t[c["name"]]]
        return out
    if isinstance(ex, dict):
        return join_parts([json.loads(z.read(p)) for p in ex["parts"]])
    return json.loads(z.read(ex))


def unpack(buf, schema, rows):
    """Columns sit end to end, each padded to 8 bytes."""
    out, off = {}, 0
    for c in schema:
        a = array.array(TYPECODES[c["dtype"]])
        a.frombytes(buf[off : off + rows * a.itemsize])
        out[c["name"]] = a
        off += rows * a.itemsize
        off += -off % 8
    return out


def check_bundle(path):
    """Validate a bundle. Returns (problems, notes): problems make the bundle unusable or misleading, notes inform."""
    problems, notes = [], []
    with open_bundle(path) as z:
        bad = z.testzip()
        if bad:
            problems.append(f"corrupt entry {bad}")
        names = set(z.namelist())
        m = json.loads(z.read("manifest.json"))
        if m.get("format") != FORMAT:
            problems.append(f"format {m.get('format')}, this tool reads {FORMAT}")
        for info in z.infolist():
            if info.file_size > MEMBER_LIMIT:
                problems.append(f"{info.filename} is {info.file_size >> 20} MB (limit {MEMBER_LIMIT >> 20})")
        if z.getinfo("manifest.json").file_size > 200_000:
            notes.append(f"manifest is {z.getinfo('manifest.json').file_size // 1000} KB (target under 50)")
        S = m["sections"]
        for sec in ("spans", "requests", "series"):
            if sec not in S:
                notes.append(f"section {sec}: not captured")
                continue
            rows = 0
            for c in S[sec]["chunks"]:
                if c["entry"] not in names:
                    problems.append(f"missing entry {c['entry']}")
                    continue
                t = unpack(z.read(c["entry"]), S[sec]["cols"], c["rows"])
                rows += c["rows"]
                first = t[S[sec]["cols"][0]["name"]]
                if any(b < a for a, b in zip(first, first[1:])):
                    problems.append(f"{c['entry']}: rows not sorted by time")
                if sec == "series" and c["rows"]:
                    for col in S[sec]["cols"][1:]:
                        frac = sum(1 for x in t[col["name"]] if x != x) / c["rows"]
                        if frac > 0.2:
                            notes.append(f"series {col['name']}: {frac:.0%} of samples missing")
            notes.append(f"section {sec}: {rows} rows in {len(S[sec]['chunks'])} chunk(s)")
        for sec in ("overview", "steps", "kernels"):
            if sec in S and S[sec]["entry"] not in names:
                problems.append(f"missing entry {S[sec]['entry']}")
        for f in (S.get("flames") or {}).values():
            if f["entry"] not in names:
                problems.append(f"missing entry {f['entry']}")
        for k, ex in (m.get("extras") or {}).items():
            missing = [e for e in extra_members(ex) if e not in names]
            problems += [f"missing entry {e}" for e in missing]
            if k == "teams" and not missing:
                p, n = check_teams(z, load_extra(z, ex), names)
                problems += p
                notes += n
        cap = m["capture"]
        if cap.get("complete") is False:
            notes.append("capture is incomplete (the run was interrupted)")
        for hook, state in (cap.get("hooks") or {}).items():
            notes.append(f"hook {hook}: {state}")
        for sec, err in (cap.get("build_problems") or {}).items():
            notes.append(f"section {sec} failed to build and is missing from the bundle: {err}")
        fl = cap["collectors"].get("flames")
        if fl:
            notes.append("flames: " + ", ".join(f"{k} {'ok' if v.get('ok') else 'missing'}" for k, v in fl.items()))
        notes.append(f"kernels: {cap['collectors']['kernels']}; hook errors: {cap.get('hook_errors')}")
        gm = (m.get("meta") or {}).get("trainer_gpu_mem")
        if gm:
            notes.append(f"trainer GPU memory: peak {gm['peak_alloc_gb']:.1f} GB allocated, {gm['peak_reserved_gb']:.1f} GB reserved, of {gm['total_gb']:.0f} GB; allocator retries {gm['alloc_retries']}")
        warn = ((((m.get("meta") or {}).get("summary") or {}).get("sandbox") or {}).get("stacks_cost") or {}).get("warn")
        if warn:
            notes.append(f"WARNING {warn}")
        for slow in ((((m.get("meta") or {}).get("summary") or {}).get("sandbox") or {}).get("slow") or ()):
            notes.append(f"SLOW {slow}")
        for s in ((((m.get("meta") or {}).get("summary") or {}).get("sandbox") or {}).get("envsrv") or ()):
            st = s.get("stacks") or {}
            notes.append(f"OpenEnv server {s['i']}: event loop blocked {s['lag_s']:.1f} s over {s['lag_n']} stalls, max {s['lag_max_s'] or 0:.2f} s"
                         + (f"; loop thread on CPU {s['cpu_share']:.0%}" if s.get("cpu_share") is not None else "")
                         + (f"; stacks: {st['samples']} samples, loop busy {st['busy']:.0%}" if st.get("samples") else f"; no stacks: {st.get('why') or 'not sampled'}"))  # fmt: skip
        if "findings.json" in names:
            f = json.loads(z.read("findings.json"))
            notes.append(f"findings: label {f.get('label')!r}, tag {f.get('tag')!r}, {len(f.get('items') or [])} item(s)")
    return problems, notes


def check_teams(z, T, names):
    """The teams index and its detail chunks: the chunks cover every team once, in order, and each chunk's indexes
    point inside its own tables."""
    if "detail" not in T:
        return [], ["teams: one member (built before the detail was split by team)"]
    problems, rows, at = [], 0, 0
    kinds = T["kinds"]
    for d in T["detail"]:
        if d["t0"] != at or d["t1"] <= d["t0"]:
            problems.append(f"teams: {d['entry']} covers teams [{d['t0']}, {d['t1']}), expected to start at {at}")
        at = d["t1"]
        if d["entry"] not in names:
            problems.append(f"missing entry {d['entry']}")
            continue
        C = json.loads(z.read(d["entry"]))
        n = {tab: len(C[tab]["t0"] if "t0" in C[tab] else C[tab]["cmd"]) for tab in ("seg", "calls", "toks", "execs", "board", "cmds")}
        rows += n["seg"]
        bad = []
        for tab in ("seg", "calls", "toks", "execs", "board"):
            if any(not d["t0"] <= t < d["t1"] for t in C[tab]["team"]):
                bad.append(f"{tab}.team")
        for r, k in zip(C["seg"]["ref"], C["seg"]["kind"]):
            tab = {"model": "calls", "tokenize": "toks", "tok_queue": "toks", "team_wait": None}.get(kinds[k], "execs")
            if r is not None and tab and not 0 <= r < n[tab]:
                bad.append(f"seg.ref ({kinds[k]})")
                break
        for col, tab in (("txt", "cmds"), ("board", "board")):
            if any(v is not None and not 0 <= v < n[tab] for v in C["execs"][col]):
                bad.append(f"execs.{col}")
        if any(v is not None and not 0 <= v < n["execs"] for v in C["board"]["x"]):
            bad.append("board.x")
        if bad:
            problems.append(f"teams: {d['entry']}: indexes out of range in {', '.join(bad)}")
    if at != len(T["teams"]):
        problems.append(f"teams: the detail chunks cover {at} of {len(T['teams'])} teams")
    more = [*(T.get("more") or {}).values(), *(d["rows"] for d in T["detail"] if "rows" in d)]
    problems += [f"missing entry {e}" for e in more if e not in names]
    return problems, [f"teams: {len(T['teams'])} teams, detail in {len(T['detail'])} chunk(s), {rows} lane segments"]


def validate_findings(f):
    """Same schema as the prototype's findings.json: label, tag, intro, items of {h, p, go, btn}."""
    if not isinstance(f, dict):
        raise Fail("findings must be a JSON object with label, tag, intro and items")
    for key in ("label", "tag", "intro"):
        if key in f and not isinstance(f[key], str):
            raise Fail(f"findings: '{key}' must be a string")
    items = f.get("items", [])
    if not isinstance(items, list):
        raise Fail("findings: 'items' must be a list")
    for i, it in enumerate(items):
        if not isinstance(it, dict) or not isinstance(it.get("h"), str) or not isinstance(it.get("p"), str):
            raise Fail(f"findings: item {i + 1} needs a heading 'h' and a paragraph 'p'")
        if "go" in it and not isinstance(it["go"], dict):
            raise Fail(f"findings: item {i + 1}: 'go' must be an object (steps, layer, node)")
    return f


def annotate_bundle(path, findings):
    """Put `findings` into the bundle (replacing any) and update the manifest so the run index shows label and tag.

    The zip is rewritten to `<path>.tmp` and renamed, so an interrupted annotate leaves the bundle as it was.
    """
    validate_findings(findings)
    tmp = path + ".tmp"
    with open_bundle(path) as src:
        manifest = json.loads(src.read("manifest.json"))
        meta = manifest["meta"]
        meta["findings"] = findings
        if findings.get("label"):
            meta["label"] = findings["label"]
            manifest["summary"]["label"] = findings["label"]
        else:
            meta.pop("label", None)
            manifest["summary"]["label"] = meta["name"]
        manifest["summary"]["tag"] = findings.get("tag", "")
        with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as dst:
            for info in src.infolist():
                if info.filename not in ("manifest.json", "findings.json"):
                    dst.writestr(info.filename, src.read(info.filename))
            dump = lambda o: json.dumps(o, separators=(",", ":"), allow_nan=False)  # noqa: E731
            dst.writestr("findings.json", dump(findings))
            dst.writestr("manifest.json", dump(manifest))
    os.replace(tmp, path)
    return manifest
