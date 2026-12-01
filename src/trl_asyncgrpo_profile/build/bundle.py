"""
Write and read `.agprof` bundles (see docs/FORMAT.md): a zip with a small manifest, a fixed-size overview of the whole
run, the span / request / series tables as typed-array columns in time chunks, and JSON entries for the rest.
"""

import datetime
import json
import math
import os
import re
import statistics
import zipfile

import numpy as np

from .legacy import build_run


FORMAT = 1
BUCKETS = 4096
INT_NONE = -(2**31)
DTYPES = {"f64": "<f8", "f32": "<f4", "i32": "<i4", "u32": "<u4", "u8": "u1"}
ROWS_PER_CHUNK = {"spans": 250_000, "requests": 250_000, "series": 40_000}


# ---------------------------------------------------------------------------------------------------------------- scrub
def scrub(text: str) -> str:
    """Bundles get shared: take host names, absolute paths and the user name out of every JSON entry."""
    text = re.sub(r"ip-\d+-\d+-\d+-\d+", "node", text)
    text = re.sub(r"/(?:fsx|scratch|admin|tmp|home|Users)/[^\s\"';:)]*", "<path>", text)
    user = os.environ.get("USER", "")
    if user:
        text = text.replace(user, "user")
    return text


def nan_free(o):
    if isinstance(o, float):
        return o if math.isfinite(o) else None
    if isinstance(o, dict):
        return {k: nan_free(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [nan_free(v) for v in o]
    return o


def dumps(obj) -> str:
    return scrub(json.dumps(nan_free(obj), separators=(",", ":"), allow_nan=False, default=lambda x: None))


# -------------------------------------------------------------------------------------------------------------- columns
def pack(cols: list[tuple[str, str, np.ndarray]]) -> tuple[bytes, list[dict]]:
    """Columns end to end, each padded to 8 bytes so the browser can lay typed arrays straight over the buffer."""
    parts, schema = [], []
    for name, dtype, arr in cols:
        raw = np.ascontiguousarray(arr, dtype=DTYPES[dtype]).tobytes()
        parts.append(raw + b"\0" * (-len(raw) % 8))
        schema.append({"name": name, "dtype": dtype})
    return b"".join(parts), schema


def unpack(buf: bytes, schema: list[dict], rows: int) -> dict[str, np.ndarray]:
    out, off = {}, 0
    for c in schema:
        dt = np.dtype(DTYPES[c["dtype"]])
        out[c["name"]] = np.frombuffer(buf, dtype=dt, count=rows, offset=off)
        off += rows * dt.itemsize
        off += -off % 8
    return out


def _num(v, none):
    return none if v is None else v


def span_table(spans):
    spans = sorted(spans, key=lambda s: s["t0"])
    lanes = sorted({s["lane"] for s in spans})
    names = sorted({s["name"] for s in spans})
    li, ni = {k: i for i, k in enumerate(lanes)}, {k: i for i, k in enumerate(names)}
    attrs, attr_idx = [], []
    for s in spans:
        if s.get("attrs"):
            attrs.append(s["attrs"])
            attr_idx.append(len(attrs))
        else:
            attr_idx.append(0)
    cols = [
        ("t0", "f64", np.array([s["t0"] for s in spans], dtype="f8")),
        ("t1", "f64", np.array([s["t1"] for s in spans], dtype="f8")),
        ("lane", "u8", np.array([li[s["lane"]] for s in spans], dtype="u1")),
        ("name", "u8", np.array([ni[s["name"]] for s in spans], dtype="u1")),
        ("step", "i32", np.array([_num(s.get("step"), INT_NONE) for s in spans], dtype="i4")),
        ("attr", "u32", np.array(attr_idx, dtype="u4")),
    ]
    return cols, lanes, names, attrs


REQUEST_COLS = [("t0", "f64"), ("t_first", "f64"), ("t_done", "f64"), ("server", "i32"), ("prompt_tokens", "i32"),
                ("completion_tokens", "i32"), ("version", "i32"), ("fate", "i32")]  # fmt: skip


def request_table(requests):
    requests = sorted(requests, key=lambda q: q[0])
    cols = []
    for i, (name, dtype) in enumerate(REQUEST_COLS):
        if dtype == "f64":
            cols.append((name, dtype, np.array([_num(q[i], math.nan) for q in requests], dtype="f8")))
        else:
            cols.append((name, dtype, np.array([_num(q[i], INT_NONE) for q in requests], dtype="i4")))
    return cols


def series_table(series):
    """Flatten the nested series dict: every list as long as `t` becomes an f32 column named by its path."""
    t = series.get("t") or []
    cols, extra = [("t", "f64", np.array(t, dtype="f8"))], {}

    def walk(node, path, extra_node):
        for k, v in node.items():
            if path == () and k == "t":
                continue
            if isinstance(v, dict):
                sub = {}
                walk(v, (*path, k), sub)
                if sub:
                    extra_node[k] = sub
            elif isinstance(v, list) and len(v) == len(t) and all(x is None or isinstance(x, (int, float)) for x in v):
                cols.append(("/".join((*path, k)), "f32", np.array([_num(x, math.nan) for x in v], dtype="f4")))
            else:
                extra_node[k] = v

    walk(series, (), extra)
    return cols, extra


def chunks_of(cols, section, t_key="t0"):
    """Split a table by time so no chunk holds more than ROWS_PER_CHUNK rows (rows are sorted by t_key)."""
    t = next(a for n, _, a in cols if n == t_key)
    rows = len(t)
    n = max(1, math.ceil(rows / ROWS_PER_CHUNK[section]))
    bounds = [round(i * rows / n) for i in range(n + 1)]
    for a, b in zip(bounds, bounds[1:]):
        yield a, b, [(name, dtype, arr[a:b]) for name, dtype, arr in cols]


# ------------------------------------------------------------------------------------------------------------- overview
def _coverage(t0, t1, edges):
    """Seconds of each bucket covered by the intervals [t0, t1): C(x) = sum(max(0, x - t0)) - sum(max(0, x - t1))."""

    def cum(points):
        p = np.sort(points)
        pre = np.concatenate([[0.0], np.cumsum(p)])
        k = np.searchsorted(p, edges, side="right")
        return k * edges - pre[k]

    c = cum(t0) - cum(t1)
    return np.diff(c)


def overview_table(span_cols, lanes, names, series_cols, request_cols, duration):
    edges = np.linspace(0.0, max(duration, 1e-9), BUCKETS + 1)
    width = edges[1] - edges[0]
    cols = []
    if span_cols:
        c = {n: a for n, _, a in span_cols}
        for li, lane in enumerate(lanes):
            in_lane = c["lane"] == li
            for ni in np.unique(c["name"][in_lane]):
                m = in_lane & (c["name"] == ni)
                frac = np.clip(_coverage(c["t0"][m], c["t1"][m], edges) / width, 0.0, 1.0)
                cols.append((f"lane/{lane}/{names[ni]}", "u8", np.round(frac * 255).astype("u1")))
    if series_cols and len(series_cols[0][2]):
        t = series_cols[0][2]
        b = np.clip(np.searchsorted(edges, t, side="right") - 1, 0, BUCKETS - 1)
        for name, _, arr in series_cols[1:]:
            ok = ~np.isnan(arr)
            lo = np.full(BUCKETS, np.inf, dtype="f4")
            hi = np.full(BUCKETS, -np.inf, dtype="f4")
            np.minimum.at(lo, b[ok], arr[ok])
            np.maximum.at(hi, b[ok], arr[ok])
            n = np.bincount(b[ok], minlength=BUCKETS)
            mean = np.bincount(b[ok], weights=arr[ok].astype("f8"), minlength=BUCKETS) / np.maximum(n, 1)
            empty = n == 0
            lo[empty] = hi[empty] = np.nan
            mean[empty] = np.nan
            cols += [(f"series/{name}/min", "f32", lo), (f"series/{name}/max", "f32", hi), (f"series/{name}/mean", "f32", mean)]
    if request_cols:
        c = {n: a for n, _, a in request_cols}
        b0 = np.clip(np.searchsorted(edges, c["t0"], side="right") - 1, 0, BUCKETS - 1)
        done = ~np.isnan(c["t_done"])
        b1 = np.clip(np.searchsorted(edges, c["t_done"][done], side="right") - 1, 0, BUCKETS - 1)
        tok = np.maximum(c["completion_tokens"][done], 0).astype("f8")
        cols += [
            ("requests/started", "f32", np.bincount(b0, minlength=BUCKETS)),
            ("requests/done", "f32", np.bincount(b1, minlength=BUCKETS)),
            ("requests/tokens", "f32", np.bincount(b1, weights=tok, minlength=BUCKETS)),
        ]
    return cols


# ----------------------------------------------------------------------------------------------------------- index card
def index_row(run):
    """Headline numbers over the steady window (the window the page opens on). Same numbers as the run table."""
    m = run["meta"]
    steps = sorted(run["steps"], key=lambda s: s["t0"])
    row = {"label": m.get("label") or m["name"], "name": m["name"], "tag": (m.get("findings") or {}).get("tag", ""),
           "date": datetime.datetime.fromtimestamp(m["t0_unix"], datetime.timezone.utc).strftime("%Y-%m-%d %H:%M"),
           "trl": (lambda v: v.split("+")[0][:9] + ("+" + v.split("+", 1)[1] if "+" in v else ""))(str(m.get("versions", {}).get("trl") or "")),
           "steps": len(steps), "wall_s": round(m["duration_s"])}  # fmt: skip
    if len(steps) < 2:
        return row
    k = max(2, int(len(steps) * 0.15)) if len(steps) >= 4 else 0
    w0, w1 = steps[k]["t0"], steps[-1]["t1"]
    dur = w1 - w0
    by = {}
    for s in run["spans"]:
        if s["lane"] != "trainer_r0" or s["t1"] < w0 or s["t0"] > w1:
            continue
        by[s["name"]] = by.get(s["name"], 0) + min(s["t1"], w1) - max(s["t0"], w0)
    pauses = [s["t1"] - s["t0"] for s in run["spans"]
              if s["lane"] == "trainer_r0" and s["name"] == "sync_pause" and s["t1"] >= w0 and s["t0"] <= w1]  # fmt: skip
    tok = stale = 0
    for q in run["requests"]:
        if q[2] is not None and w0 <= q[2] <= w1:
            tok += q[5] or 0
            stale += (q[5] or 0) if q[7] == 1 else 0
    win = [s for s in steps if s["t1"] >= w0 and s["t0"] <= w1]
    d = [s["t1"] - s["t0"] for s in win]
    row.update({
        "step_mean": round(statistics.mean(d), 2), "step_median": round(statistics.median(d), 2),
        "busy": round((by.get("forward", 0) + by.get("backward", 0) + by.get("optimizer", 0)) / dur, 4),
        "wait": round(by.get("wait_data", 0) / dur, 4), "pause_wait": round(by.get("sync_pause", 0) / dur, 4),
        "pause_max": round(max(pauses), 2) if pauses else None,
        "stale_tok": round(stale / tok, 4) if tok else None, "tok_s": round(tok / dur),
        "samples_min": round(sum(s.get("samples") or 0 for s in win) / dur * 60, 1),
    })  # fmt: skip
    return row


# ---------------------------------------------------------------------------------------------------------------- write
def write_bundle(run, path, findings=None):
    """`run` is the dict from `build_run`. Written to `<path>.tmp`, then renamed: no half-written bundle is left."""
    run = nan_free(run)
    meta = run["meta"]
    if findings:
        meta["findings"] = findings
        meta["label"] = findings.get("label") or meta.get("label")
        if findings.get("trl"):
            meta.setdefault("versions", {})["trl"] = findings["trl"]
    duration = meta["duration_s"]
    sections, problems = {}, {}
    tmp = path + ".tmp"
    with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as z:

        def put_json(entry, obj):
            z.writestr(entry, dumps(obj))

        def put_table(section, cols, t_key, extra=None):
            chunks, schema = [], None
            for i, (a, b, part) in enumerate(chunks_of(cols, section, t_key)):
                raw, schema = pack(part)
                entry = f"{section}/{i:04d}.bin"
                z.writestr(entry, raw)
                t = part[0][2]
                chunks.append({"entry": entry, "rows": b - a, "t0": float(t[0]) if b > a else 0.0,
                               "t1": float(t[-1]) if b > a else 0.0})  # fmt: skip
            sections[section] = {"cols": schema, "chunks": chunks, **(extra or {})}

        span_cols = request_cols = series_cols = None
        lanes = names = []
        try:
            if run.get("spans"):
                span_cols, lanes, names, attrs = span_table(run["spans"])
                longest = float(np.max(span_cols[1][2] - span_cols[0][2]))
                put_json("spans/attrs.json", attrs)
                put_table("spans", span_cols, "t0", {"attrs": "spans/attrs.json", "max_span_s": round(longest, 3)})
        except Exception as e:  # noqa: BLE001
            problems["spans"] = repr(e)
        try:
            if run.get("requests"):
                request_cols = request_table(run["requests"])
                put_table("requests", request_cols, "t0")
        except Exception as e:  # noqa: BLE001
            problems["requests"] = repr(e)
        try:
            if (run.get("series") or {}).get("t"):
                series_cols, series_extra = series_table(run["series"])
                put_json("series/extra.json", series_extra)
                put_table("series", series_cols, "t", {"extra": "series/extra.json"})
        except Exception as e:  # noqa: BLE001
            problems["series"] = repr(e)
        try:
            ov = overview_table(span_cols, lanes, names, series_cols, request_cols, duration)
            if ov:
                raw, schema = pack(ov)
                z.writestr("overview.bin", raw)
                sections["overview"] = {"entry": "overview.bin", "buckets": BUCKETS, "cols": schema}
        except Exception as e:  # noqa: BLE001
            problems["overview"] = repr(e)

        put_json("steps.json", run.get("steps") or [])
        sections["steps"] = {"entry": "steps.json", "rows": len(run.get("steps") or [])}
        flames = {}
        for proc, flame in (run.get("flames") or {}).items():
            entry = f"flames/{proc}.json"
            put_json(entry, flame)
            flames[proc] = {"entry": entry, "window": flame.get("window"), "rate_hz": flame.get("rate_hz")}
        if flames:
            sections["flames"] = flames
        if run.get("kernels"):
            put_json("kernels.json", run["kernels"])
            sections["kernels"] = {"entry": "kernels.json", "window": run["kernels"].get("window")}
        extras = {}
        for key, val in run.items():
            if key in ("meta", "spans", "requests", "series", "steps", "flames", "kernels") or not val:
                continue
            extras[key] = f"extra/{key}.json"
            put_json(extras[key], val)
        if findings:
            put_json("findings.json", findings)

        cap = meta.get("capture") or {}
        prof = meta.get("profiling") or {}
        hooks = {**(cap.get("hooks") or {}), **{f"loop.{k}": v for k, v in (cap.get("loop_hooks") or {}).items()}}
        manifest = {
            "format": FORMAT,
            "meta": meta,
            "summary": index_row(run),
            "capture": {
                "complete": cap.get("complete"),
                "collectors": {
                    "spans": "ok" if span_cols else "missing",
                    "requests": "ok" if request_cols else "missing",
                    "telemetry": "ok" if series_cols else "missing",
                    "flames": prof.get("flames"),
                    "kernels": "ok" if run.get("kernels") else "off",
                    "health_probe": "ok" if run.get("health_probes") else "off",
                },
                "hooks": {k: v for k, v in hooks.items() if v != "ok"},
                "hooks_ok": sorted(k for k, v in hooks.items() if v == "ok"),
                "hook_errors": cap.get("hook_errors"),
                "overhead": prof.get("span_logging_overhead"),
                "profiled_steps": meta.get("profiled_steps"),
                "build_problems": problems,
            },
            "dict": {"lanes": lanes, "names": names},
            "sections": sections,
            "extras": extras,
        }
        put_json("manifest.json", manifest)
    os.replace(tmp, path)
    return manifest


def build_bundle(capture_dir, path=None, name=None, findings=None, also_json=False):
    capture_dir = os.path.abspath(capture_dir)
    path = path or capture_dir.rstrip("/") + ".agprof"
    if name is None:
        cap_file = os.path.join(capture_dir, "capture.json")
        name = json.load(open(cap_file)).get("name") if os.path.exists(cap_file) else None
    name = name or os.path.basename(capture_dir)
    if findings is None and os.path.exists(os.path.join(capture_dir, "findings.json")):
        findings = json.load(open(os.path.join(capture_dir, "findings.json")))
    run, summ = build_run(capture_dir, name)
    if also_json:
        with open(path[: -len(".agprof")] + ".run.json", "w") as f:
            f.write(dumps(run))
    manifest = write_bundle(run, path, findings)
    return path, manifest, summ


# ----------------------------------------------------------------------------------------------------------------- read
def read_manifest(path):
    with zipfile.ZipFile(path) as z:
        return json.loads(z.read("manifest.json"))


def check_bundle(path):
    """Validate a bundle. Returns (problems, notes): problems make the bundle unusable or misleading, notes inform."""
    problems, notes = [], []
    with zipfile.ZipFile(path) as z:
        bad = z.testzip()
        if bad:
            problems.append(f"corrupt entry {bad}")
        names = set(z.namelist())
        if "manifest.json" not in names:
            return ["no manifest.json"], notes
        m = json.loads(z.read("manifest.json"))
        if m.get("format") != FORMAT:
            problems.append(f"format {m.get('format')}, this tool reads {FORMAT}")
        for info in z.infolist():
            if info.file_size > 64 << 20:
                problems.append(f"{info.filename} is {info.file_size >> 20} MB (limit 64)")
        if "manifest.json" in names and z.getinfo("manifest.json").file_size > 200_000:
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
                if len(first) > 1 and np.any(np.diff(first) < 0):
                    problems.append(f"{c['entry']}: rows not sorted by time")
                if sec == "series":
                    for col in S[sec]["cols"][1:]:
                        frac = float(np.mean(np.isnan(t[col["name"]]))) if c["rows"] else 0.0
                        if frac > 0.2:
                            notes.append(f"series {col['name']}: {frac:.0%} of samples missing")
            notes.append(f"section {sec}: {rows} rows in {len(S[sec]['chunks'])} chunk(s)")
        for sec in ("overview", "steps", "kernels"):
            if sec in S and S[sec]["entry"] not in names:
                problems.append(f"missing entry {S[sec]['entry']}")
        for proc, f in (S.get("flames") or {}).items():
            if f["entry"] not in names:
                problems.append(f"missing entry {f['entry']}")
        cap = m["capture"]
        if cap.get("complete") is False:
            notes.append("capture is incomplete (the run was interrupted)")
        for hook, state in (cap.get("hooks") or {}).items():
            notes.append(f"hook {hook}: {state}")
        for sec, err in (cap.get("build_problems") or {}).items():
            problems.append(f"section {sec} failed to build: {err}")
        fl = cap["collectors"].get("flames")
        if fl:
            notes.append(f"flames: {json.dumps(fl)[:300]}")
        notes.append(f"kernels: {cap['collectors']['kernels']}; hook errors: {cap.get('hook_errors')}")
    return problems, notes
