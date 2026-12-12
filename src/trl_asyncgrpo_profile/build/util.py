"""Helpers the build modules share: JSONL reading, quantiles, interval sums, py-spy frame names."""

import json
import re


try:  # 2-3x faster than json on the large JSONL files; json reads what it rejects (NaN, lone surrogates)
    from orjson import loads as _fast_loads
except ImportError:
    _fast_loads = json.loads


def _loads(line):
    try:
        return _fast_loads(line)
    except ValueError:
        return json.loads(line.decode("utf-8", "replace"))


def jl(path, need_k=True):
    """Records of one JSONL file (with a `k` unless `need_k` is False); a line that does not parse (cut by a crash or
    a copy) is skipped, and a missing file has none."""
    out = []
    try:
        with open(path, "rb") as f:
            for line in f:
                line = line.strip()
                if line:
                    try:
                        r = _loads(line)
                    except ValueError:
                        continue
                    if isinstance(r, dict) and (not need_k or "k" in r):
                        out.append(r)
    except OSError:
        pass
    return out


def quantile(v, q):
    v = sorted(v)
    return round(v[min(len(v) - 1, int(q * len(v)))], 3) if v else None


def union_len(ivs):
    """Seconds covered by at least one of the (t0, t1) intervals."""
    total, end = 0.0, -float("inf")
    for a, b in sorted(ivs):
        if b <= end:
            continue
        total += b - max(a, end)
        end = b
    return total


def merge(ivs, gap=0.0):
    """The intervals merged where they overlap or are less than `gap` apart, sorted, as [t0, t1] lists."""
    out = []
    for a, b in sorted(ivs):
        if out and a <= out[-1][1] + gap:
            out[-1][1] = max(out[-1][1], b)
        else:
            out.append([a, b])
    return out


def subtract(a, b):
    """The parts of the intervals `a` that no interval of `b` covers. Both sorted and non-overlapping."""
    out, j = [], 0
    for x0, x1 in a:
        cur = x0
        while j < len(b) and b[j][1] <= cur:
            j += 1
        k = j
        while k < len(b) and b[k][0] < x1:
            if b[k][0] > cur:
                out.append((cur, b[k][0]))
            cur = max(cur, b[k][1])
            k += 1
        if cur < x1:
            out.append((cur, x1))
    return out


# py-spy frames: `function (file:line)`. Paths are cut to the module path under site-packages or the stdlib, else the
# base name (py-spy already shortens them; this also covers --full-filenames and paths it could not shorten).
_LIB_PATH = re.compile(r"\((?:[^():]*/)?(?:site-packages|dist-packages|lib/python3\.\d+)/([^():]+):(\d+)\)")
_ANY_PATH = re.compile(r"\((/[^():]*/)([^/():]+):(\d+)\)")


def clean_frame(f):
    return _ANY_PATH.sub(r"(\2:\3)", _LIB_PATH.sub(r"(\1:\2)", f))
