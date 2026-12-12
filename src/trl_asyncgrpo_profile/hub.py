"""Keep bundles in a Hugging Face dataset repo: push with an `index.json` of every run in the repo, pull them back."""

import json
import os

from .bundlefile import Fail, index_row


HINT = 'this needs huggingface_hub: pip install "trl-asyncgrpo-profile[hub]"'


def _hub():
    try:
        import huggingface_hub
    except ImportError:
        raise Fail(HINT) from None
    try:
        from huggingface_hub.utils import disable_progress_bars

        disable_progress_bars()
    except ImportError:
        pass
    return huggingface_hub


def _explain(e, repo):
    name = type(e).__name__
    if name in ("RepositoryNotFoundError", "GatedRepoError"):
        return Fail(f"{repo}: no such repo, or no access to it with the current token (hf auth login)")
    if name in ("LocalTokenNotFoundError",):
        return Fail("not logged in to the Hub: run `hf auth login` or set HF_TOKEN")
    if name in ("HfHubHTTPError", "BadRequestError"):
        return Fail(f"the Hub refused the request for {repo}: {str(e).splitlines()[0]}")
    return e


def push(bundles, repo, private=True, path_in_repo="runs"):
    """Upload bundles and rewrite the repo's index.json from the manifests of every bundle in it, in one commit."""
    hf = _hub()
    api = hf.HfApi()
    prefix = path_in_repo.strip("/")
    prefix = prefix + "/" if prefix else ""
    new = {prefix + os.path.basename(p): p for p in bundles}
    try:
        api.create_repo(repo, repo_type="dataset", private=private, exist_ok=True)
        existing = [f for f in api.list_repo_files(repo, repo_type="dataset") if f.endswith(".agprof")]
        rows = []
        for f in existing:
            if f not in new:
                rows.append(index_row(hf.hf_hub_download(repo, f, repo_type="dataset"), f))
        for f, p in new.items():
            rows.append(index_row(p, f))
        rows.sort(key=lambda r: r.get("date", ""), reverse=True)
        ops = [hf.CommitOperationAdd(path_in_repo=f, path_or_fileobj=p) for f, p in new.items()]
        ops.append(hf.CommitOperationAdd(path_in_repo="index.json", path_or_fileobj=json.dumps(rows, indent=1).encode()))
        api.create_commit(repo, repo_type="dataset", operations=ops,
                          commit_message=f"Add {len(new)} profile bundle{'s' if len(new) != 1 else ''}")  # fmt: skip
    except Fail:
        raise
    except Exception as e:  # noqa: BLE001
        raise _explain(e, repo) from None
    return rows


# the title is written as a quoted YAML string: a title with a colon in it is otherwise invalid front matter
SPACE_README = """---
title: {title}
emoji: 🔥
colorFrom: red
colorTo: blue
sdk: static
pinned: false
short_description: Profiled AsyncGRPO training runs
---
Profiles of TRL AsyncGRPOTrainer runs, captured with trl-asyncgrpo-profile and published with `agprof push --space`.
"""
B64 = ".b64.txt"
PIECES, PIECE = ".agprof.pieces/", 1 << 20


def bundle_pieces(path):
    """A bundle as a Space serves it: `runs/<name>.agprof.pieces/` holding the file in base64 text pieces of PIECE bytes
    (`NNNN.b64.txt`) and `info.json` ({"size", "piece"}), so the viewer fetches only the pieces with the members it
    reads. Returns (directory, {path in the Space: bytes})."""
    import base64

    base = f"runs/{os.path.basename(path)[: -len('.agprof')]}{PIECES}"
    with open(path, "rb") as f:
        data = f.read()
    out = {f"{base}{j:04d}{B64}": base64.b64encode(data[a : a + PIECE]) for j, a in enumerate(range(0, len(data), PIECE))}
    out[base + "info.json"] = json.dumps({"size": len(data), "piece": PIECE}).encode()
    return base, out


def push_space(bundles, space, private=True, title=None, remove=(), viewer_dir=None):
    """Publish runs as a static Space: the viewer, each bundle, and an index of every run in the Space, in one commit.

    Bundles are stored as text, in pieces (`bundle_pieces`). A static Space serves text files from its own origin but
    sends binary files through a redirect to the Hub's large-file store on another origin; in a private Space the page
    cannot count on that hop. The viewer fetches the pieces it needs. Runs pushed before the pieces, one base64 file
    each (`runs/<name>.agprof.b64.txt`), are kept as they are, and the viewer reads those whole.
    """
    import base64
    import re
    import tempfile

    hf = _hub()
    api = hf.HfApi()
    new = {}   # directory -> (bundle, {file: bytes})
    for p in bundles:
        base, out = bundle_pieces(p)
        new[base] = (p, out)
    old_b64 = {d[: -len(PIECES)] + ".agprof" + B64 for d in new}   # the same runs pushed in one piece before
    try:
        api.create_repo(space, repo_type="space", space_sdk="static", private=private, exist_ok=True)
        files = api.list_repo_files(space, repo_type="space")
        rows, ops, removed = [], [], []
        with tempfile.TemporaryDirectory() as tmp:
            # runs in pieces: their rows from the Space's index; runs in one base64 file: read back for their row
            listed = {}
            if "index.json" in files:
                with open(hf.hf_hub_download(space, "index.json", repo_type="space")) as f:
                    listed = {r["file"]: r for r in json.load(f)}
            dirs = sorted({f[: f.index(PIECES) + len(PIECES)] for f in files if PIECES in f})
            for f in dirs + [f for f in files if f.endswith(".agprof" + B64)]:
                if f in new or f in old_b64 or (f in dirs and f not in listed):
                    continue
                if f in dirs:
                    row, stem = listed[f], os.path.basename(f[: -len(PIECES)])
                else:
                    local = os.path.join(tmp, os.path.basename(f)[: -len(B64)])
                    with open(hf.hf_hub_download(space, f, repo_type="space")) as src, open(local, "wb") as dst:
                        dst.write(base64.b64decode(src.read()))
                    row, stem = index_row(local, f), os.path.basename(local)[: -len(".agprof")]
                if {row.get("name"), row.get("label"), stem, stem + ".agprof"} & set(remove):
                    ops += [hf.CommitOperationDelete(path_in_repo=x) for x in files if x == f or (f in dirs and x.startswith(f))]
                    removed.append(row.get("name"))
                else:
                    rows.append(row)
            missing = set(remove) - set(removed) if remove else set()
            if missing and not new:
                names = ", ".join(sorted(str(r.get("name")) for r in rows)) or "none"
                raise Fail(f"no run named {', '.join(sorted(missing))} in {space} (runs there: {names})")
            for base, (p, out) in new.items():
                rows.append(index_row(p, base))
                ops += [hf.CommitOperationAdd(path_in_repo=f, path_or_fileobj=data) for f, data in out.items()]
                # pieces of an earlier push of this run beyond the new last one, and the run's old one-piece form
                ops += [hf.CommitOperationDelete(path_in_repo=x) for x in files if (x.startswith(base) and x not in out) or x == base[: -len(PIECES)] + ".agprof" + B64]
        rows.sort(key=lambda r: r.get("date", ""), reverse=True)
        if title is None and "README.md" in files:  # keep the title the Space already has
            with open(hf.hf_hub_download(space, "README.md", repo_type="space")) as f:
                m = re.search(r"^title: (.+)$", f.read(), re.M)
            title = m.group(1).strip() if m else None
            if title and title[0] == title[-1] == '"':  # written quoted, see below
                title = json.loads(title)
        ops.append(hf.CommitOperationAdd(path_in_repo="README.md", path_or_fileobj=SPACE_README.format(title=json.dumps(title or "AsyncGRPO profiles", ensure_ascii=False)).encode()))
        ops.append(hf.CommitOperationAdd(path_in_repo="index.json", path_or_fileobj=json.dumps(rows, indent=1).encode()))
        page = (".html", ".js", ".css")
        viewer = sorted(n for n in os.listdir(viewer_dir) if n.endswith(page))
        for name in viewer:
            ops.append(hf.CommitOperationAdd(path_in_repo=name, path_or_fileobj=os.path.join(viewer_dir, name)))
        for f in files:  # page files at the root that the viewer no longer has (the Space template's style.css, old scripts)
            if "/" not in f and f.endswith(page) and f not in viewer:
                ops.append(hf.CommitOperationDelete(path_in_repo=f))
        what = [f"add {len(new)} run{'s' if len(new) != 1 else ''}"] if new else []
        what += [f"remove {len(removed)} run{'s' if len(removed) != 1 else ''}"] if removed else []
        api.create_commit(space, repo_type="space", operations=ops, commit_message=("Profiles: " + ", ".join(what)) if what else "Refresh the viewer")
    except Fail:
        raise
    except Exception as e:  # noqa: BLE001
        raise _explain(e, space) from None
    return rows, removed


def space_is_private(space):
    """Whether the Space is private right now, read back from the Hub. `--space` only sets the visibility when it creates
    the Space: one that already exists keeps what its settings say, whoever changed them."""
    return bool(_hub().HfApi().space_info(space).private)


def pull(repo, dest):
    """Download every bundle of the repo (and its index.json) into `dest`. Returns the directory."""
    hf = _hub()
    try:
        hf.snapshot_download(repo, repo_type="dataset", allow_patterns=["*.agprof", "index.json"], local_dir=dest)
    except Exception as e:  # noqa: BLE001
        raise _explain(e, repo) from None
    return dest


def cache_dir(repo):
    base = os.environ.get("AGPROF_CACHE") or os.path.join(os.path.expanduser("~"), ".cache", "agprof")
    return os.path.join(base, "hub", repo.replace("/", "--"))
