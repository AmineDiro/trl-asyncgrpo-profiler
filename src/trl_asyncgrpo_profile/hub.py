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
    huggingface_hub.utils.disable_progress_bars()
    return huggingface_hub


def _explain(e, repo):
    name = type(e).__name__
    if name in ("RepositoryNotFoundError", "GatedRepoError"):
        return Fail(f"{repo}: no such dataset repo, or no access to it with the current token (hf auth login)")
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
