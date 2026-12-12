"""agprof: command line for trl-asyncgrpo-profile. Only `build` needs numpy; nothing here imports trl or torch."""

import argparse
import errno
import json
import os
import sys


HERE = os.path.dirname(os.path.abspath(__file__))
VIEWER = os.path.join(HERE, "viewer")
INJECT = os.path.join(HERE, "capture", "inject")

OVERVIEW = """agprof: profile TRL AsyncGRPOTrainer runs and look at where the time goes.

Look at runs
  agprof view [PATH...]                  open the viewer on every .agprof under the paths
                                           agprof view runs/
  agprof view --repo USER/NAME           the same for bundles kept in a Hub dataset repo
                                           agprof view --repo me/profiles
  agprof ls [PATH...]                    one line of headline numbers per bundle
                                           agprof ls runs/
  agprof check PATH...                   validate bundles and list what was not captured
                                           agprof check runs/a.agprof

Share and annotate
  agprof push BUNDLE... --repo USER/NAME upload to a (private) Hub dataset repo
                                           agprof push runs/*.agprof --repo me/profiles
  agprof push BUNDLE... --space USER/NAME publish as a (private) Space with the viewer
                                           agprof push runs/*.agprof --space me/asyncgrpo-runs
  agprof pull --repo USER/NAME [DEST]    download a repo's bundles
                                           agprof pull --repo me/profiles runs/
  agprof annotate BUNDLE [FINDINGS.json] attach written findings, a label, a tag
                                           agprof annotate a.agprof --label "8 GPUs" --tag fix

Capture (in the training environment)
  agprof exec -- COMMAND                 start vLLM so its CPU stacks can be sampled
                                           agprof exec -- vllm serve MODEL --port 8000
  agprof exec --out DIR -- COMMAND       profile the command's trainer into DIR, or record an OpenEnv server's sandboxes
                                           agprof exec --out profiles/my-run -- python train.py
                                           agprof exec --out profiles/my-run -- openenv harbor serve ...
  agprof sandbox CAPTURE_DIR [TRIAL]     a trial's sandbox timeline: phases, commands, model calls
                                           agprof sandbox profiles/my-run
  agprof build CAPTURE_DIR               capture directory -> .agprof (profile() does this itself)
                                           agprof build profiles/my-run

`agprof COMMAND --help` explains each one.
Or in the training script: with profile(trainer, "profiles/my-run"): trainer.train()
"""


def _fail(msg):
    from .bundlefile import Fail

    raise Fail(msg)


def find_bundles(paths, must=True):
    out = []
    for p in paths:
        if os.path.isdir(p):
            for root, _, files in os.walk(p):
                out += [os.path.join(root, f) for f in sorted(files) if f.endswith(".agprof")]
        elif os.path.exists(p):
            out.append(p)
        else:
            _fail(f"{p}: no such file or directory")
    if must and not out:
        _fail(f"no .agprof bundles under {', '.join(paths)} (profile() writes one next to its capture directory; `agprof build DIR` makes one from a capture)")
    return out


# ----------------------------------------------------------------------------------------------------------------- exec
def cmd_exec(args):
    cmd = args.cmd[1:] if args.cmd[:1] == ["--"] else args.cmd
    if not cmd:
        _fail("usage: agprof exec -- COMMAND [ARGS...]   e.g. agprof exec -- vllm serve MODEL --port 8000")
    if not args.out and (args.pyspy_steps or args.kernel_steps or args.meta):
        _fail("--pyspy-steps, --kernel-steps and --meta profile a trainer: they need --out DIR")
    for flag, v in (("--pyspy-steps", args.pyspy_steps), ("--kernel-steps", args.kernel_steps)):
        a, _, b = (v or "").partition(":")
        if v and not (a.isdigit() and b.isdigit() and int(a) < int(b)):
            _fail(f"{flag} {v}: give optimizer steps as FIRST:LAST, e.g. 20:40 (steps 20 to 39)")
    meta = {}
    for kv in args.meta:
        k, sep, v = kv.partition("=")
        if not sep or not k:
            _fail(f"--meta {kv}: give KEY=VALUE")
        meta[k] = v
    os.environ["PYTHONPATH"] = INJECT + (os.pathsep + os.environ["PYTHONPATH"] if os.environ.get("PYTHONPATH") else "")
    if args.out:
        os.makedirs(os.path.join(args.out, "ext"), exist_ok=True)
        os.environ["AGPROF_OUT"] = os.path.abspath(args.out)
        # this job's GPUs, sampled until the command (this pid, after the exec) exits: a vLLM in its own job is not seen
        # by the trainer's sidecar, whose NVML only lists the trainer job's GPUs
        import subprocess

        env = {**os.environ, "CUDA_VISIBLE_DEVICES": "", "PYTHONPATH": os.path.dirname(HERE) + os.pathsep + os.environ["PYTHONPATH"]}
        subprocess.Popen([sys.executable, "-m", "trl_asyncgrpo_profile.capture.sidecar", "--out", os.environ["AGPROF_OUT"],
                          "--parent", str(os.getpid()), "--gpu-log", *cmd[:3]], env=env, stdin=subprocess.DEVNULL,
                         stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)  # fmt: skip
    if args.pyspy_steps:
        os.environ["AGPROF_PYSPY_STEPS"] = args.pyspy_steps
    if args.kernel_steps:
        os.environ["AGPROF_KERNEL_STEPS"] = args.kernel_steps
    if meta:
        os.environ["AGPROF_META"] = json.dumps({**json.loads(os.environ.get("AGPROF_META") or "{}"), **meta})
    try:
        os.execvp(cmd[0], cmd)
    except FileNotFoundError:
        _fail(f"{cmd[0]}: command not found")


# -------------------------------------------------------------------------------------------------------------- sandbox
def cmd_sandbox(args):
    from .build.sandbox import timeline_text

    if not os.path.isdir(args.capture_dir):
        _fail(f"{args.capture_dir}: not a capture directory")
    text, ok = timeline_text(args.capture_dir, args.trial)
    print(text)
    return 0 if ok else 2


# ---------------------------------------------------------------------------------------------------------------- build
def cmd_build(args):
    if not os.path.isdir(args.capture_dir):
        _fail(f"{args.capture_dir}: not a capture directory")
    try:
        from .build.bundle import build_bundle
    except ImportError as e:
        _fail(f'agprof build needs numpy ({e.name} is missing): pip install "trl-asyncgrpo-profile[capture]"')
    from .bundlefile import check_bundle

    from .build.legacy import BuildError

    try:
        path, manifest, summ = build_bundle(args.capture_dir, args.out, name=args.name, also_json=args.json)
    except BuildError as e:
        _fail(str(e))
    print(f"wrote {path}: {os.path.getsize(path) / 1e6:.2f} MB")
    print(json.dumps(manifest["summary"], indent=1))
    problems, _ = check_bundle(path)
    for p in problems:
        print("PROBLEM:", p)
    if args.summary:
        with open(args.summary, "w") as f:
            json.dump(summ, f, indent=1, default=lambda x: None)
    return 1 if problems else 0


# ---------------------------------------------------------------------------------------------------------------- check
def cmd_check(args):
    from .bundlefile import check_bundle

    rc = 0
    for path in find_bundles(args.paths):
        problems, notes = check_bundle(path)
        print(f"{path}: {'OK' if not problems else 'PROBLEMS'}")
        for p in problems:
            print("  PROBLEM:", p)
        for n in notes:
            print("  ", n)
        rc |= bool(problems)
    return rc


# ------------------------------------------------------------------------------------------------------------------- ls
def _table(rows):
    def f(v, suffix="", scale=1.0, nd=1):
        return "-" if v is None else f"{v * scale:.{nd}f}{suffix}"

    head = ["run", "tag", "date (UTC)", "steps", "step s", "computing", "starved", "stale", "tok/s", "samples/min"]
    body = [
        [str(s.get("label") or s.get("name", "?")), s.get("tag") or "", s.get("date", ""), str(s.get("steps", "")),
         f(s.get("step_mean"), nd=2), f(s.get("busy"), "%", 100, 0), f(s.get("wait"), "%", 100, 0),
         f(s.get("stale_tok"), "%", 100, 0), f(s.get("tok_s"), nd=0), f(s.get("samples_min"), nd=0)]
        for s in rows
    ]  # fmt: skip
    width = [max(len(r[i]) for r in [head, *body]) for i in range(len(head))]
    lines = []
    for r in [head, *body]:
        lines.append("  ".join(c.ljust(w) if i < 3 else c.rjust(w) for i, (c, w) in enumerate(zip(r, width))).rstrip())
    return "\n".join(lines)


def cmd_ls(args):
    from .bundlefile import read_manifest

    print(_table([read_manifest(p)["summary"] for p in find_bundles(args.paths)]))
    return 0


# ----------------------------------------------------------------------------------------------------------------- view
def make_index(bundles, cache=None):
    """Index rows of `bundles`; `cache` maps (path, mtime) to a row, so only new or rewritten bundles are read."""
    from .bundlefile import Fail, index_row

    cache = {} if cache is None else cache
    rows = []
    for i, path in enumerate(bundles):
        try:
            key = (path, os.stat(path).st_mtime_ns)
            if key not in cache:
                cache[key] = index_row(path, f"b/{i}/{os.path.basename(path)}")
            rows.append(cache[key])
        except (Fail, OSError) as e:
            print(f"skipping {e}", file=sys.stderr)
    rows.sort(key=lambda r: r.get("date", ""), reverse=True)
    return rows


LAYOUT = 4  # bump when write_extra's layout changes, so bundles rewritten for an older one are rewritten again
UPGRADED = os.path.join(os.environ.get("XDG_CACHE_HOME") or os.path.expanduser("~/.cache"), "agprof", "upgraded")


def served_bundles():
    """`served(path)`: the file to serve for a bundle. A bundle of the old layout (one huge teams member, extras over
    48 MB in one piece) is rewritten once to the current layout in UPGRADED, keyed by its path, size and mtime, and
    that copy is served; the first request for it waits for the rewrite. `start(paths)` rewrites them in the background."""
    import hashlib
    import threading

    from .bundlefile import Fail, upgrade_bundle

    locks, guard = {}, threading.Lock()

    def served(path):
        st = os.stat(path)
        key = hashlib.sha1(f"{os.path.realpath(path)}:{st.st_size}:{st.st_mtime_ns}:{LAYOUT}".encode()).hexdigest()[:16]
        out = os.path.join(UPGRADED, f"{key}-{os.path.basename(path)}")
        none = out + ".same"  # marks a bundle already in the current layout
        with guard:
            lock = locks.setdefault(out, threading.Lock())
        with lock:
            if os.path.exists(out):
                return out
            if os.path.exists(none):
                return path
            os.makedirs(UPGRADED, exist_ok=True)
            try:
                if upgrade_bundle(path, out):
                    print(f"{path}: old layout, rewritten for the viewer to {out}", flush=True)
                    return out
            except (Fail, OSError, ValueError, KeyError, AssertionError) as e:
                print(f"{path}: could not rewrite to the current layout ({e!r}), serving it as it is", file=sys.stderr, flush=True)
                return path
            open(none, "w").close()
            return path

    def start(paths):
        threading.Thread(target=lambda: [served(p) for p in list(paths)], daemon=True).start()

    return served, start


def make_handler(bundles, paths=()):
    """Serve the viewer and `bundles`. With `paths`, an index request rescans them (at most every 5 s): bundles that
    landed since start are appended (so the URLs of the others don't move) and rewritten ones are read again."""
    import gzip
    import http.server
    import mimetypes
    import re
    import threading
    import time

    cache, lock, scanned = {}, threading.Lock(), [time.monotonic()]

    def index(bs):
        with lock:  # one reader at a time: a request waits for the read-ahead instead of reading the same bundles again
            return make_index(bs, cache)

    threading.Thread(target=index, args=(list(bundles),), daemon=True).start()  # the runs table, read ahead
    served, start = served_bundles()
    start(bundles)

    class Handler(http.server.BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *a):
            pass

        def _send(self, body, ctype, status=200, extra=None, length=None):
            self.send_response(status)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body) if length is None else length))
            self.send_header("Cache-Control", "no-cache")
            for k, v in (extra or {}).items():
                self.send_header(k, v)
            self.end_headers()
            if self.command != "HEAD":
                self.wfile.write(body)

        def _text(self, body, ctype):  # gzipped when the browser takes it (a forwarded port can be a slow link)
            if "gzip" not in self.headers.get("Accept-Encoding", ""):
                return self._send(body, ctype)
            self._send(gzip.compress(body, 6), ctype, extra={"Content-Encoding": "gzip", "Vary": "Accept-Encoding"})

        def _file(self, path, ctype):
            size = os.path.getsize(path)
            m = re.fullmatch(r"bytes=(\d*)-(\d*)", self.headers.get("Range", ""))
            a, b, status, extra = 0, size - 1, 200, {"Accept-Ranges": "bytes"}
            if m and (m.group(1) or m.group(2)):
                if m.group(1):
                    a, b = int(m.group(1)), min(int(m.group(2)) if m.group(2) else size - 1, size - 1)
                else:
                    a = max(0, size - int(m.group(2)))
                if a > b:
                    return self._send(b"", ctype, 416, {"Content-Range": f"bytes */{size}"})
                status, extra["Content-Range"] = 206, f"bytes {a}-{b}/{size}"
            if self.command == "HEAD":
                return self._send(b"", ctype, status, extra, length=b - a + 1)
            with open(path, "rb") as f:
                f.seek(a)
                self._send(f.read(b - a + 1), ctype, status, extra)

        def do_GET(self):
            path = self.path.split("?")[0]
            if path == "/index.json":
                if time.monotonic() - scanned[0] > 5:  # a rescan of a large tree takes seconds: at most every 5 s
                    scanned[0] = time.monotonic()
                    new = [p for p in find_bundles(paths, must=False) if p not in bundles]
                    bundles.extend(new)
                    start(new)
                return self._text(json.dumps(index(bundles)).encode(), "application/json")
            m = re.fullmatch(r"/b/(\d+)/[^/]+", path)
            if m and int(m.group(1)) < len(bundles):
                return self._file(served(bundles[int(m.group(1))]), "application/octet-stream")
            rel = "index.html" if path == "/" else path.lstrip("/")
            full = os.path.realpath(os.path.join(VIEWER, rel))
            if not full.startswith(os.path.realpath(VIEWER) + os.sep) or not os.path.isfile(full):
                return self._send(b"not found", "text/plain", 404)
            with open(full, "rb") as f:
                self._text(f.read(), mimetypes.guess_type(full)[0] or "application/octet-stream")

        do_HEAD = do_GET

    return Handler


def cmd_view(args):
    import http.server

    paths = list(args.paths)
    if args.repo:
        from . import hub

        dest = hub.cache_dir(args.repo)
        print(f"pulling {args.repo} ...", flush=True)
        hub.pull(args.repo, dest)
        paths.append(dest)
    if not paths:
        paths = ["."]
    bundles = find_bundles(paths, must=False)
    handler = make_handler(bundles, paths)
    try:
        server = http.server.ThreadingHTTPServer((args.host, args.port), handler)
    except OSError as e:
        if e.errno != errno.EADDRINUSE:
            raise
        server = http.server.ThreadingHTTPServer((args.host, 0), handler)
        print(f"port {args.port} is in use, using {server.server_address[1]} instead")
    port = server.server_address[1]
    url = f"http://{args.host}:{port}/"
    if bundles:
        print(f"{len(bundles)} run{'s' if len(bundles) != 1 else ''} at {url}")
    else:
        print(f"no .agprof bundles under {', '.join(paths)}: the page at {url} opens empty, drop .agprof files on it")
    remote = bool(os.environ.get("SSH_CONNECTION"))
    if remote and args.host in ("127.0.0.1", "localhost"):
        import getpass
        import socket

        print(f"this is a remote shell. On your own machine run:\n  ssh -N -L {port}:127.0.0.1:{port} {getpass.getuser()}@{socket.getfqdn()}\nthen open {url}")
    print("Ctrl-C to stop", flush=True)
    if not args.no_browser and not remote:
        import webbrowser

        try:
            webbrowser.open(url)
        except Exception:  # noqa: BLE001
            pass
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print()
    return 0


# ------------------------------------------------------------------------------------------------------------------ hub
def cmd_push(args):
    from . import hub

    if bool(args.repo) == bool(args.space):
        _fail("give one destination: --repo USER/NAME (dataset repo) or --space USER/NAME (a Space with the viewer)")
    if args.remove and not args.space:
        _fail("--remove works with --space")
    if not args.bundles and not (args.space and args.remove):
        _fail("give at least one bundle (or --space USER/NAME --remove RUN)")
    bundles = find_bundles(args.bundles) if args.bundles else []
    if args.space:
        rows, removed = hub.push_space(bundles, args.space, private=not args.public, title=args.title, remove=args.remove, viewer_dir=VIEWER)
        did = ([f"published {len(bundles)} run{'s' if len(bundles) != 1 else ''}"] if bundles else []) + ([f"removed {', '.join(removed)}"] if removed else [])
        print(f"{' and '.join(did)}: {len(rows)} run{'s' if len(rows) != 1 else ''} in the Space")
        print(f"https://huggingface.co/spaces/{args.space}")
        # read the visibility back: the Space is created private, but an existing one keeps its own setting
        try:
            private = hub.space_is_private(args.space)
        except Exception:  # noqa: BLE001
            private = None
        if private is False and not args.public:
            print(f"WARNING: {args.space} is PUBLIC: anyone can read these profiles. It was not made public by this command; "
                  "set it private in the Space's settings if that is not intended.", file=sys.stderr)  # fmt: skip
        elif private is not None:
            print(f"the Space is {'private' if private else 'public'}")
        return 0
    rows = hub.push(bundles, args.repo, private=not args.public, path_in_repo=args.path_in_repo)
    print(f"pushed {len(bundles)} bundle{'s' if len(bundles) != 1 else ''} to https://huggingface.co/datasets/{args.repo} ({len(rows)} in its index)")
    print(f"look at them from anywhere with: agprof view --repo {args.repo}")
    return 0


def cmd_pull(args):
    from . import hub

    dest = args.dest or args.repo.split("/")[-1]
    hub.pull(args.repo, dest)
    n = len(find_bundles([dest], must=False))
    print(f"{n} bundle{'s' if n != 1 else ''} in {dest.rstrip('/')}/ (agprof view {dest})")
    return 0


# ------------------------------------------------------------------------------------------------------------- annotate
def cmd_annotate(args):
    from .bundlefile import annotate_bundle, read_findings

    current = read_findings(args.bundle)
    if args.show:
        if current is None:
            print(f"{args.bundle}: no findings")
        else:
            print(json.dumps(current, indent=2, ensure_ascii=False))
        return 0
    if args.findings is None and args.label is None and args.tag is None:
        _fail("give a findings JSON file, or --label / --tag, or --show")
    if args.findings is not None:
        try:
            with open(args.findings) as f:
                findings = json.load(f)
        except FileNotFoundError:
            _fail(f"{args.findings}: no such file")
        except json.JSONDecodeError as e:
            _fail(f"{args.findings}: not valid JSON ({e})")
    else:
        findings = dict(current or {})
    if args.label is not None:
        findings["label"] = args.label
    if args.tag is not None:
        findings["tag"] = args.tag
    m = annotate_bundle(args.bundle, findings)
    print(f"{args.bundle}: label {m['summary']['label']!r}, tag {m['summary']['tag']!r}, {len(findings.get('items') or [])} finding(s)")
    return 0


# ----------------------------------------------------------------------------------------------------------------- main
def parser():
    ap = argparse.ArgumentParser(prog="agprof", description="Profile TRL AsyncGRPOTrainer runs and look at where the time goes.")
    sub = ap.add_subparsers(dest="command", metavar="COMMAND")

    def add(name, fn, help, epilog):
        p = sub.add_parser(name, help=help, description=help[0].upper() + help[1:] + ".", epilog=epilog,
                           formatter_class=argparse.RawDescriptionHelpFormatter)  # fmt: skip
        p.set_defaults(fn=fn)
        return p

    p = add("view", cmd_view, "open the viewer on bundles from disk or from a Hub dataset repo",
            "examples:\n  agprof view                      every .agprof under the current directory\n  agprof view runs/ a.agprof\n"
            "  agprof view --repo me/profiles   bundles pushed with `agprof push`\n\nThe page is served from this machine only. "
            "Over SSH the command prints the `ssh -L` line to reach it.\nMore files can be dropped on the page.")  # fmt: skip
    p.add_argument("paths", nargs="*", metavar="PATH", help="bundles or directories to search (default: the current directory)")
    p.add_argument("--repo", metavar="USER/NAME", help="also show the bundles of this Hub dataset repo (needs the [hub] extra)")
    p.add_argument("--port", type=int, default=8123, help="port to serve on (default 8123; another one is picked if it is taken)")
    p.add_argument("--host", default="127.0.0.1", help="address to bind (default 127.0.0.1: this machine only)")
    p.add_argument("--no-browser", action="store_true", help="do not try to open a browser")

    p = add("ls", cmd_ls, "one line of headline numbers per bundle",
            "example:\n  agprof ls runs/\n\nNumbers are over each run's steady window: mean step time, share of time the trainer\n"
            "computes and waits for rollouts, share of generated tokens dropped as stale, generated tokens/s,\ntrained samples/min.")  # fmt: skip
    p.add_argument("paths", nargs="*", default=["."], metavar="PATH", help="bundles or directories (default: the current directory)")

    p = add("check", cmd_check, "validate bundles and list what was not captured",
            "example:\n  agprof check runs/my-run.agprof\n\nExit code 1 if a bundle is corrupt or misleading. Notes list interrupted captures,\n"
            "hooks that did not attach, missing CPU stacks, and signals with many missing samples.")  # fmt: skip
    p.add_argument("paths", nargs="+", metavar="PATH", help="bundles or directories")

    p = add("push", cmd_push, "upload bundles to a Hub dataset repo, or publish them as a Space with the viewer",
            "examples:\n  agprof push runs/*.agprof --repo me/asyncgrpo-profiles     keep bundles in a dataset repo\n"
            "  agprof push runs/*.agprof --space me/asyncgrpo-runs        a page anyone with access can open\n"
            "  agprof push --space me/asyncgrpo-runs --remove my-run      drop a run from the Space\n\n"
            "Running it again adds or replaces runs and refreshes the viewer files.\nThe repo or Space is created private if it does not exist. "
            "Needs the [hub] extra and a Hub login\n(`hf auth login` or HF_TOKEN).")  # fmt: skip
    p.add_argument("bundles", nargs="*", metavar="BUNDLE", help="bundles or directories")
    p.add_argument("--repo", metavar="USER/NAME", help="dataset repo to push to (bundles and an index, for `agprof view --repo`)")
    p.add_argument("--space", metavar="USER/NAME", help="Space to publish to: the viewer, the bundles and an index, as a static Space")
    p.add_argument("--title", help="title of the Space (default: keep the current one, or 'AsyncGRPO profiles')")
    p.add_argument("--remove", action="append", default=[], metavar="RUN", help="with --space: drop this run (its name, label or file name); repeatable")
    vis = p.add_mutually_exclusive_group()
    vis.add_argument("--private", action="store_true", help="create the repo private (the default)")
    vis.add_argument("--public", action="store_true", help="create the repo public (an existing repo keeps its visibility)")
    p.add_argument("--path-in-repo", default="runs/", metavar="DIR", help="folder in the repo for the bundles (default runs/)")

    p = add("pull", cmd_pull, "download the bundles of a Hub dataset repo",
            "example:\n  agprof pull --repo me/asyncgrpo-profiles runs/\n  agprof view runs/")  # fmt: skip
    p.add_argument("dest", nargs="?", metavar="DEST", help="directory to download into (default: the repo's name)")
    p.add_argument("--repo", required=True, metavar="USER/NAME", help="dataset repo to pull from")

    p = add("annotate", cmd_annotate, "attach written findings, a label or a tag to a bundle",
            'examples:\n  agprof annotate a.agprof findings.json\n  agprof annotate a.agprof --label "8 GPUs, DP=6" --tag fix\n'
            "  agprof annotate a.agprof --show\n\nfindings.json:\n  {\"label\": \"...\", \"tag\": \"...\", \"intro\": \"...\",\n"
            "   \"items\": [{\"h\": \"heading\", \"p\": \"text\", \"btn\": \"button text\",\n"
            "              \"go\": {\"steps\": [a, b], \"layer\": \"blocking\", \"node\": \"sync\"}}]}\n\n"
            "The viewer shows the items as the ranked findings and the label and tag in the run list.\nThe bundle is rewritten in place.")  # fmt: skip
    p.add_argument("bundle", metavar="BUNDLE")
    p.add_argument("findings", nargs="?", metavar="FINDINGS.json", help="findings to attach (replaces what the bundle has)")
    p.add_argument("--label", help="name shown in the run list (kept with the bundle's other findings)")
    p.add_argument("--tag", help="short tag shown next to the label, e.g. baseline, fix")
    p.add_argument("--show", action="store_true", help="print the bundle's findings and change nothing")

    p = add("exec", cmd_exec, "run a command so py-spy can attach to its Python processes, and profile its trainer",
            "examples:\n  agprof exec -- vllm serve MODEL --port 8000\n"
            "  agprof exec --out profiles/my-run -- openenv harbor serve --dataset D --port 8200 ...\n"
            "  agprof exec --out profiles/my-run --pyspy-steps 20:40 -- python train.py ...\n\n"
            "Adds a directory to PYTHONPATH and runs the command. Use it to start vLLM when you\nprofile with pyspy=Steps(...); "
            "without it everything else is still captured.\nWith --out, every transformers Trainer the command builds (TRL's included) has its train()\n"
            "run inside profile(trainer, DIR): no change to the training script. An OpenEnv server\nrecords its sandboxes, "
            "trials and model calls into DIR/ext/; give it the trainer's DIR,\nso one build has both.")  # fmt: skip
    p.add_argument("--out", metavar="DIR", help="capture directory: profile the command's trainer, or record an OpenEnv server's sandboxes, into it")
    p.add_argument("--pyspy-steps", metavar="FIRST:LAST", help="with --out: CPU stacks over optimizer steps FIRST to LAST - 1 (AGPROF_PYSPY_STEPS)")
    p.add_argument("--kernel-steps", metavar="FIRST:LAST", help="with --out: GPU kernels over optimizer steps FIRST to LAST - 1 (AGPROF_KERNEL_STEPS)")
    p.add_argument("--meta", action="append", default=[], metavar="KEY=VALUE", help="with --out: a field for the run's metadata; repeatable (AGPROF_META)")
    p.add_argument("cmd", nargs=argparse.REMAINDER, metavar="-- COMMAND")

    p = add("sandbox", cmd_sandbox, "print the sandbox timeline of one trial from a capture directory",
            "examples:\n  agprof sandbox profiles/my-run            the trials, then the first one in detail\n"
            "  agprof sandbox profiles/my-run 1a2b      the trial whose hash starts with 1a2b (or its number)\n\n"
            "Phases, every command with its wall time and exit code, model calls, and the level\nreached for each sandbox.")  # fmt: skip
    p.add_argument("capture_dir", metavar="CAPTURE_DIR")
    p.add_argument("trial", nargs="?", metavar="TRIAL", help="trial hash (a prefix is enough) or its number in the list")

    p = add("build", cmd_build, "turn a capture directory into a .agprof bundle",
            "example:\n  agprof build profiles/my-run\n\nprofile() runs this when training ends. Run it by hand on a capture "
            "whose run was\ninterrupted. A findings.json in the capture directory is attached. Needs numpy ([capture] extra).")  # fmt: skip
    p.add_argument("capture_dir", metavar="CAPTURE_DIR")
    p.add_argument("-o", "--out", metavar="FILE", help="bundle to write (default CAPTURE_DIR.agprof)")
    p.add_argument("--name", help="run name (default: the one in the capture)")
    p.add_argument("--json", action="store_true", help="also write the run as one JSON file")
    p.add_argument("--summary", metavar="FILE", help="write the builder's summary numbers to this JSON file")
    return ap


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if not argv:
        print(OVERVIEW, end="")
        return 0
    args = parser().parse_args(argv)
    from .bundlefile import Fail

    try:
        return args.fn(args) or 0
    except Fail as e:
        print(f"agprof: {e}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        return 130


if __name__ == "__main__":
    sys.exit(main())
