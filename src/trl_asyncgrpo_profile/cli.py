"""
agprof: command line for trl-asyncgrpo-profile.

    agprof exec -- vllm serve ...       start a command so py-spy can attach to its Python processes
    agprof build <capture_dir>          capture dir -> <capture_dir>.agprof
    agprof check <bundle>               validate a bundle
    agprof ls <path>...                 one line per bundle
    agprof view <path>...               local viewer over every bundle under the paths
"""

import argparse
import http.server
import json
import mimetypes
import os
import re
import sys
import webbrowser


HERE = os.path.dirname(os.path.abspath(__file__))
VIEWER = os.path.join(HERE, "viewer")
INJECT = os.path.join(HERE, "capture", "inject")


def find_bundles(paths):
    out = []
    for p in paths:
        if os.path.isdir(p):
            for root, _, files in os.walk(p):
                out += [os.path.join(root, f) for f in sorted(files) if f.endswith(".agprof")]
        elif p.endswith(".agprof"):
            out.append(p)
    return out


def cmd_exec(args):
    cmd = args.cmd[1:] if args.cmd[:1] == ["--"] else args.cmd
    if not cmd:
        sys.exit("usage: agprof exec -- <command>")
    os.environ["PYTHONPATH"] = INJECT + (os.pathsep + os.environ["PYTHONPATH"] if os.environ.get("PYTHONPATH") else "")
    os.execvp(cmd[0], cmd)


def cmd_build(args):
    from .build.bundle import build_bundle, check_bundle

    path, manifest, summ = build_bundle(args.capture_dir, args.out, name=args.name, also_json=args.json)
    print(f"wrote {path}: {os.path.getsize(path) / 1e6:.2f} MB")
    print(json.dumps(manifest["summary"], indent=1))
    problems, _ = check_bundle(path)
    for p in problems:
        print("PROBLEM:", p)
    if args.summary:
        with open(args.summary, "w") as f:
            json.dump(summ, f, indent=1, default=lambda x: None)
    return 1 if problems else 0


def cmd_check(args):
    from .build.bundle import check_bundle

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


def _fmt(v, suffix="", scale=1.0, nd=1):
    return "–" if v is None else f"{v * scale:.{nd}f}{suffix}"


def cmd_ls(args):
    from .build.bundle import read_manifest

    print(f"{'run':40} {'steps':>5} {'step s':>7} {'compute':>8} {'starved':>8} {'stale':>6} {'tok/s':>8} {'samples/min':>11}")
    for path in find_bundles(args.paths):
        s = read_manifest(path)["summary"]
        print(f"{s['name'][:40]:40} {s['steps']:>5} {_fmt(s.get('step_mean'), nd=2):>7} {_fmt(s.get('busy'), '%', 100, 0):>8} "
              f"{_fmt(s.get('wait'), '%', 100, 0):>8} {_fmt(s.get('stale_tok'), '%', 100, 0):>6} {_fmt(s.get('tok_s'), nd=0):>8} "
              f"{_fmt(s.get('samples_min'), nd=0):>11}")  # fmt: skip
    return 0


def make_index(bundles):
    from .build.bundle import read_manifest

    rows = []
    for i, path in enumerate(bundles):
        try:
            rows.append({**read_manifest(path)["summary"], "file": f"b/{i}/{os.path.basename(path)}"})
        except Exception as e:  # noqa: BLE001
            print(f"skipping {path}: {e!r}", file=sys.stderr)
    rows.sort(key=lambda r: r.get("date", ""), reverse=True)
    return rows


def make_handler(bundles):
    index = json.dumps(make_index(bundles)).encode()

    class Handler(http.server.BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *a):
            pass

        def _send(self, body, ctype, status=200, extra=None):
            self.send_response(status)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-cache")
            for k, v in (extra or {}).items():
                self.send_header(k, v)
            self.end_headers()
            if self.command != "HEAD":
                self.wfile.write(body)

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
            with open(path, "rb") as f:
                f.seek(a)
                self._send(f.read(b - a + 1) if self.command != "HEAD" else b"\0" * (b - a + 1), ctype, status, extra)

        def do_GET(self):
            path = self.path.split("?")[0]
            if path == "/index.json":
                return self._send(index, "application/json")
            m = re.fullmatch(r"/b/(\d+)/[^/]+", path)
            if m and int(m.group(1)) < len(bundles):
                return self._file(bundles[int(m.group(1))], "application/octet-stream")
            rel = "index.html" if path == "/" else path.lstrip("/")
            full = os.path.realpath(os.path.join(VIEWER, rel))
            if not full.startswith(os.path.realpath(VIEWER) + os.sep) or not os.path.isfile(full):
                return self._send(b"not found", "text/plain", 404)
            self._file(full, mimetypes.guess_type(full)[0] or "application/octet-stream")

        do_HEAD = do_GET

    return Handler


def cmd_view(args):
    bundles = find_bundles(args.paths)
    server = http.server.ThreadingHTTPServer((args.host, args.port), make_handler(bundles))
    url = f"http://{args.host}:{server.server_address[1]}/"
    print(f"{len(bundles)} bundle(s) at {url}  (Ctrl-C to stop; drop more .agprof files on the page)", flush=True)
    if not args.no_browser:
        try:
            webbrowser.open(url)
        except Exception:  # noqa: BLE001
            pass
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(prog="agprof", description="Profile and view TRL AsyncGRPOTrainer runs.")
    sub = ap.add_subparsers(dest="command", required=True)
    p = sub.add_parser("exec", help="run a command so py-spy can attach to its Python processes")
    p.add_argument("cmd", nargs=argparse.REMAINDER)
    p.set_defaults(fn=cmd_exec)
    p = sub.add_parser("build", help="capture directory -> .agprof bundle")
    p.add_argument("capture_dir")
    p.add_argument("-o", "--out")
    p.add_argument("--name")
    p.add_argument("--json", action="store_true", help="also write the run as one JSON file")
    p.add_argument("--summary", help="write the builder's summary numbers to this JSON file")
    p.set_defaults(fn=cmd_build)
    p = sub.add_parser("check", help="validate bundles")
    p.add_argument("paths", nargs="+")
    p.set_defaults(fn=cmd_check)
    p = sub.add_parser("ls", help="one line per bundle")
    p.add_argument("paths", nargs="+")
    p.set_defaults(fn=cmd_ls)
    p = sub.add_parser("view", help="local viewer")
    p.add_argument("paths", nargs="*", default=["."])
    p.add_argument("--port", type=int, default=0)
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--no-browser", action="store_true")
    p.set_defaults(fn=cmd_view)
    args = ap.parse_args(argv)
    sys.exit(args.fn(args) or 0)


if __name__ == "__main__":
    main()
