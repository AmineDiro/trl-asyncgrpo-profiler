"""
Stand-ins for the remote services huggingface_hub's `Sandbox` (2.5.0) talks to, on one local HTTP server: the HF Jobs
API (whoami, run_job, inspect_job, list_jobs, cancel_job), the in-job `sbx-server` (health, exec as an NDJSON event
stream, file stat/read/write, a pool host placing sandboxes; commands run by a local bash) and an OpenAI-compatible
chat endpoint for the agent's model calls.
Point `HF_ENDPOINT` at `start()`'s URL before huggingface_hub is imported.
"""

import json
import os
import subprocess
import tempfile
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse


PORT = 49983  # huggingface_hub finds the server among the job's expose URLs by `--<port>.`
CANCELLED = []  # job ids cancel_job was called on


class _Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *a):
        pass

    def _json(self, obj, code=200):
        out = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(out)))
        self.end_headers()
        self.wfile.write(out)

    def _body(self):
        n = int(self.headers.get("Content-Length") or 0)
        return self.rfile.read(n) if n else b""

    def _job(self, job_id, stage="RUNNING"):
        base = f"http://127.0.0.1:{self.server.server_address[1]}"
        return {"id": job_id, "createdAt": "2026-01-01T00:00:00.000Z", "dockerImage": "python:3.12",
                "owner": {"id": "u1", "name": "tester", "type": "user"}, "status": {"stage": stage, "exposeUrls": [f"{base}/sbx--{PORT}.{job_id}"]}}  # fmt: skip

    def do_GET(self):
        u = urlparse(self.path)
        q = {k: v[0] for k, v in parse_qs(u.query).items()}
        if u.path == "/api/whoami-v2":
            return self._json({"name": "tester", "type": "user"})
        if u.path.startswith("/api/jobs/") and u.path.count("/") == 3:  # list_jobs: no host to adopt
            return self._json([])
        if u.path.startswith("/api/jobs/"):
            return self._json(self._job(u.path.rsplit("/", 1)[1]))
        if u.path.endswith("/v1/sandboxes"):
            return self._json([])
        if u.path.endswith("/health"):
            return self._json({"status": "ok", "protocol": 3})
        if u.path.endswith("/files/stat"):
            p = q["path"]
            return self._json({"name": os.path.basename(p), "path": p, "type": "file", "size": os.path.getsize(p)})
        if u.path.endswith("/files/read"):
            with open(q["path"], "rb") as f:
                f.seek(int(q.get("offset", 0)))
                data = f.read(int(q["length"])) if "length" in q else f.read()
            self.send_response(200)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
            return
        self._json({"error": "not found"}, 404)

    def do_PUT(self):
        u = urlparse(self.path)
        q = {k: v[0] for k, v in parse_qs(u.query).items()}
        data = self._body()
        if u.path.endswith("/files/write"):
            with open(q["path"], "r+b" if int(q.get("offset", 0)) else "wb") as f:
                f.seek(int(q.get("offset", 0)))
                f.write(data)
            return self._json({})
        self._json({"error": "not found"}, 404)

    def do_DELETE(self):  # a pooled sandbox removed from its host
        self._json({})

    def do_POST(self):
        u = urlparse(self.path)
        body = self._body()
        if u.path.startswith("/api/jobs/") and u.path.endswith("/cancel"):
            CANCELLED.append(u.path.split("/")[-2])
            return self._json({})
        if u.path.startswith("/api/jobs/"):
            return self._json(self._job(f"job{time.monotonic_ns()}"))
        if u.path.endswith("/v1/sandboxes"):  # a pool host places one sandbox
            return self._json({"sandboxes": [{"id": f"s{time.monotonic_ns()}", "token": "sbx-token"}], "rejected": 0})
        if u.path.endswith("/exec"):
            req = json.loads(body)
            cmd = req["cmd"]
            t0 = time.time()
            p = subprocess.run(cmd, shell=isinstance(cmd, str), cwd=req.get("cwd") or tempfile.gettempdir(),
                               capture_output=True, text=True, timeout=req.get("timeout"))  # fmt: skip
            events = [{"event": "stdout", "data": p.stdout}] if p.stdout else []
            events.append({"event": "exit", "exit_code": p.returncode, "duration_ms": int((time.time() - t0) * 1000)})
            out = "".join(json.dumps(e) + "\n" for e in events).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/x-ndjson")
            self.send_header("Content-Length", str(len(out)))
            self.end_headers()
            self.wfile.write(out)
            return
        if u.path.endswith("/v1/chat/completions"):
            time.sleep(0.05)  # the model takes a moment
            return self._json({"id": "c1", "object": "chat.completion", "created": 0, "model": "m",
                               "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": "ok"}}],
                               "usage": {"prompt_tokens": 11, "completion_tokens": 3, "total_tokens": 14}})  # fmt: skip
        self._json({"error": "not found"}, 404)


def start():
    """Serve the stand-ins on a free local port, in a thread. Returns the base URL."""
    srv = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return f"http://127.0.0.1:{srv.server_address[1]}"
