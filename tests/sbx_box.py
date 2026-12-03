"""
Real Harbor pieces for the sandbox tests, with no container: `LocalBox` is a Harbor `BaseEnvironment` whose "box" is
a directory, with commands run by a local bash and the box paths (/logs, /tests, /solution, ...) rewritten to that
directory. Plus a task Harbor's oracle agent can solve, a stub inference engine (the remote service), and a capture
proxy built like OpenEnv's: a Starlette app whose route sends the call upstream through OpenEnv's own InferenceClient.
"""

import asyncio
import json
import os
import re
import shutil
import subprocess
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from harbor.environments.base import BaseEnvironment, ExecResult


BOX_ROOTS = ("logs", "tests", "solution", "installed-agent", "runtime", "app", "workspace")
_BOX_PATH = re.compile(r"(?<![\w./-])/(%s)(?=/|\b)" % "|".join(BOX_ROOTS))


class LocalBox(BaseEnvironment):
    """A sandbox that is a directory on this machine."""

    @staticmethod
    def type():
        return "local-box"

    def _validate_definition(self):
        pass

    def _p(self, path):
        return self._cmd(str(path))

    def _cmd(self, command):
        return _BOX_PATH.sub(lambda m: str(self.root) + "/" + m.group(1), command)

    async def start(self, force_build):
        self.root = Path(self.trial_paths.trial_dir) / "box"
        for d in BOX_ROOTS:
            (self.root / d).mkdir(parents=True, exist_ok=True)
        for d in ("agent", "verifier", "artifacts"):
            (self.root / "logs" / d).mkdir(parents=True, exist_ok=True)
        await asyncio.sleep(0.05)  # a box takes a moment to come up

    async def stop(self, delete):
        await asyncio.sleep(0.01)
        if delete:
            shutil.rmtree(self.root, ignore_errors=True)

    async def exec(self, command, cwd=None, env=None, timeout_sec=None, user=None):
        merged = self._merge_env(env) or {}
        proc = await asyncio.create_subprocess_exec(
            "bash", "-c", self._cmd(command), cwd=self._p(cwd) if cwd else str(self.root / "app"),
            env={**os.environ, **merged}, stdout=subprocess.PIPE, stderr=subprocess.PIPE)  # fmt: skip
        try:
            out, err = await asyncio.wait_for(proc.communicate(), timeout_sec)
        except asyncio.TimeoutError:
            proc.kill()
            out, err = await proc.communicate()
        return ExecResult(stdout=out.decode(), stderr=err.decode(), return_code=proc.returncode)

    async def upload_file(self, source_path, target_path):
        os.makedirs(os.path.dirname(self._p(target_path)), exist_ok=True)
        shutil.copy(source_path, self._p(target_path))

    async def upload_dir(self, source_dir, target_dir):
        shutil.copytree(source_dir, self._p(target_dir), dirs_exist_ok=True)
        for sh in Path(self._p(target_dir)).rglob("*.sh"):  # scripts name box paths too
            sh.write_text(self._cmd(sh.read_text()))

    async def download_file(self, source_path, target_path):
        os.makedirs(os.path.dirname(str(target_path)), exist_ok=True)
        shutil.copy(self._p(source_path), target_path)

    async def download_dir(self, source_dir, target_dir):
        if os.path.isdir(self._p(source_dir)):
            shutil.copytree(self._p(source_dir), target_dir, dirs_exist_ok=True)


SOLVE = """#!/bin/bash
ls / > /dev/null
python3 -c 'import time; t = time.time()
while time.time() - t < 0.3: pass'
for i in 1 2; do
python3 - <<'PY'
import json, os, urllib.request
req = urllib.request.Request(os.environ["PROXY_URL"] + "/v1/chat/completions", method="POST",
    data=json.dumps({"model": "m", "messages": [{"role": "user", "content": "hi"}]}).encode(),
    headers={"Authorization": "Bearer " + os.environ["OPENAI_API_KEY"], "Content-Type": "application/json"})
print(json.load(urllib.request.urlopen(req))["choices"][0]["message"]["content"])
PY
done
echo done > /app/answer.txt
"""
TEST = """#!/bin/bash
grep -q done /app/answer.txt && echo 1 > /logs/verifier/reward.txt || echo 0 > /logs/verifier/reward.txt
"""


def make_task(root):
    """A task the oracle solves: its solution makes two model calls through the proxy and writes the answer."""
    task = Path(root) / "count-files"
    for d in ("environment", "solution", "tests"):
        (task / d).mkdir(parents=True, exist_ok=True)
    (task / "instruction.md").write_text("Write done to /app/answer.txt.\n")
    (task / "task.toml").write_text('[verifier]\ntimeout_sec = 120.0\n\n[agent]\ntimeout_sec = 120.0\n')
    (task / "environment" / "Dockerfile").write_text("FROM python:3.12-slim\n")
    (task / "solution" / "solve.sh").write_text(SOLVE)
    (task / "tests" / "test.sh").write_text(TEST)
    return task


def trial_config(task, trials_dir, trial_name, session_id, kwargs=None):
    from harbor.models.trial.config import AgentConfig, EnvironmentConfig, TaskConfig, TrialConfig, VerifierConfig

    # what OpenEnv's build_trial_config gives Harbor, with the oracle agent and the local box
    return TrialConfig(
        task=TaskConfig(path=Path(task)),
        agent=AgentConfig(name="oracle", env={"OPENAI_API_KEY": session_id, "PROXY_URL": os.environ["PROXY_URL"]}, kwargs=kwargs or {}),
        environment=EnvironmentConfig(import_path="sbx_box:LocalBox", delete=True),
        verifier=VerifierConfig(),
        trial_name=trial_name,
        trials_dir=Path(trials_dir),
    )


async def run_trial(task, trials_dir, trial_name, session_id, kwargs=None):
    from harbor.trial.trial import Trial

    trial = await Trial.create(trial_config(task, trials_dir, trial_name, session_id, kwargs))
    return await trial.run()


# ------------------------------------------------------------------------------------------ model stand-ins
class _Engine(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        out = json.dumps({"id": "c1", "object": "chat.completion", "model": body.get("model", "m"),
                          "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": "ok"}}],
                          "usage": {"prompt_tokens": 11, "completion_tokens": 3, "total_tokens": 14}}).encode()  # fmt: skip
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(out)))
        self.end_headers()
        self.wfile.write(out)


def start_engine():
    """The inference engine: the one remote service, stood in by a local HTTP server. Returns its URL."""
    srv = ThreadingHTTPServer(("127.0.0.1", 0), _Engine)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return f"http://127.0.0.1:{srv.server_address[1]}"


def proxy_app(engine_url):
    """The capture proxy's shape: an ASGI app taking the agent's call, forwarding it with OpenEnv's InferenceClient."""
    from openenv.core.harness.capture.upstream import InferenceClient
    from starlette.applications import Starlette
    from starlette.responses import JSONResponse
    from starlette.routing import Route

    client = InferenceClient(engine_url, capture_level="text")

    async def chat(request):
        return JSONResponse(await client.completion(await request.json()))

    return Starlette(routes=[Route("/v1/chat/completions", chat, methods=["POST"])])


async def serve(app, port):
    import uvicorn

    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning"))
    task = asyncio.ensure_future(server.serve())
    while not server.started:
        await asyncio.sleep(0.02)
    return server, task
