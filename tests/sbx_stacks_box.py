"""
A Harbor `BaseEnvironment` whose box is a real namespace on this machine: `unshare -Urpmf --mount-proc` gives it its
own user, pid and mount namespaces (uid 0 inside, mapped to the test's user), like a rootless container. `exec` runs
`bash -c` inside through `nsenter`, as root of the box. `NsBox` is a local box the host can see into; `HFStandIn` says
it is an `hf-sandbox`, so the stacks layer treats it as a remote box and runs py-spy inside it (the remote HF server
is the one thing that cannot run here).
"""

import asyncio
import os
import shutil
import subprocess

from harbor.environments.base import BaseEnvironment, ExecResult


def unshare_works():
    try:
        return subprocess.run(["unshare", "-Urpmf", "--mount-proc", "true"], timeout=20).returncode == 0
    except (OSError, subprocess.TimeoutExpired):
        return False


class NsBox(BaseEnvironment):
    @staticmethod
    def type():
        return "ns-box"

    def _validate_definition(self):
        pass

    async def start(self, force_build):
        self.holder = subprocess.Popen(["unshare", "-Urpmf", "--mount-proc", "sleep", "100000"], start_new_session=True)
        for _ in range(200):  # the box's PID 1 (sleep) is the holder's child
            kids = open(f"/proc/{self.holder.pid}/task/{self.holder.pid}/children").read().split()
            if kids:
                self.pid1 = int(kids[0])
                return
            await asyncio.sleep(0.01)
        raise RuntimeError("box did not start")

    async def stop(self, delete):
        self.holder.kill()
        self.holder.wait()

    async def exec(self, command, cwd=None, env=None, timeout_sec=None, user=None):
        cmd = ["nsenter", "-U", "--preserve-credentials", "-p", "-m", "-t", str(self.pid1), "bash", "-c", command]
        proc = await asyncio.create_subprocess_exec(*cmd, cwd=cwd, env={**os.environ, **(env or {})}, stdout=subprocess.PIPE,
                                                    stderr=subprocess.PIPE)  # fmt: skip
        try:
            out, err = await asyncio.wait_for(proc.communicate(), timeout_sec)
        except asyncio.TimeoutError:
            proc.kill()
            out, err = await proc.communicate()
        return ExecResult(stdout=out.decode(), stderr=err.decode(), return_code=proc.returncode)

    async def upload_file(self, source_path, target_path):  # the box shares the host's filesystem
        shutil.copy(source_path, target_path)

    async def upload_dir(self, source_dir, target_dir):
        shutil.copytree(source_dir, target_dir, dirs_exist_ok=True)

    async def download_file(self, source_path, target_path):
        shutil.copy(source_path, target_path)

    async def download_dir(self, source_dir, target_dir):
        shutil.copytree(source_dir, target_dir, dirs_exist_ok=True)


class HFStandIn(NsBox):
    @staticmethod
    def type():
        return "hf-sandbox"


AGENT = """
import hashlib, subprocess, sys, time

def agent_think(sec):
    t = time.time()
    while time.time() - t < sec:
        hashlib.sha256(b"x" * 4096).digest()

def agent_loop():
    agent_think(2.5)
    subprocess.Popen(sys.executable + " " + sys.argv[1], shell=True).wait()
    agent_think(1.5)

agent_loop()
"""
TOOL = """
import hashlib, time

def tool_work(sec):
    t = time.time()
    while time.time() - t < sec:
        hashlib.sha256(b"y" * 4096).digest()

tool_work(3.0)
"""


def make(cls, tmp_path, name="sb"):
    from harbor.models.task.config import EnvironmentConfig as TaskEnv
    from harbor.models.trial.paths import TrialPaths

    paths = TrialPaths(trial_dir=tmp_path / name)
    paths.mkdir()
    return cls(environment_dir=tmp_path, environment_name=name, session_id=f"{name}__env", trial_paths=paths, task_env_config=TaskEnv())
