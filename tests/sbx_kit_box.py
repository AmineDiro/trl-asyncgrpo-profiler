"""
Harbor pieces for the in-box kit tests, on top of `sbx_box`: an installed agent that runs a scripted Python "agent"
inside the box through the environment's exec (as Harbor runs mini-swe-agent), and two boxes that go wrong: one
whose `/tmp` and `$HOME` are read-only, one that dies (every exec fails) once its agent says so.
"""

import json
import os
import sys
from pathlib import Path

from sbx_box import LocalBox

from harbor.agents.installed.mini_swe_agent import MiniSweAgent


AGENT = """
import os, subprocess, sys, time
print("IS_SANDBOX", os.environ.get("IS_SANDBOX"), flush=True)
calls = [("ls / >/dev/null", True, 0), ("cat /etc/hostname >/dev/null", True, 0), ("exit 3", True, 3),
         ([sys.executable, "-c", "import time\\nt=time.time()\\nwhile time.time()-t<2: pass"], False, 0),
         (["bash", "-c", "grep -c root /etc/passwd >/dev/null"], False, 0), (["bash", "-c", "false"], False, 1),
         (["bash", "-c", "sleep 0.3; exit 7"], False, 7), (["true"], False, 0)]
for i, (cmd, shell, rc) in enumerate(calls):
    got = subprocess.run(cmd, shell=shell).returncode
    print(f"call {i} rc {got}", flush=True)
    if i == DIE_AFTER:
        time.sleep(1.2)  # a pull or two before the box dies
        open("../dead", "w").close()
print("err line", file=sys.stderr)
open("answer.txt", "w").write("done\\n")
"""


def write_agent(path, die_after=-1):
    Path(path).write_text(AGENT.replace("DIE_AFTER", str(die_after)))


class ScriptedAgent(MiniSweAgent):
    """mini-swe-agent's Harbor adapter (an installed, Python agent), with the scripted agent as its command: nothing
    to install, no model. Writes what its exec returned to `agent-out.json` in its logs dir."""

    @classmethod
    def check_model_credentials(cls, connection, *, kwargs, env, explicit_env=None):
        return None

    async def install(self, environment):
        return None

    def get_version_command(self):
        return None

    def populate_context_post_run(self, context):
        return None

    async def run(self, instruction, environment, context):
        env = json.loads(os.environ.get("KIT_EXEC_ENV", "null"))  # the per-exec env, as mini-swe-agent passes one
        r = await environment.exec(command=f"set -o pipefail; {sys.executable} {os.environ['KIT_AGENT']} 2>&1 | cat", env=env)
        (Path(self.logs_dir) / "agent-out.json").write_text(json.dumps([r.stdout, r.stderr, r.return_code]))


class ReadOnlyTmpBox(LocalBox):
    """A box where neither `/tmp` nor `$HOME` can be written."""

    async def start(self, force_build):
        await super().start(force_build)
        self.ro = self.root / "ro"
        self.ro.mkdir()
        self.ro.chmod(0o555)

    async def stop(self, delete):
        self.ro.chmod(0o755)
        await super().stop(delete)

    async def exec(self, command, cwd=None, env=None, timeout_sec=None, user=None):
        command = command.replace("/tmp/.agprof", f"{self.ro}/.agprof")
        return await super().exec(command, cwd, {**(env or {}), "HOME": str(self.ro)}, timeout_sec, user)


class DyingBox(LocalBox):
    """A box that is gone (every exec fails) once `../dead` exists next to its working directory."""

    async def exec(self, command, cwd=None, env=None, timeout_sec=None, user=None):
        if (self.root / "dead").exists():
            raise RuntimeError("sandbox is gone")
        return await super().exec(command, cwd, env, timeout_sec, user)
