"""OpenEnv sessions as TRL's harness runs them, for tests/test_sandbox_hf_direct.py: a session factory whose sessions
drive an HF Sandbox themselves (the agent makes one model call and asks for one tool exec, then `verify` runs the
verifier's exec), and `serve`, a session worker process as TRL's `session_processes` starts one: it takes
`(task_id, url)` off a queue, runs each session on a thread of its pool, and puts back `(task_id, rollout_id)`."""

import os
import queue
import uuid
from concurrent.futures import ThreadPoolExecutor

import openai
from huggingface_hub import Sandbox
from openenv.core.harness import ResourceSession, ResourceSessionFactory, VerifyResult


class Session(ResourceSession):
    def __init__(self, url):
        self.url = url
        self.sbx = Sandbox.create(image="python:3.12")

    def initial_messages(self):
        return []

    def list_tools(self):
        return []

    def call_tool(self, name, arguments):
        raise NotImplementedError

    def wait_for_completion(self, timeout_s=None):
        client = openai.OpenAI(base_url=f"{self.url}/v1", api_key="trl")
        client.chat.completions.create(model="m", messages=[{"role": "user", "content": "hi"}])
        self.sbx.run(["bash", "-c", "sleep 0.5"], check=False)  # the tool call the model asked for
        return 0

    def verify(self, transcript, final_state=None):
        self.sbx.run(["bash", "-c", "pytest -q"], check=False)
        return VerifyResult(env_reward=1.0)

    def close(self):
        self.sbx.kill()


class Factory(ResourceSessionFactory):
    def create(self, task, seed=None, episode_id=None):
        return Session(task)


def run_session(url):
    """TRL's `_run_session`: the rollout id is made here and is the session's episode id. Returns it and this pid."""
    rollout_id = uuid.uuid4().hex
    session = Factory().create(url, seed=0, episode_id=rollout_id)
    session.wait_for_completion()
    session.verify([])
    session.close()
    return rollout_id, os.getpid()


def serve(tasks, results):
    pool = ThreadPoolExecutor(max_workers=2, thread_name_prefix="harness-session")
    while True:
        try:
            task = tasks.get(timeout=1.0)
        except queue.Empty:
            continue
        if task is None:
            break
        task_id, url = task
        pool.submit(lambda t=task_id, u=url: results.put((t, *run_session(u))))
    pool.shutdown(wait=True)
