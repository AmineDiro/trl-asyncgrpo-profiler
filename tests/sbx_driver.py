"""An OpenEnv server's work in one process: a capture proxy and one Harbor trial (oracle agent, local box).

    agprof exec --out OUT -- python tests/sbx_driver.py WORKDIR [TRIALS]
"""
import asyncio
import os
import socket
import sys
from pathlib import Path

from sbx_box import make_task, proxy_app, run_trial, serve, start_engine


async def main(work, n):
    engine = start_engine()
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    os.environ["PROXY_URL"] = f"http://127.0.0.1:{port}"
    server, task = await serve(proxy_app(engine), port)
    t = make_task(work)
    for i in range(n):
        res = await run_trial(t, work / "trials", f"oe-count-files-{i:08x}", f"sess-{i:04d}")
        rewards = res.verifier_result.rewards if res.verifier_result else None
        print("trial", i, "rewards", rewards, "exception", res.exception_info and res.exception_info.exception_type, flush=True)
    server.should_exit = True
    await task


if __name__ == "__main__":
    asyncio.run(main(Path(sys.argv[1]), int(sys.argv[2]) if len(sys.argv) > 2 else 1))
