"""
The tools of ../tools_auto with `tool_span` added in three places, to attach detail the profiler cannot guess.

Automatic capture already records every call. These spans add what only the code knows: which resource a call
touched and a short description of it. The viewer uses `db` as the database column and third flame level, `fp` as the
call's shape, `q` as its full text and `rows` as the row count.

    VLLM_URL=http://localhost:8000 python train.py        (same environment variables as ../tools_auto/train.py)

The three forms: a decorator (`get_stock`), a context manager with a waiting phase (`check_warehouse`), and
`record_tool` for code that already has its own timestamps (`get_price`).
"""

import asyncio
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "tools_auto"))
import train as base  # the task, the reward and the trainer set-up are the same

from trl_asyncgrpo_profile import record_tool, tool_span, traced


def get_price(item: str) -> float:
    """
    Unit price of an item, in dollars.

    Args:
        item: Item name, for example "item-07".
    """
    t0 = time.time()
    price = base.ITEMS[item][0]
    # code that already measures itself hands its own times over: asked at, started at, finished at
    record_tool("get_price", t0, t0, time.time(), ok=True, db="price list", fp="price of <item>", q=f"price of {item}", rows=1)
    return price


@traced(db="inventory", fp="stock of <item>")
def get_stock(item: str) -> int:
    """
    Units of an item in stock. Slow: the inventory system takes a moment to answer.

    Args:
        item: Item name, for example "item-07".
    """
    time.sleep(0.3)
    return base.ITEMS[item][1]


async def check_warehouse(item: str) -> str:
    """
    Where an item is stored. The warehouse handles four scans at a time.

    Args:
        item: Item name, for example "item-07".
    """
    with tool_span("check_warehouse", db="warehouse", fp="scan <item>", q=f"scan {item}") as span:
        async with base.WAREHOUSE:          # until started(): waiting for one of the four scanners
            span.started()
            out = await asyncio.to_thread(base._scan, item)
        span.set(rows=1, outcome="ok")
        return out


if __name__ == "__main__":
    os.environ.setdefault("OUT", "profiles/tools-detail")
    os.environ.setdefault("RUN_NAME", "tools-detail")
    base.get_price, base.get_stock, base.check_warehouse = get_price, get_stock, check_warehouse
    base.main()
