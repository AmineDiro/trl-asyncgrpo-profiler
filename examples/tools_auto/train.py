"""
Stock `AsyncGRPOTrainer` with three plain Python tools, profiled with no profiler call in the tool code.

The only profiler line is `with profile(trainer, out): trainer.train()`. The tool calls, the wait on the semaphore and
the thread-pool call inside `check_warehouse` are captured automatically in the rollout worker.

    VLLM_URL=http://localhost:8000 python train.py            # one GPU for the trainer, vLLM already serving MODEL

Environment: MODEL (Qwen/Qwen3.5-9B), MAX_STEPS (12), OUT (profiles/tools-auto), REPORT_TO (none).
"""

import asyncio
import os
import random
import re
import time

from datasets import Dataset
from peft import LoraConfig
from transformers import AutoTokenizer

from trl import AsyncGRPOConfig, AsyncGRPOTrainer

from trl_asyncgrpo_profile import profile


MODEL = os.environ.get("MODEL", "Qwen/Qwen3.5-9B")
ITEMS = {f"item-{i:02d}": (round(3 + 1.7 * i, 2), 5 + (7 * i) % 40) for i in range(40)}  # name -> (price, stock)
WAREHOUSE = asyncio.Semaphore(4)  # the warehouse answers four scans at a time
# (created at import, before the profiler patches asyncio: its waits are recorded, its size is not, see docs/HOOKS.md)


def get_price(item: str) -> float:
    """
    Unit price of an item, in dollars.

    Args:
        item: Item name, for example "item-07".
    """
    return ITEMS[item][0]


def get_stock(item: str) -> int:
    """
    Units of an item in stock. Slow: the inventory system takes a moment to answer.

    Args:
        item: Item name, for example "item-07".
    """
    time.sleep(0.3)
    return ITEMS[item][1]


def _scan(item: str) -> str:
    time.sleep(0.2)
    return f"{item}: shelf {sum(map(ord, item)) % 90}, last counted today"


async def check_warehouse(item: str) -> str:
    """
    Where an item is stored. The warehouse handles four scans at a time.

    Args:
        item: Item name, for example "item-07".
    """
    async with WAREHOUSE:
        return await asyncio.to_thread(_scan, item)


def value_reward(completions, answer, **kwargs):
    """1.0 when the last number in the reply is the stock value (price x units), else 0.0."""
    rewards = []
    for completion, gold in zip(completions, answer, strict=True):
        numbers = re.findall(r"-?\d+(?:\.\d+)?", completion[-1]["content"].replace(",", ""))
        rewards.append(float(bool(numbers) and abs(float(numbers[-1]) - gold) < 0.01))
    return rewards


def main():
    random.seed(0)
    rows = []
    for item in random.choices(sorted(ITEMS), k=400):
        price, stock = ITEMS[item]
        question = f"What is the total value of the {item} we have in stock, and where is it stored? Use the tools, then give the value in dollars as the last number of your answer."
        rows.append({"prompt": [{"role": "user", "content": question}], "answer": round(price * stock, 2)})
    config = AsyncGRPOConfig(
        output_dir=os.environ.get("CKPT_DIR", "ckpt"),
        save_strategy="no",
        max_steps=int(os.environ.get("MAX_STEPS", "12")),
        learning_rate=1e-5,
        model_init_kwargs={"dtype": "bfloat16"},
        bf16=True,
        gradient_checkpointing=True,
        num_generations=8,
        max_completion_length=768,
        max_tool_calling_iterations=4,
        chat_template_kwargs={"enable_thinking": False},
        per_device_train_batch_size=1,
        gradient_accumulation_steps=4,
        token_budget=16384,
        max_concurrent_rollouts=64,
        vllm_server_base_url=os.environ["VLLM_URL"],
        logging_steps=1,
        report_to=os.environ.get("REPORT_TO", "none"),
        run_name=os.environ.get("RUN_NAME", "tools-auto"),
        seed=42,
        **({"project": os.environ["TRACKIO_PROJECT"], "trackio_space_id": os.environ["TRACKIO_SPACE"]} if os.environ.get("TRACKIO_SPACE") else {}),
    )
    trainer = AsyncGRPOTrainer(
        model=MODEL,
        args=config,
        train_dataset=Dataset.from_list(rows),
        processing_class=AutoTokenizer.from_pretrained(MODEL),
        reward_funcs=value_reward,
        tools=[get_price, get_stock, check_warehouse],
        peft_config=LoraConfig(r=16, lora_alpha=32, target_modules=["q_proj", "k_proj", "v_proj", "o_proj"]),
    )
    with profile(trainer, os.environ.get("OUT", "profiles/tools-auto"), meta={"dataset": "40 made-up inventory items"}):
        trainer.train()


if __name__ == "__main__":
    main()
