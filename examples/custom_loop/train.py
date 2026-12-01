"""
A custom rollout loop with no profiler call in it: `generate_one` is overridden and talks to an environment-style
object between generation turns. The profile still shows where each rollout's time goes.

What is captured automatically here: the rollout's phases (generation requests and the gaps around them), the
requests the loop sends by itself, the thread-pool calls (`Shop.lookup`, `Shop.grade`), and the waits on the shop's
semaphore, which becomes a pool of 3 slots in the viewer.

    VLLM_URL=http://localhost:8000 python train.py        (MODEL, MAX_STEPS, OUT as in ../tools_auto/train.py)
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
from trl.trainer.async_grpo_trainer import AsyncRolloutLoop, Rollout

from trl_asyncgrpo_profile import profile


MODEL = os.environ.get("MODEL", "Qwen/Qwen3.5-9B")
PRICES = {f"item-{i:02d}": round(3 + 1.7 * i, 2) for i in range(40)}


class Shop:
    """An environment-style object: three clerks, each lookup takes a while, grading takes a little."""

    def __init__(self):
        self.clerks = asyncio.Semaphore(3)

    def lookup(self, item):
        time.sleep(0.25)
        return PRICES.get(item)

    def grade(self, text, item):
        time.sleep(0.02)
        numbers = re.findall(r"\d+(?:\.\d+)?", text)
        return float(bool(numbers) and abs(float(numbers[-1]) - 2 * PRICES[item]) < 0.01)

    async def ask(self, item):
        async with self.clerks:
            return await asyncio.to_thread(self.lookup, item)


class ShopLoop(AsyncRolloutLoop):
    """Two turns per rollout: the model names the item it needs, the shop answers, the model gives the total."""

    async def setup(self):
        await super().setup()
        self.shop = Shop()

    async def generate_one(self, prompt, tools, group_id=0):
        item = re.search(r"item-\d\d", prompt[-1]["content"]).group(0)
        tok = self.tokenizer
        tokens = tok.apply_chat_template(prompt, add_generation_prompt=True, enable_thinking=False)
        turns, text = [], ""
        for step in range(2):
            turn = await self.generate_one_turn(tokens)
            turns.append(turn)
            tokens = tokens + turn.output_ids
            text = tok.decode(turn.output_ids, skip_special_tokens=True)
            if step == 0:
                price = await self.shop.ask(item)
                reply = [{"role": "user", "content": f"The shop says one {item} costs {price} dollars. What do two cost? End with the number."}]
                # append the next user turn to the sampled ids as the chat template frames it (nothing is re-rendered)
                framing = tok.apply_chat_template(reply, tokenize=False, add_generation_prompt=True, enable_thinking=False)
                stop = "" if tokens[-1] == tok.eos_token_id else tok.eos_token
                tokens = tokens + tok.encode(stop + "\n" + framing, add_special_tokens=False)
        reward = await asyncio.to_thread(self.shop.grade, text, item)
        ids = [i for t in turns for i in t.output_ids]
        return Rollout([{"role": "assistant", "content": text}], ids, turns, reward=reward)


class ShopTrainer(AsyncGRPOTrainer):
    loop_cls = ShopLoop


def main():
    random.seed(0)
    rows = [{"prompt": [{"role": "user", "content": f"I want to buy two of {item}. First tell me which item you need the price of."}]}
            for item in random.choices(sorted(PRICES), k=400)]
    config = AsyncGRPOConfig(
        output_dir=os.environ.get("CKPT_DIR", "ckpt"),
        save_strategy="no",
        max_steps=int(os.environ.get("MAX_STEPS", "12")),
        learning_rate=1e-5,
        model_init_kwargs={"dtype": "bfloat16"},
        bf16=True,
        gradient_checkpointing=True,
        num_generations=8,
        max_completion_length=256,
        per_device_train_batch_size=1,
        gradient_accumulation_steps=4,
        token_budget=16384,
        max_concurrent_rollouts=64,
        vllm_server_base_url=os.environ["VLLM_URL"],
        logging_steps=1,
        report_to=os.environ.get("REPORT_TO", "none"),
        run_name=os.environ.get("RUN_NAME", "custom-loop"),
        seed=42,
        **({"project": os.environ["TRACKIO_PROJECT"], "trackio_space_id": os.environ["TRACKIO_SPACE"]} if os.environ.get("TRACKIO_SPACE") else {}),
    )
    trainer = ShopTrainer(
        model=MODEL,
        args=config,
        train_dataset=Dataset.from_list(rows),
        processing_class=AutoTokenizer.from_pretrained(MODEL),
        peft_config=LoraConfig(r=16, lora_alpha=32, target_modules=["q_proj", "k_proj", "v_proj", "o_proj"]),
    )
    with profile(trainer, os.environ.get("OUT", "profiles/custom-loop"), meta={"dataset": "40 made-up shop items"}):
        trainer.train()


if __name__ == "__main__":
    main()
