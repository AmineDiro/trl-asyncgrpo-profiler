"""
A profiled AsyncGRPO run with the stock trainer: DeepSeek-R1-Distill-Qwen-1.5B on `sail/Sanity-Test-R1D-1.5B`, the same
recipe as the prototype's profiled runs. The only profiling code is the `with profile(...)` block at the bottom.
Launched by `job.sbatch` with `accelerate launch` (FSDP2, 2 ranks).
"""

import dataclasses
import json
import os
import re
import threading
import logging

from datasets import load_dataset
from math_verify import parse, verify
from transformers import AutoTokenizer

from trl import AsyncGRPOConfig, AsyncGRPOTrainer

from trl_asyncgrpo_profile import Steps, profile


OUT = os.environ["AGPROF_OUT"]


MODEL_ID = "deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B"
MAX_COMPLETION_LENGTH = 8192

R1_DISTILL_RESPONSE_TEMPLATE = {
    "defaults": {"role": "assistant"},
    "start_anchor": "<｜Assistant｜><think>\n",
    "fields": {"content": {"close_pattern": r"<｜end▁of▁sentence｜>\s*", "content": "text"}},
}
R1_DISTILL_RESPONSE_SCHEMA = {
    "x-regex": r"^(?P<content>[\s\S]*?)\s*(?:<｜end▁of▁sentence｜>|$)",
    "type": "object",
    "properties": {"role": {"const": "assistant"}, "content": {"type": "string"}},
}

_SUBS = [
    (r"\left", ""), (r"\right", ""), (r"\!", ""), (r"\,", ""), (r"\;", ""), (r"\ ", ""), (r"\$", ""), ("$", ""),
    (r"\%", ""), ("%", ""), (r"\dfrac", r"\frac"), (r"\tfrac", r"\frac"), (r"^\circ", ""), (r"\circ", ""),
    (r"\text{", "{"), (r"\mbox{", "{"),
]  # fmt: skip


def _normalize(s: str) -> str:
    s = str(s).strip()
    for old, new in _SUBS:
        s = s.replace(old, new)
    s = re.sub(r"\\frac\s+", r"\\frac", s)
    s = re.sub(r"\\frac\{([^{}]+)\}\s*(\d)", r"\\frac{\1}{\2}", s)
    s = re.sub(r"\\sqrt\s+", r"\\sqrt", s)
    s = re.sub(r"(?<=\d),(?=\d{3}\b)", "", s)
    s = re.sub(r"\s+", "", s)
    return s.rstrip(".").removesuffix(".0")


def _last_boxed(text: str) -> str | None:
    start = text.rfind(r"\boxed")
    open_brace = text.find("{", start) if start != -1 else -1
    if open_brace == -1:
        return None
    depth = 0
    for i in range(open_brace, len(text)):
        depth += {"{": 1, "}": -1}.get(text[i], 0)
        if depth == 0:
            return text[open_brace + 1 : i]
    return None


def r1_distill_math_reward(completions, solution, completion_ids, **kwargs):
    """1.0 if the completion terminates, closes its `</think>` and boxes the right answer, else 0.0."""
    on_main_thread = threading.current_thread() is threading.main_thread()
    timeout = 5 if on_main_thread else None
    if not on_main_thread:
        logging.getLogger("math_verify").setLevel(logging.ERROR)
    rewards = []
    for completion, gold, ids in zip(completions, solution, completion_ids, strict=True):
        parts = completion[0]["content"].split("</think>")
        answer = _last_boxed(parts[1]) if len(parts) == 2 and len(ids) < MAX_COMPLETION_LENGTH else None
        if answer is None:
            rewards.append(0.0)
        elif _normalize(answer) == _normalize(gold):
            rewards.append(1.0)
        else:
            parsed_gold, parsed_answer = parse(gold, parsing_timeout=timeout), parse(answer, parsing_timeout=timeout)
            rewards.append(
                float(bool(parsed_gold and parsed_answer and verify(parsed_gold, parsed_answer, timeout_seconds=timeout)))
            )
    return rewards


def main() -> None:
    dataset = load_dataset("sail/Sanity-Test-R1D-1.5B", split="train")
    dataset = dataset.map(
        lambda x: {"prompt": x["prompt"], "solution": x["reward_model"]["ground_truth"]},
        remove_columns=dataset.column_names,
    )
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    tokenizer.response_template = R1_DISTILL_RESPONSE_TEMPLATE
    tokenizer.response_schema = R1_DISTILL_RESPONSE_SCHEMA

    overrides = dict(
        output_dir=os.environ["CKPT_DIR"],
        save_strategy="no",
        max_steps=int(os.environ["MAX_STEPS"]),
        learning_rate=1e-6,
        dtype="float32",
        bf16=True,
        num_generations=8,
        temperature=1.0,
        top_p=1.0,
        max_completion_length=MAX_COMPLETION_LENGTH,
        adam_beta2=0.95,
        per_device_train_batch_size=1,
        gradient_accumulation_steps=int(os.environ["ACCUM"]),
        token_budget=int(os.environ["TOKEN_BUDGET"]),
        max_staleness=4,
        vllm_server_base_url=os.environ["VLLM_URL"],
        logging_steps=1,
        report_to=os.environ.get("REPORT_TO", "none"),
        run_name=os.environ["RUN_NAME"],
        **({"project": os.environ.get("TRACKIO_PROJECT", "agprof"), "trackio_space_id": os.environ["TRACKIO_SPACE"]} if os.environ.get("TRACKIO_SPACE") else {}),
        seed=42,
    )
    config = AsyncGRPOConfig(**overrides)
    trainer = AsyncGRPOTrainer(
        model=MODEL_ID,
        args=config,
        train_dataset=dataset,
        processing_class=tokenizer,
        reward_funcs=r1_distill_math_reward,
    )
    pyspy = Steps(int(os.environ["PYSPY_FIRST"]), int(os.environ["PYSPY_LAST"]))
    kernels = Steps(int(os.environ["KERNELS_FIRST"]), int(os.environ["KERNELS_FIRST"]) + 2)
    with profile(trainer, OUT, pyspy=pyspy, kernels=kernels, meta={"dataset": "sail/Sanity-Test-R1D-1.5B", "model": MODEL_ID}):
        trainer.train()


if __name__ == "__main__":
    main()
