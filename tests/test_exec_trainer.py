"""
`agprof exec --out DIR -- python train.py` profiles a transformers Trainer with no change to the script. Each test
runs a tiny model for a few steps on CPU as a subprocess under `agprof exec`, then builds the bundle. Needs torch,
transformers, trl, datasets, numpy and psutil (see tests/exec_trainer.sbatch).
"""

import json
import os
import subprocess
import sys
from collections import Counter

from trl_asyncgrpo_profile.bundlefile import read_manifest


SRC = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src")
MODEL = "trl-internal-testing/tiny-Qwen2ForCausalLM-2.5"

PLAIN = f"""
import sys
from datasets import Dataset
from transformers import AutoModelForCausalLM, AutoTokenizer, DataCollatorForLanguageModeling, Trainer, TrainingArguments

tok = AutoTokenizer.from_pretrained("{MODEL}")
ds = Dataset.from_dict({{"text": ["hello world, this is a test"] * 16}}).map(lambda r: tok(r["text"]), remove_columns=["text"])
args = TrainingArguments(output_dir=sys.argv[1], max_steps=4, per_device_train_batch_size=2, logging_steps=1,
                         save_strategy="no", report_to="none", use_cpu=True)
trainer = Trainer(model=AutoModelForCausalLM.from_pretrained("{MODEL}"), args=args, train_dataset=ds,
                  data_collator=DataCollatorForLanguageModeling(tok, mlm=False))
"""

SFT = f"""
import sys
from datasets import Dataset
from trl import SFTConfig, SFTTrainer

ds = Dataset.from_dict({{"messages": [[{{"role": "user", "content": "Hi there"}}, {{"role": "assistant", "content": "Hello!"}}]] * 16}})
args = SFTConfig(output_dir=sys.argv[1], max_steps=4, per_device_train_batch_size=2, logging_steps=1, save_strategy="no",
                 report_to="none", use_cpu=True)
trainer = SFTTrainer(model="{MODEL}", args=args, train_dataset=ds)
trainer.train()
"""


def agprof(*args, timeout=900):
    env = {**os.environ, "PYTHONPATH": SRC + (os.pathsep + os.environ["PYTHONPATH"] if os.environ.get("PYTHONPATH") else "")}
    r = subprocess.run([sys.executable, "-m", "trl_asyncgrpo_profile.cli", *args], capture_output=True, text=True,
                       env=env, timeout=timeout)  # fmt: skip
    print(r.stdout[-3000:], r.stderr[-6000:], sep="\n")
    return r


def run_script(tmp_path, code, *flags):
    script = tmp_path / "train.py"
    script.write_text(code)
    out = tmp_path / "prof"
    return out, agprof("exec", "--out", str(out), *flags, "--", sys.executable, str(script), str(tmp_path / "ckpt"))


def span_names(capture_dir):
    with open(os.path.join(capture_dir, "trainer_r0.jsonl")) as f:
        recs = [json.loads(line) for line in f]
    return Counter(r["name"] for r in recs if r["k"] == "span")


def check_capture(capture_dir, steps):
    names = span_names(capture_dir)
    assert names["step"] >= steps - 1  # the last step's span is written at the end of training
    assert names["forward"] >= steps and names["backward"] >= steps and names["optimizer"] >= steps
    r = agprof("build", str(capture_dir))
    assert r.returncode == 0
    summary = read_manifest(f"{capture_dir}.agprof")["summary"]
    assert summary["steps"] >= steps - 1


def test_plain_trainer_each_train_call_is_profiled(tmp_path):
    out, r = run_script(tmp_path, PLAIN + "trainer.train()\ntrainer.train()\n", "--pyspy-steps", "1:3", "--meta", "who=test")
    assert r.returncode == 0
    assert r.stderr.count("agprof: profiling Trainer.train() into") == 2
    check_capture(out, 4)
    check_capture(f"{out}.1", 4)  # the second train() call: a run of its own, next to the first
    with open(out / "capture.json") as f:
        cap = json.load(f)
    assert cap["who"] == "test"
    assert cap["collectors"]["pyspy"] == {"first": 1, "last": 3}


def test_trl_subclass_is_profiled(tmp_path):
    out, r = run_script(tmp_path, SFT)
    assert r.returncode == 0
    assert "agprof: profiling SFTTrainer.train() into" in r.stderr
    assert "is off" not in r.stderr and "rollout loop" not in r.stderr  # the AsyncGRPO-only hooks are off quietly
    check_capture(out, 4)


def test_a_script_that_calls_profile_itself_is_not_captured_twice(tmp_path):
    own = tmp_path / "own"
    code = PLAIN + f"from trl_asyncgrpo_profile import profile\nwith profile(trainer, {str(own)!r}):\n    trainer.train()\n"
    out, r = run_script(tmp_path, code)
    assert r.returncode == 0
    assert "Trainer.train() already runs inside profile(): `agprof exec --out` leaves it alone" in r.stderr
    check_capture(own, 4)
    assert sorted(os.listdir(out)) == ["ext"]  # made by `agprof exec`, nothing captured into it


def test_a_bad_option_does_not_stop_training(tmp_path):
    script = tmp_path / "train.py"
    script.write_text(PLAIN + "trainer.train()\nprint('TRAINED')\n")
    env = {**os.environ, "PYTHONPATH": SRC, "AGPROF_META": "not json"}
    r = subprocess.run([sys.executable, "-m", "trl_asyncgrpo_profile.cli", "exec", "--out", str(tmp_path / "prof"), "--",
                        sys.executable, str(script), str(tmp_path / "ckpt")], capture_output=True, text=True, env=env, timeout=900)  # fmt: skip
    assert r.returncode == 0 and "TRAINED" in r.stdout
    assert "agprof: Trainer.train() is not profiled (JSONDecodeError" in r.stderr


def test_bad_exec_flags_are_one_line_errors(tmp_path):
    r = agprof("exec", "--pyspy-steps", "1:3", "--", "true")
    assert r.returncode == 2 and "need --out DIR" in r.stderr
    r = agprof("exec", "--out", str(tmp_path / "p"), "--kernel-steps", "5:2", "--", "true")
    assert r.returncode == 2 and "--kernel-steps 5:2: give optimizer steps as FIRST:LAST" in r.stderr
    r = agprof("exec", "--out", str(tmp_path / "p"), "--meta", "novalue", "--", "true")
    assert r.returncode == 2 and "--meta novalue: give KEY=VALUE" in r.stderr
