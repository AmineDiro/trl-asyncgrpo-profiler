"""One-off: turn the prototype's build_run_json.py script into build/legacy.py's build_run() function."""
import sys

src = open(sys.argv[1]).read().split("\n")
i0 = next(i for i, l in enumerate(src) if l.startswith("RUN_DIR = sys.argv[1]"))
i1 = next(i for i, l in enumerate(src) if l.startswith("# Scrub and size")) - 1
head = [l for l in src[:i0] if not l.startswith('"""') ]
# drop the old module docstring
d0 = next(i for i, l in enumerate(src) if l.startswith('"""'))
d1 = next(i for i, l in enumerate(src) if i > d0 and l.strip().endswith('"""'))
imports = "\n".join(src[d1 + 1:i0]).strip()
body = "\n".join(src[i0:i1])


def sub(s, a, b, n=1):
    assert s.count(a) == n, (s.count(a), a[:80])
    return s.replace(a, b)


body = sub(body, '''RUN_DIR = sys.argv[1]
RAW = os.path.join(RUN_DIR, "raw")
NAME = os.path.basename(os.path.normpath(RUN_DIR))
WARMUP_STEPS = int(os.environ.get("PM_WARMUP_STEPS", "5"))
MAX_BYTES = 15 * 1024 * 1024
''', '''WARMUP_STEPS = warmup_steps
''')
body = sub(body, '''job = jload("job.json", {})
train_meta = jload("train_meta.json", {})''', '''cap = jload("capture.json", {})
job = cap.get("job") or jload("job.json", {})
train_meta = cap or jload("train_meta.json", {})''')
body = sub(body, '''for line in open(os.path.join(RAW, "vllm.log"), errors="replace"):''',
           '''for line in (open(os.path.join(RAW, "vllm.log"), errors="replace") if os.path.exists(os.path.join(RAW, "vllm.log")) else []):''')
body = sub(body, '''        prof_steps = {r["step"], r["step"] + 1}''',
           '''        prof_steps = set(range(r["step"], (r.get("attrs") or {}).get("last", r["step"] + 2)))''')
body = sub(body, '''vllm_args = open(os.path.join(RAW, "vllm_args.txt"))''', '''trl_sha = (train_meta.get("versions") or {}).get("trl") or trl_sha
vllm_args = open(os.path.join(RAW, "vllm_args.txt"))''')
body = sub(body, '''    "model": "deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B",
    "dataset": "sail/Sanity-Test-R1D-1.5B",''', '''    "model": cap.get("model") if cap else "deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B",
    "dataset": cap.get("dataset") if cap else "sail/Sanity-Test-R1D-1.5B",''')
body = sub(body, '''"notes": jload("../notes.json", []),''', '''"notes": list(cap.get("notes") or jload("../notes.json", [])),''')
body = sub(body, '''if job.get("cpus"):''', '''if job.get("cpus") and job.get("ngpu"):''')
body += '''
if cap:
    meta["capture"] = {"hooks": cap.get("hooks"), "collectors": cap.get("collectors"), "complete": os.path.exists(os.path.join(RAW, "end.json")),
                       "loop_hooks": next((r["status"] for r in rollout if r["k"] == "hooks"), None),
                       "hook_errors": sum(r.get("hook_errors") or 0 for recs in [*trainer.values(), rollout] for r in recs if r["k"] == "overhead")}
return run, summ
'''
out = f'''"""
Capture directory -> the run dict the viewer draws (spans, requests, steps, series, flames, kernels, meta) and a summary.

Ported from the prototype's `build_run_json.py` by `tools/port_builder.py`; the body is that script inside a function.
Nothing is synthesized: every number is read from the capture files, or computed from them (sums, counter deltas,
interval unions). Times are seconds relative to `meta.t0_unix`.
"""

{imports}


def build_run(RAW, NAME, warmup_steps=5):
''' + "\n".join(("    " + l) if l.strip() else "" for l in body.split("\n")) + "\n"
open(sys.argv[2], "w").write(out)
