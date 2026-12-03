#!/bin/bash
# `agprof exec --out DIR -- python train.py` on real trainers: a plain transformers Trainer and TRL's SFTTrainer, a
# tiny model for a few steps on CPU. Builds a CPU-only venv with uv. Submit from the repository root, after
# `mkdir -p tests/logs`:   sbatch -p <cpu partition> tests/exec_trainer.sbatch
#SBATCH --job-name=agprof-exec-trainer
#SBATCH --cpus-per-task=8
#SBATCH --mem=24G
#SBATCH --time=00:40:00
#SBATCH --output=tests/logs/%x-%j.out
set -uo pipefail
cd "${SLURM_SUBMIT_DIR:-.}"
V=$(mktemp -d /tmp/agprof-exec-trainer.XXXXXX)
trap 'rm -rf "$V"' EXIT
uv venv -q "$V/venv" --python 3.12 && source "$V/venv/bin/activate"
uv pip install -q --torch-backend cpu torch transformers trl datasets accelerate numpy psutil pytest
uv pip list 2>/dev/null | grep -E "^(torch|transformers|trl|datasets|accelerate) "
PYTHONPATH=src python -m pytest -q -rA -s tests/test_exec_trainer.py
