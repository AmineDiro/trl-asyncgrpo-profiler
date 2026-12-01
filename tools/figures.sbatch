#!/bin/bash
# Regenerate figures/ from real bundles: sbatch tools/figures.sbatch [bundle ...]
# Site settings come from the environment, nothing here is tied to one cluster. Submit from the repository root, after
# `mkdir -p tests/logs`, with your partition on the command line: sbatch -p <cpu partition> tools/figures.sbatch ...
#   AGPROF_VENV         a Python environment with numpy (and the training stack, where the script says so)
#   AGPROF_CHROMIUM_ENV optional: a script printing the `export LD_LIBRARY_PATH=...` lines headless Chromium needs on
#                       nodes without its system libraries
#SBATCH --job-name=agprof-figures
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:20:00
#SBATCH --output=tests/logs/%x-%j.out
set -uo pipefail
L=$(cd "${SLURM_SUBMIT_DIR:-.}" && pwd)
export PYTHONPATH=$L/src
[ -z "${AGPROF_CHROMIUM_ENV:-}" ] || source <("$AGPROF_CHROMIUM_ENV")
[ $# -gt 0 ] || set -- $L/runs/r1d-4gpu-lib2.agprof $L/runs/r1d-4gpu-lib.agprof
uv run --no-project --with playwright==1.55.0 python $L/tools/figures.py $L/figures "$@"; echo "figures rc=$?"
