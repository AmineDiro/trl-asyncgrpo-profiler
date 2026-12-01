#!/bin/bash
# Unit tests of the capture code: no GPU, no TRL, no server. Submit from the repository root, after `mkdir -p tests/logs`:
#   sbatch -p <cpu partition> tests/unit.sbatch
# or run the last line directly on any machine with uv.
#SBATCH --job-name=agprof-unit
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:15:00
#SBATCH --output=tests/logs/%x-%j.out
cd "${SLURM_SUBMIT_DIR:-.}"
uv run --no-project --with pytest --with aiohttp --with numpy env PYTHONPATH=src python -m pytest -q -rA tests/test_auto.py
