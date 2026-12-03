#!/bin/bash
# The test environment of the sandbox layer: Python 3.12, Harbor 0.25.0, OpenEnv 0.15.0 (no extras), huggingface_hub.
#   sbatch -p <cpu partition> tests/sbx_venv.sbatch VENV_DIR
#SBATCH --job-name=agprof-sbx-venv
#SBATCH --cpus-per-task=8
#SBATCH --mem=20G
#SBATCH --time=00:40:00
#SBATCH --output=tests/logs/%x-%j.out
set -euo pipefail
V=${1:?usage: sbatch tests/sbx_venv.sbatch VENV_DIR}
uv venv --python 3.12 "$V"
VIRTUAL_ENV=$V uv pip install "harbor==0.25.0" "openenv==0.15.0" huggingface_hub pytest numpy aiohttp
"$V/bin/python" - <<'PY'
import importlib.metadata as m
for d in ("harbor", "openenv", "huggingface_hub", "pytest", "numpy"):
    print(d, m.version(d))
import harbor.trial.trial, harbor.environments.factory, harbor.environments.base
import openenv.core.harness.capture.sessions, openenv.core.harness.capture.upstream
print("imports ok")
PY
