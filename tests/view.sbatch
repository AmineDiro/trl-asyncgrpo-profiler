#!/bin/bash
# Check bundles and open them in the real viewer: sbatch tests/view.sbatch <shots_name> <bundle_or_dir>...
# Site settings come from the environment, nothing here is tied to one cluster. Submit from the repository root, after
# `mkdir -p tests/logs`, with your partition on the command line: sbatch -p <cpu partition> tests/view.sbatch ...
#   AGPROF_VENV         a Python environment with numpy (and the training stack, where the script says so)
#   AGPROF_CHROMIUM_ENV optional: a script printing the `export LD_LIBRARY_PATH=...` lines headless Chromium needs on
#                       nodes without its system libraries
#SBATCH --job-name=agprof-view
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:20:00
#SBATCH --output=tests/logs/%x-%j.out
set -uo pipefail
L=$(cd "${SLURM_SUBMIT_DIR:-.}" && pwd)
source "${AGPROF_VENV:?set AGPROF_VENV, see the top of this file}/bin/activate"
export PYTHONPATH=$L/src
SHOTS=$1; shift
python -m trl_asyncgrpo_profile.cli check "$@" 2>/dev/null; echo "check rc=$?"
python -m trl_asyncgrpo_profile.cli ls "$@" 2>/dev/null
[ -z "${AGPROF_CHROMIUM_ENV:-}" ] || source <("$AGPROF_CHROMIUM_ENV")
cd $L/tests
uv run --no-project --with playwright==1.55.0 --with numpy python view_check.py $L/tests/out/$SHOTS "$@" 2>&1 | grep -v "FutureWarning\|warnings.warn"; echo "viewer rc=${PIPESTATUS[0]}"
