#!/bin/bash
# An env server's capture (two Harbor trials in a local box, model calls through a proxy) under `agprof exec --out`,
# built ext/-only, printed with `agprof sandbox`, and opened in the viewer.   sbatch -p <cpu partition> tests/sbx_view.sbatch
#   AGPROF_CHROMIUM_ENV: script printing the LD_LIBRARY_PATH lines headless Chromium needs on this node
#SBATCH --job-name=agprof-sbx-view
#SBATCH --time=00:20:00
#SBATCH --output=tests/logs/%x-%j.out
set -uo pipefail
cd "${SLURM_SUBMIT_DIR:-.}"
L=$(pwd)
export PYTHONPATH=$L/src
PY=${SBX_VENV:-/fsx/amine_dirhoussi/envs/agprof-sbx}/bin/python
W=$L/tests/out/sbx; rm -rf $W; mkdir -p $W
(cd tests && $PY -m trl_asyncgrpo_profile.cli exec --out $W/server -- $PY sbx_driver.py $W 2)
$PY -m trl_asyncgrpo_profile.cli build $W/server | head -3
$PY -m trl_asyncgrpo_profile.cli check $W/server.agprof
$PY -m trl_asyncgrpo_profile.cli sandbox $W/server 1
[ -z "${AGPROF_CHROMIUM_ENV:-}" ] || source <("$AGPROF_CHROMIUM_ENV")
cd tests && uv run --no-project --with playwright==1.55.0 --with numpy python sbx_view_check.py $W/shots $W/server.agprof; echo "viewer rc=$?"
