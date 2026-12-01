#!/bin/bash
# Regenerate figures/ from real bundles: sbatch tools/figures.sbatch [bundle ...]
#SBATCH --job-name=agprof-figures
#SBATCH --partition=hopper-cpu
#SBATCH --qos=low
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:20:00
#SBATCH --output=/fsx/amine_dirhoussi/trl-asyncgrpo-profile/tests/logs/%x-%j.out
set -uo pipefail
L=/fsx/amine_dirhoussi/trl-asyncgrpo-profile
export PYTHONPATH=$L/src
source <(/fsx/amine_dirhoussi/trackio-dashboard/tools/chromium-libs.sh $HOME/.cache/chromium-libs)
[ $# -gt 0 ] || set -- $L/runs/r1d-4gpu-lib2.agprof $L/runs/r1d-4gpu-lib.agprof
uv run --no-project --with playwright==1.55.0 python $L/tools/figures.py $L/figures "$@"; echo "figures rc=$?"
