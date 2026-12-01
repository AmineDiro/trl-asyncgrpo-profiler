#!/bin/bash
# Check bundles and open them in the real viewer: sbatch tests/view.sbatch <shots_name> <bundle_or_dir>...
#SBATCH --job-name=agprof-view
#SBATCH --partition=hopper-cpu
#SBATCH --qos=low
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:20:00
#SBATCH --output=/fsx/amine_dirhoussi/trl-asyncgrpo-profile/tests/logs/%x-%j.out
set -uo pipefail
L=/fsx/amine_dirhoussi/trl-asyncgrpo-profile
source /fsx/amine_dirhoussi/envs/t2sql-main-v034/bin/activate
export PYTHONPATH=$L/src
SHOTS=$1; shift
python -m trl_asyncgrpo_profile.cli check "$@" 2>/dev/null; echo "check rc=$?"
python -m trl_asyncgrpo_profile.cli ls "$@" 2>/dev/null
source <(/fsx/amine_dirhoussi/trackio-dashboard/tools/chromium-libs.sh $HOME/.cache/chromium-libs)
cd $L/tests
uv run --no-project --with playwright==1.55.0 --with numpy python view_check.py $L/tests/out/$SHOTS "$@" 2>&1 | grep -v "FutureWarning\|warnings.warn"; echo "viewer rc=${PIPESTATUS[0]}"
