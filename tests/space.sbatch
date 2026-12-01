#!/bin/bash
# Publish the two real bundles to a private Space with `agprof push --space`, then check the live Space in Chromium.
#   sbatch tests/space.sbatch [space]
#SBATCH --job-name=agprof-space
#SBATCH --partition=hopper-cpu
#SBATCH --qos=low
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:30:00
#SBATCH --output=/fsx/amine_dirhoussi/trl-asyncgrpo-profile/tests/logs/%x-%j.out
set -uo pipefail
L=/fsx/amine_dirhoussi/trl-asyncgrpo-profile
SPACE=${1:-aminediroHF/agprof-runs-test}
export PYTHONPATH=$L/src
source <(/fsx/amine_dirhoussi/trackio-dashboard/tools/chromium-libs.sh $HOME/.cache/chromium-libs)
run() { uv run -q --no-project --with playwright==1.55.0 --with "huggingface_hub>=0.30" "$@"; }
agprof() { run python -m trl_asyncgrpo_profile.cli "$@"; }
export HF_TOKEN=$(run python -c "from huggingface_hub import get_token; print(get_token() or '')")
say() { echo; echo "=== $*"; }
say "first push: one run"; agprof push $L/runs/r1d-4gpu-lib.agprof --space $SPACE --title "AsyncGRPO profiles (test)"; echo "rc=$?"
say "second push adds a run"; agprof push $L/runs/r1d-4gpu-lib2.agprof --space $SPACE; echo "rc=$?"
run python -c "
import sys
from huggingface_hub import HfApi
i = HfApi().space_info(sys.argv[1]); print('private:', i.private, '| sdk:', i.sdk, '| files:', sorted(s.rfilename for s in i.siblings))" $SPACE
say "live Space, 2 runs"; run python $L/tests/space_check.py $SPACE 2 $L/tests/out/shots-space $L/runs/r1d-4gpu-lib.agprof; echo "space check rc=$?"
say "remove a run"; agprof push --space $SPACE --remove r1d-4gpu-lib; echo "rc=$?"
agprof push --space $SPACE --remove no-such-run; echo "rc=$?"
agprof push $L/runs/r1d-4gpu-lib.agprof; echo "rc=$?"
say "live Space, 1 run"; run python $L/tests/space_check.py $SPACE 1 $L/tests/out/shots-space-1; echo "space check rc=$?"
say "push both again (replace + add): final state 2 runs"; agprof push $L/runs/r1d-4gpu-lib.agprof $L/runs/r1d-4gpu-lib2.agprof --space $SPACE; echo "rc=$?"
run python $L/tests/space_check.py $SPACE 2 $L/tests/out/shots-space-2; echo "space check rc=$?"
