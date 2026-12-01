#!/bin/bash
# Build a bundle from a capture dir of the prototype, compare its numbers with the prototype's, open it in the viewer.
#SBATCH --job-name=agprof-legacy
#SBATCH --partition=hopper-cpu
#SBATCH --qos=low
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=00:40:00
#SBATCH --output=/fsx/amine_dirhoussi/trl-asyncgrpo-profile/tests/logs/%x-%j.out
set -uo pipefail
L=/fsx/amine_dirhoussi/trl-asyncgrpo-profile
RUN=${1:-/fsx/amine_dirhoussi/asyncgrpo-profile-map/runs/r1d-1.5b-b300-4gpu-chunk1-pr8677}
O=$L/tests/out; mkdir -p $O
source /fsx/amine_dirhoussi/envs/t2sql-main-v034/bin/activate
export PYTHONPATH=$L/src
N=$(basename $RUN)
python -m trl_asyncgrpo_profile.cli build $RUN/raw -o $O/$N.agprof --name $N --json --summary $O/$N.summary.json > $O/build.log 2>&1; echo "build rc=$?"; tail -n 3 $O/build.log | cut -c1-300
ls -la $O/$N.agprof $RUN/run.json
python -m trl_asyncgrpo_profile.cli check $O/$N.agprof; echo "check rc=$?"
python -m trl_asyncgrpo_profile.cli ls $O
python - "$O/$N.summary.json" "$RUN/summary.json" "$O/$N.run.json" "$RUN/run.json" <<'PY'
import json, sys
a, b = json.load(open(sys.argv[1])), json.load(open(sys.argv[2]))
diff = {k: (a.get(k), b.get(k)) for k in sorted(set(a) | set(b)) if a.get(k) != b.get(k)}
print("summary keys:", len(b), "| differing:", {k: v for k, v in diff.items() if k not in ("flames",)} or "none")
x, y = json.load(open(sys.argv[3])), json.load(open(sys.argv[4]))
for k in ("spans", "requests", "steps"):
    print(k, len(x[k]), len(y[k]), "equal" if x[k] == y[k] else "DIFFERENT")
print("series equal:", x["series"] == y["series"], "| kernels equal:", x["kernels"] == y["kernels"], "| flames equal:", x["flames"] == y["flames"])
PY
source <(/fsx/amine_dirhoussi/trackio-dashboard/tools/chromium-libs.sh $HOME/.cache/chromium-libs)
cd $L/tests
uv run --no-project --with playwright==1.55.0 --with numpy python view_check.py $O/shots-legacy $O/$N.agprof ${EXTRA:-}; echo "viewer rc=$?"
