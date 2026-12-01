#!/bin/bash
# Viewer check for a bundle with tool calls: sbatch tools_check.sbatch <bundle> <shots_dir>
#SBATCH --job-name=agprof-tools-view
#SBATCH --partition=hopper-cpu
#SBATCH --qos=low
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:20:00
#SBATCH --output=/fsx/amine_dirhoussi/agprof-t2sql/logs/%x-%j.out
set -uo pipefail
L=/fsx/amine_dirhoussi/trl-asyncgrpo-profile-tools
source /fsx/amine_dirhoussi/envs/t2sql-main-v034/bin/activate
export PYTHONPATH=$L/src
python -m trl_asyncgrpo_profile.cli check "$1" | tail -n 25; echo "check rc=$?"
python - "$1" <<'PY'
import json, sys, zipfile
m = json.loads(zipfile.ZipFile(sys.argv[1]).read("manifest.json"))
s = m["meta"].get("summary", {})
print("index:", json.dumps(m["summary"]))
print("hooks not ok:", json.dumps(m["capture"]["hooks"]), "| ok:", m["capture"]["hooks_ok"], "| hook errors:", m["capture"]["hook_errors"])
print("tools:", json.dumps(s.get("tools"), indent=1)[:6000])
print("flames:", {k: (v.get("samples") if isinstance(v, dict) else v) for k, v in (m["capture"]["collectors"].get("flames") or {}).items()})
PY
source <(/fsx/amine_dirhoussi/trackio-dashboard/tools/chromium-libs.sh $HOME/.cache/chromium-libs)
cd $L/tests
uv run --no-project --with playwright==1.55.0 --with numpy python tools_check.py "$2" "$1"; echo "viewer rc=$?"
