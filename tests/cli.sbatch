#!/bin/bash
# The CLI on a machine without the ML stack: a fresh venv with only the base install runs ls, check, view, annotate;
# with the [hub] extra, push / pull / view --repo against a real private dataset repo. Also times `agprof --help`
# before and after the lazy imports.   sbatch tests/cli.sbatch [hub_repo]
# Site settings come from the environment, nothing here is tied to one cluster. Submit from the repository root, after
# `mkdir -p tests/logs`, with your partition on the command line: sbatch -p <cpu partition> tests/cli.sbatch ...
#   AGPROF_VENV         a Python environment with numpy (and the training stack, where the script says so)
#   AGPROF_CHROMIUM_ENV optional: a script printing the `export LD_LIBRARY_PATH=...` lines headless Chromium needs on
#                       nodes without its system libraries
#SBATCH --job-name=agprof-cli
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:30:00
#SBATCH --output=tests/logs/%x-%j.out
set -uo pipefail
L=$(cd "${SLURM_SUBMIT_DIR:-.}" && pwd)
REPO=${1:?a private dataset repo to push the test bundles to, for example <user>/agprof-test-bundles}
BEFORE=${BEFORE:-76cdbc5}
T=$(mktemp -d /tmp/agprof-cli.XXXXXX); mkdir -p $T/before $T/pkg $T/b $T/empty
say() { echo; echo "=== $*"; }
quiet() { grep -v "FutureWarning\|warnings.warn"; }

say "start time of 'agprof --help', training venv, before ($BEFORE) and after the lazy imports"
git -C $L archive $BEFORE src | tar -x -C $T/before
cp -r $L/src $L/pyproject.toml $L/README.md $T/pkg/
cat > $T/time.py <<'PY'
import os, statistics, subprocess, sys, time
label, cmd = sys.argv[1], sys.argv[2:]
ts = []
for _ in range(6):
    t = time.perf_counter(); r = subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL); ts.append(time.perf_counter() - t)
print(f"{label}: first {ts[0]:.2f} s, then median {statistics.median(ts[1:]):.2f} s, min {min(ts[1:]):.2f} s (rc {r.returncode})")
PY
TV=${AGPROF_VENV:?set AGPROF_VENV to the training environment, see the top of this file}/bin/python
PYTHONPATH=$T/before/src python3 $T/time.py "before, training venv" $TV -m trl_asyncgrpo_profile.cli --help
PYTHONPATH=$T/pkg/src python3 $T/time.py "after,  training venv" $TV -m trl_asyncgrpo_profile.cli --help
PYTHONPATH=$T/pkg/src $TV -c "import sys, trl_asyncgrpo_profile, trl_asyncgrpo_profile.cli; print('after: modules loaded by the CLI import:', sorted(m for m in ('torch','numpy','trl','transformers','psutil') if m in sys.modules) or 'none of torch/numpy/trl/transformers/psutil')"
PYTHONPATH=$T/pkg/src $TV -c "from trl_asyncgrpo_profile import profile, Steps; print('lazy attribute still gives', profile.__name__, Steps(1, 2))" 2>&1 | quiet

say "fresh venv, base install only"
uv venv -q $T/venv --python 3.12 && source $T/venv/bin/activate
uv pip install -q $T/pkg && uv pip list 2>/dev/null | tr '\n' ' '; echo
python -c "import importlib.util as u; print({m: bool(u.find_spec(m)) for m in ['torch','numpy','trl','psutil','huggingface_hub']})"
python3 $T/time.py "after,  fresh venv   " $T/venv/bin/agprof --help
say "agprof (no arguments)"; agprof
say "agprof view --help"; agprof view --help
say "agprof ls"; agprof ls $L/runs
say "agprof check"; agprof check $L/runs/r1d-4gpu-lib2.agprof; echo "rc=$?"
say "expected errors are one line"
agprof ls $T/empty; echo "rc=$?"
agprof ls $T/nope; echo "rc=$?"
agprof check $L/README.md; echo "rc=$?"
head -c 2000 $L/runs/r1d-4gpu-lib2.agprof > $T/empty/cut.agprof; agprof check $T/empty/cut.agprof; echo "rc=$?"; rm $T/empty/cut.agprof
agprof push $L/runs/r1d-4gpu-lib2.agprof --repo $REPO; echo "rc=$?"
agprof build $L/runs/r1d-4gpu-lib2; echo "rc=$?"
agprof annotate $L/runs/r1d-4gpu-lib2.agprof; echo "rc=$?"
python -m http.server 8123 --bind 127.0.0.1 >/dev/null 2>&1 & HS=$!; sleep 1
SSH_CONNECTION="1.2.3.4 1 5.6.7.8 22" timeout 3 agprof view $L/runs | sed "s/$USER/USER/; s/@.*/@HOST/"; kill $HS

say "annotate"
cp $L/runs/r1d-4gpu-lib2.agprof $T/b/r1d-4gpu-lib2.agprof; cp $L/runs/r1d-4gpu-lib.agprof $T/b/r1d-4gpu-lib.agprof
cat > $T/findings.json <<'JSON'
{"label": "4 GPUs, library capture", "tag": "fix", "intro": "Test annotation: the stock trainer inside profile(), chunk size 1 and PR 8677.",
 "items": [{"h": "Annotated finding: the trainer waits for rollouts", "p": "Hand-written text attached with agprof annotate.", "go": {"layer": "blocking", "node": "rollout"}, "btn": "Show the rollout worker"}]}
JSON
agprof annotate $T/b/r1d-4gpu-lib2.agprof --show
agprof annotate $T/b/r1d-4gpu-lib2.agprof $T/findings.json; echo "rc=$?"
agprof annotate $T/b/r1d-4gpu-lib2.agprof --show | head -n 6
agprof annotate $T/b/r1d-4gpu-lib.agprof --label "4 GPUs, first library run" --tag baseline; echo "rc=$?"
agprof annotate $T/b/r1d-4gpu-lib.agprof --tag "first run"; agprof annotate $T/b/r1d-4gpu-lib.agprof --show | tr -d '\n'; echo
echo '{"items": [{"p": "no heading"}]}' > $T/bad.json; agprof annotate $T/b/r1d-4gpu-lib.agprof $T/bad.json; echo "rc=$?"
agprof check $T/b | grep -v "section\|flames\|kernels"; agprof ls $T/b
ls $T/b

say "viewer on the annotated bundles (base install + playwright, no numpy)"
uv pip install -q playwright==1.55.0
[ -z "${AGPROF_CHROMIUM_ENV:-}" ] || source <("$AGPROF_CHROMIUM_ENV")
EXPECT='{"label": "4 GPUs, library capture", "tag": "fix", "finding": "Annotated finding: the trainer waits for rollouts", "intro": "Test annotation: the stock trainer"}' \
  python $L/tests/view_check.py $L/tests/out/shots-cli $T/b; echo "viewer rc=$?"

say "nothing from this machine in what gets pushed"
python - $T/b/*.agprof <<'PY'
import os, sys, zipfile
words = [os.environ.get("USER", "?").encode(), b"ip-10-", b"/fsx", b"/scratch", b"/admin", b"/home/", os.uname().nodename.encode()]
for p in sys.argv[1:]:
    z = zipfile.ZipFile(p); hits = {}
    for n in z.namelist():
        data = z.read(n)
        for w in words:
            if w and w in data: hits.setdefault(n, []).append(w.decode())
    print(os.path.basename(p), "leaks:", {k: sorted(set(v)) for k, v in hits.items()} or "none")
PY

say "push / pull / view --repo against $REPO"
uv pip install -q "$T/pkg[hub]"
agprof push $T/b/r1d-4gpu-lib.agprof --repo $REPO; echo "rc=$?"
agprof push $T/b/r1d-4gpu-lib2.agprof --repo $REPO; echo "rc=$?"
agprof pull --repo $REPO $T/pulled; echo "rc=$?"
( cd $T/b && sha256sum *.agprof ) > $T/a.sha; ( cd $T/pulled/runs && sha256sum *.agprof ) > $T/b.sha; cmp $T/a.sha $T/b.sha && echo "pulled bundles are byte-identical to the pushed ones"
python - $T/pulled/index.json $REPO <<'PY'
import json, sys
rows = json.load(open(sys.argv[1])); print("index.json rows:", [(r["file"], r["label"], r["tag"], r["step_mean"]) for r in rows])
from huggingface_hub import HfApi
i = HfApi().dataset_info(sys.argv[2]); print("repo private:", i.private, "| files:", sorted(s.rfilename for s in i.siblings))
PY
agprof pull --repo ${REPO}-does-not-exist $T/x; echo "rc=$?"
AGPROF_CACHE=$T/cache EXPECT='{"label": "4 GPUs, library capture", "tag": "fix"}' ADD_FILE=$T/b/r1d-4gpu-lib.agprof \
  python $L/tests/view_check.py $L/tests/out/shots-repo --repo $REPO; echo "viewer --repo rc=$?"

say "the tool installs and runs from a path with uv (what uvx --from git+... does)"
deactivate
uv tool run -q --from $T/pkg agprof ls $T/b; echo "rc=$?"
if [ "$(curl -s -o /dev/null -w "%{http_code}" https://github.com/AmineDiro/trl-asyncgrpo-profiler)" = 200 ]; then
  GIT_TERMINAL_PROMPT=0 uvx -q --from git+https://github.com/AmineDiro/trl-asyncgrpo-profiler agprof --help | head -n 3; echo "uvx from GitHub rc=${PIPESTATUS[0]}"
else echo "GitHub repo is not readable without credentials (private): uvx --from git+https not tested"; fi
find $T -mindepth 1 -delete 2>/dev/null; rmdir $T 2>/dev/null
