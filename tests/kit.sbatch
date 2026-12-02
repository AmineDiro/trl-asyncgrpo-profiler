#!/bin/bash
# In-box kit tests: real bash, dash, busybox sh, mini-swe-agent's LocalEnvironment. Submit from the repository root,
# after `mkdir -p tests/logs`:   sbatch -p <cpu partition> tests/kit.sbatch
# PYTHONS picks the interpreters (the agent's interpreter is whatever the image brings); KIT_VENV, when set, also runs
# the suite in that venv.
#SBATCH --job-name=agprof-kit
#SBATCH --cpus-per-task=8
#SBATCH --mem=20G
#SBATCH --time=00:30:00
#SBATCH --output=tests/logs/%x-%j.out
cd "${SLURM_SUBMIT_DIR:-.}"
echo "bash $BASH_VERSION; /bin/sh -> $(readlink -f /bin/sh); $(busybox 2>/dev/null | head -1)"
rc=0
if [ -n "${KIT_VENV:-}" ]; then
    echo "== $KIT_VENV"
    PYTHONPATH=src "$KIT_VENV/bin/python" -m pytest -q -rA tests/test_sandbox_kit.py || rc=1
fi
for PY in ${PYTHONS:-3.10 3.11 3.12 3.13}; do
    echo "== python $PY"
    uv run --no-project --python "$PY" --with pytest --with mini-swe-agent==2.4.6 env PYTHONPATH=src python -m pytest -q -rA tests/test_sandbox_kit.py || rc=1
done
exit $rc
