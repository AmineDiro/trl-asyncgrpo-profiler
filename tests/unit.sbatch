#!/bin/bash
# Unit tests: no GPU, no TRL, no server. Submit from the repository root, after `mkdir -p tests/logs`:
#   sbatch -p <cpu partition> tests/unit.sbatch
# or run the `uv run` line directly on any machine with uv. PYTHONS picks the interpreters (default: 3.10 and 3.12).
#SBATCH --job-name=agprof-unit
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:15:00
#SBATCH --output=tests/logs/%x-%j.out
cd "${SLURM_SUBMIT_DIR:-.}"
rc=0
for PY in ${PYTHONS:-3.10 3.12}; do
    uv run --no-project --python "$PY" --with pytest --with aiohttp --with numpy --with uvloop --with py-spy --with psutil env PYTHONPATH=src:tests python -m pytest -q -rA tests/test_auto.py tests/test_build.py tests/test_stalls.py tests/test_workers.py tests/test_sandbox_track.py tests/test_teams.py tests/test_build_reference.py || rc=1
done
exit $rc
