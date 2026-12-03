#!/bin/bash
# Stacks inside sandboxes: the capture module on real namespaced boxes, the builder, and the overhead of sampling.
#   sbatch -p <cpu partition> -c 8 --mem=20G tests/stacks.sbatch
#   SBX_VENV: venv with harbor==0.25.0, pytest, numpy and py-spy (tests/sbx_venv.sbatch)
#SBATCH --job-name=agprof-sbx-stacks
#SBATCH --time=00:30:00
#SBATCH --output=tests/logs/%x-%j.out
cd "${SLURM_SUBMIT_DIR:-.}"
PY=${SBX_VENV:?set SBX_VENV to the venv tests/sbx_venv.sbatch builds}/bin/python
rc=0
PYTHONPATH=src:tests $PY -m pytest -q -rA -s tests/test_sandbox_stacks.py ${PYTEST_ARGS:-} || rc=1
if [ "${BENCH:-1}" = 1 ]; then PYTHONPATH=src:tests $PY tests/stacks_bench.py || rc=1; fi
exit $rc
