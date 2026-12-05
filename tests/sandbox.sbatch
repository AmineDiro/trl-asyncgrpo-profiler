#!/bin/bash
# Tests of the sandbox layer on Harbor 0.25.0 / OpenEnv 0.15.0 (Python 3.12), then the whole unit suite on 3.10 and 3.12.
#   sbatch -p <cpu partition> tests/sandbox.sbatch
#   SBX_VENV: venv with harbor==0.25.0 openenv==0.15.0 huggingface_hub pytest numpy aiohttp (tests/sbx_venv.sbatch)
#   HARBOR_ENV_SRC: OpenEnv's envs/harbor_env at the v0.15.0 tag (optional: the tests that need it skip without it)
#SBATCH --job-name=agprof-sbx-test
#SBATCH --time=00:30:00
#SBATCH --output=tests/logs/%x-%j.out
cd "${SLURM_SUBMIT_DIR:-.}"
export HARBOR_ENV_SRC=${HARBOR_ENV_SRC:-}
rc=0
PYTHONPATH=src:tests ${SBX_VENV:?set SBX_VENV to the venv tests/sbx_venv.sbatch builds}/bin/python -m pytest -q -rA -s tests/test_sandbox.py tests/test_sandbox_kit_trial.py tests/test_sandbox_inside.py tests/test_sandbox_hf_direct.py tests/test_auto.py tests/test_build.py || rc=1
for PY in ${PYTHONS:-3.10 3.12}; do
    uv run --no-project --python "$PY" --with pytest --with aiohttp --with numpy --with uvloop --with py-spy env PYTHONPATH=src python -m pytest -q tests/test_auto.py tests/test_build.py tests/test_sandbox.py tests/test_sandbox_inside.py tests/test_stalls.py || rc=1
done
# the direct HF Sandbox path on the older client stack (huggingface_hub 1.31 and openai 2.x send with httpx, not httpx2)
uv run --no-project --python 3.12 --with pytest --with numpy --with aiohttp --with "huggingface_hub==1.31.0" --with "openai==2.54.*" --with uvloop env PYTHONPATH=src:tests python -m pytest -q tests/test_sandbox_hf_direct.py || rc=1
exit $rc
