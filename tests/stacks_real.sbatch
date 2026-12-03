#!/bin/bash
# Host py-spy through capture/sandbox_stacks.py on real boxes: a rootless Podman container (default runtime, crun) and
# an Apptainer box (--fakeroot --containall --pid, as Harbor starts them), each starting an agent-like Python process 8 s
# in, after the agent window opened (stacks sample only processes an agent-phase exec started).
#   sbatch -p <cpu partition> -c 8 --mem=20G tests/stacks_real.sbatch
#   RUNTIMES: which of `podman apptainer` to run (default both)
#   SIF: an image with python3 (default: the termgrade base image); APPTAINER_ENV: script that puts apptainer on PATH
#SBATCH --job-name=agprof-sbx-stacks-real
#SBATCH --time=00:30:00
#SBATCH --output=tests/logs/%x-%j.out
set -uo pipefail
cd "${SLURM_SUBMIT_DIR:-.}"
L=$(pwd)
PY=${SBX_VENV:-/fsx/amine_dirhoussi/envs/agprof-sbx}/bin/python
export PYTHONPATH=$L/src:$L/tests
SCR=${SCRATCH_DIR:-/scratch}/agprof-stk-$SLURM_JOB_ID
mkdir -p $SCR/{storage,run,tmp,xdg,vol}
export TMPDIR=$SCR/tmp XDG_RUNTIME_DIR=$SCR/xdg; chmod 700 $XDG_RUNTIME_DIR
export CONTAINERS_REGISTRIES_CONF=${CONTAINERS_REGISTRIES_CONF:-/fsx/amine_dirhoussi/stable-bench-src/container-tools/registries.conf}
POD="podman --root=$SCR/storage --runroot=$SCR/run --storage-driver=vfs --cgroup-manager=cgroupfs"
cleanup() { $POD rm -fa >/dev/null 2>&1; podman unshare rm -rf $SCR 2>/dev/null; rm -rf $SCR 2>/dev/null; }
trap cleanup EXIT
cat > $SCR/vol/agent.py <<'PY'
import hashlib, subprocess, sys, time
def agent_think(sec):
    t = time.time()
    while time.time() - t < sec:
        hashlib.sha256(b"x" * 4096).digest()
def agent_loop():
    agent_think(6)
    subprocess.Popen(sys.executable + " /agprof/tool.py", shell=True).wait()
    agent_think(3)
agent_loop()
PY
cat > $SCR/vol/tool.py <<'PY'
import hashlib, time
def tool_work(sec):
    t = time.time()
    while time.time() - t < sec:
        hashlib.sha256(b"y" * 4096).digest()
tool_work(4)
PY
OUT=$L/tests/out/stacks-real; rm -rf $OUT; mkdir -p $OUT
rc=0
RUNTIMES=${RUNTIMES:-podman apptainer}
if [[ " $RUNTIMES " == *" podman "* ]]; then
echo "=== podman $(podman --version) $(date -u +%T)"
$POD pull -q docker.io/library/python:3.12-slim >/dev/null 2>&1 || echo "pull failed"
$PY tests/stacks_real.py $OUT/podman --name podman \
    --run "$POD run --rm --name agp -v $SCR/vol:/agprof docker.io/library/python:3.12-slim sh -c 'sleep 8; python3 /agprof/agent.py'" \
    --ns "$POD exec agp readlink /proc/self/ns/pid" || rc=1
fi
if [[ " $RUNTIMES " == *" apptainer "* ]]; then
echo "=== apptainer $(date -u +%T)"
source ${APPTAINER_ENV:-/fsx/amine_dirhoussi/stable-bench-src/container-tools/apptainer-env.sh} > $SCR/ap-env.log 2>&1; tail -1 $SCR/ap-env.log
export LD_LIBRARY_PATH=${AP_LIBS:-} APPTAINER_CACHEDIR=$SCR/apcache APPTAINER_TMPDIR=$SCR/tmp
SIF=${SIF:-/fsx/amine_dirhoussi/stable-bench-src/container-tools/images/termgrade-base.sif}
cp $SIF $SCR/img.sif
apptainer --version
$PY tests/stacks_real.py $OUT/apptainer --name apptainer \
    --run "apptainer exec --writable-tmpfs --fakeroot --containall --pid --no-mount home,tmp -B $SCR/vol:/agprof $SCR/img.sif sh -c 'sleep 8; python3 /agprof/agent.py'" \
    --ns "p=\$(pgrep -n -x -f 'sleep 8') && nsenter -U -m -p --preserve-credentials -t \$p readlink /proc/self/ns/pid" || rc=1
fi
echo "real rc=$rc"
exit $rc
