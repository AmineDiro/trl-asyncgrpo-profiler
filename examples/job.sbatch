#!/bin/bash
# A profiled AsyncGRPO run on one 4-GPU node with trl-asyncgrpo-profile: vLLM (one engine per serving GPU) started through
# `agprof exec`, the stock trainer (2 ranks, FSDP2) inside `with profile(...)`. The capture goes to node-local scratch
# and is copied to runs/$NAME next to this repo, with the bundle runs/$NAME.agprof.
#   NAME=r1d-4gpu VLLM_V1_OUTPUT_PROC_CHUNK_SIZE=1 sbatch -p <gpu partition> examples/job.sbatch
# Submit from the repository root, after `mkdir -p examples/logs`. Site settings come from the environment:
#   AGPROF_VENV   the training environment (torch, vllm, accelerate, py-spy on its PATH, and TRL unless AGPROF_PKGS has it)
#   AGPROF_PKGS   optional: a directory to put first on PYTHONPATH (a TRL checkout, for example)
#   HF_HUB_CACHE  a hub cache that already holds deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B (vLLM is started offline)
#   REPORT_TO, TRACKIO_PROJECT, TRACKIO_SPACE   optional: where the trainer logs its metrics (default: nowhere)
#SBATCH -J agprof-r1d
#SBATCH --nodes=1
#SBATCH --gres=gpu:4
#SBATCH -t 02:00:00
#SBATCH -o examples/logs/%x-%j.out
set -uo pipefail
JOB_START=$(date +%s.%N)
LIB=$(cd "${SLURM_SUBMIT_DIR:-.}" && pwd)
NAME=${NAME:-r1d-4gpu}
DEST=$LIB/runs/$NAME
mkdir -p "$DEST"
export MAX_STEPS=${MAX_STEPS:-60} ACCUM=${ACCUM:-8} TOKEN_BUDGET=${TOKEN_BUDGET:-32768}
export PYSPY_FIRST=${PYSPY_FIRST:-26} PYSPY_LAST=${PYSPY_LAST:-32} KERNELS_FIRST=${KERNELS_FIRST:-45}
export RUN_NAME="$NAME-$SLURM_JOB_ID"
ATTN=${ATTN:-FLASHINFER}

source "${AGPROF_VENV:?set AGPROF_VENV, see the top of this file}/bin/activate"
export PYTHONPATH=${AGPROF_PKGS:+$AGPROF_PKGS:}$LIB/src
: "${HF_HUB_CACHE:?set HF_HUB_CACHE, see the top of this file}"
LOCAL=${AGPROF_LOCAL:-/tmp}   # node-local disk for the capture, the checkpoints and caches
S=$LOCAL/$USER/agprof-$SLURM_JOB_ID; mkdir -p -m 700 $S/code $S/out/$NAME $S/tmp $S/ckpt
cp $LIB/examples/train_r1d.py $S/code/
export AGPROF_OUT=$S/out/$NAME AGPROF_PYSPY=$(command -v py-spy) CKPT_DIR=$S/ckpt
export HF_DATASETS_CACHE=$S/datasets TMPDIR=$S/tmp
export PYTHONUNBUFFERED=1 TRL_EXPERIMENTAL_SILENCE=1
echo "$(date -u) staged in $(echo "$(date +%s.%N) - $JOB_START" | bc) s on $(hostname); CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES; ptrace_scope=$(cat /proc/sys/kernel/yama/ptrace_scope 2>/dev/null)"

G=(${CUDA_VISIBLE_DEVICES//,/ })
# 2 trainer ranks on the first two GPUs, one vLLM engine on each of the others
TRAIN_GPUS=${G[0]},${G[1]}; SERVE_GPUS=$(IFS=,; echo "${G[*]:2}"); NPROC=2; DP=$((${#G[@]} - 2)); API=${API:-$((4 * DP))}; GMU=0.85
PORT=$((8000 + (SLURM_JOB_ID % 90) * 10))
export VLLM_URL=http://localhost:$PORT

sync_out() { rsync -a "$S/out/" "$LIB/runs/" 2>/dev/null; }
( while true; do sleep 60; sync_out; done ) &
SYNC_PID=$!

VC=$LOCAL/$USER/vllm-node-cache/pm; mkdir -p $VC/fi-ws $VC/xdg $VC/triton $VC/vllm
start_vllm() {
    VLLM_ARGS="--port $PORT --dtype bfloat16 --max-model-len 9472 --gpu-memory-utilization $GMU --data-parallel-size $DP
        --api-server-count $API --logprobs-mode processed_logprobs --generation-config vllm --attention-backend $ATTN
        --weight-transfer-config {\"backend\":\"nccl\"}"
    # `agprof exec` is the only change to the usual `vllm serve` line: it lets py-spy attach to the server's processes
    CUDA_VISIBLE_DEVICES=$SERVE_GPUS HF_HUB_OFFLINE=1 VLLM_SERVER_DEV_MODE=1 VLLM_CACHE_ROOT=$VC/vllm \
        FLASHINFER_WORKSPACE_BASE=$VC/fi-ws XDG_CACHE_HOME=$VC/xdg TRITON_CACHE_DIR=$VC/triton \
        setsid python -m trl_asyncgrpo_profile.cli exec -- vllm serve deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B $VLLM_ARGS > $AGPROF_OUT/vllm.log 2>&1 &
    VLLM_PID=$!
}
wait_vllm() {
    until curl -sf "$VLLM_URL/health" > /dev/null; do
        if ! kill -0 $VLLM_PID 2>/dev/null || grep -q "Engine core initialization failed" $AGPROF_OUT/vllm.log; then
            return 1
        fi
        sleep 5
    done
}
stop_vllm() { [ -n "${VLLM_PID:-}" ] || return 0; kill -- -$VLLM_PID 2>/dev/null; sleep 10; kill -9 -- -$VLLM_PID 2>/dev/null; VLLM_PID=""; }
cleanup() {
    stop_vllm; sleep 1; kill $SYNC_PID 2>/dev/null
    sync_out; [ -d "$S" ] && find "$S" -mindepth 1 -delete; rmdir "$S" 2>/dev/null
}
trap cleanup EXIT

start_vllm
# FlashInfer downloads its kernels at startup and the second worker gives up after 30 s on the download lock; the files
# stay in the node cache, so a retry usually passes
for try in 1 2; do
    wait_vllm && break
    echo "vLLM with $ATTN died during startup (try $try), retrying"; cp $AGPROF_OUT/vllm.log $AGPROF_OUT/vllm_$ATTN.try$try.log
    stop_vllm; start_vllm
done
if ! wait_vllm; then
    echo "vLLM with $ATTN died during startup:"; tail -n 30 $AGPROF_OUT/vllm.log
    stop_vllm; ATTN=TRITON_ATTN; start_vllm
    wait_vllm || { echo "vLLM with TRITON_ATTN died too"; tail -n 40 $AGPROF_OUT/vllm.log; exit 1; }
fi
echo "vllm_ready_s=$(echo "$(date +%s.%N) - $JOB_START" | bc) attention=$ATTN"
echo "$ATTN" > $AGPROF_OUT/vllm_attention

cd $S/code
CUDA_VISIBLE_DEVICES=$TRAIN_GPUS accelerate launch --config_file ${ACCELERATE_CONFIG:?an accelerate FSDP2 config, for example trl/accelerate_configs/fsdp2.yaml of a TRL checkout} \
    --num_processes $NPROC --main_process_port $((PORT + 7)) $S/code/train_r1d.py > $AGPROF_OUT/train.log 2>&1
rc=$?
echo "trainer exit code $rc"; tail -n 15 $AGPROF_OUT/train.log | cut -c1-300
echo "--- build.log"; tail -n 20 $AGPROF_OUT/build.log 2>/dev/null | cut -c1-300
ls -la $S/out/
exit $rc
