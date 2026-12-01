#!/bin/bash
# Two GPUs: vLLM on the first, the trainer on the second. Run from this directory:
#   ./run.sh                      (MODEL, PORT, MAX_STEPS, OUT, TRAIN=train.py can be set in the environment)
# `agprof exec` in front of `vllm serve` is what lets py-spy attach to the server; everything else is a normal launch.
set -uo pipefail
MODEL=${MODEL:-Qwen/Qwen3.5-9B}; PORT=${PORT:-8000}; AGPROF=${AGPROF:-agprof}
IFS=, read -r -a G <<< "${CUDA_VISIBLE_DEVICES:-0,1}"
export VLLM_URL=http://localhost:$PORT
CUDA_VISIBLE_DEVICES=${G[0]} VLLM_SERVER_DEV_MODE=1 HF_HUB_OFFLINE=${VLLM_OFFLINE:-0} setsid $AGPROF exec -- vllm serve "$MODEL" --port $PORT --dtype bfloat16 \
    --max-model-len 16384 --max-num-seqs 256 --gpu-memory-utilization 0.9 --api-server-count 2 --seed 42 \
    --logprobs-mode processed_logprobs --generation-config vllm --return-tokens-as-token-ids --enable-prefix-caching \
    --limit-mm-per-prompt '{"image":0,"video":0}' --weight-transfer-config '{"backend":"nccl"}' ${VLLM_EXTRA:-} > "${VLLM_LOG:-vllm.log}" 2>&1 &
VLLM_PID=$!
trap 'kill -- -$VLLM_PID 2>/dev/null' EXIT
until curl -sf "$VLLM_URL/health" > /dev/null; do
    kill -0 $VLLM_PID 2>/dev/null || { echo "vLLM died during startup"; tail -n 40 "${VLLM_LOG:-vllm.log}"; exit 1; }
    sleep 5
done
CUDA_VISIBLE_DEVICES=${G[1]} python "${TRAIN:-train.py}"
