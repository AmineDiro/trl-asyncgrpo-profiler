#!/bin/bash
# A profiled AsyncGRPO + OpenEnv + Harbor run on one GPU: vLLM, the OpenEnv server (`openenv harbor serve`, the process
# that runs the Harbor sandboxes and the capture proxy) with its local sandboxes, and TRL's
# examples/async_grpo_harbor trainer, then the bundle. Run from this directory:
#   TRL_SRC=/path/to/trl TASK_IMAGE=/path/to/image.sif ./run.sh
# The `agprof exec` prefixes are the only differences from an unprofiled launch.
#
# Settings (environment, with their defaults):
#   TRL_SRC          required: a TRL checkout with examples/async_grpo_harbor
#   TASK_IMAGE       required: the sandbox image the tasks run in, written into a copy of dataset/ (a .sif path, or an
#                    image name Harbor converts or pulls); it needs bash, and the agent install needs curl
#   DATASET          a Harbor task directory to use instead of dataset/ (TASK_IMAGE is then not used)
#   SANDBOX          singularity       Harbor's environment: singularity (Apptainer) or docker
#   MODEL            Qwen/Qwen3-1.7B   served with LoRA; smaller models make too many malformed tool calls
#   MAX_STEPS=3 CONCURRENCY=4 NUM_GENERATIONS=4 STEP_LIMIT=8 LORA_R=8 MAX_STALENESS=4
#   VLLM_MEM=0.35    vLLM's share of the GPU, the trainer gets the rest
#   MAX_MODEL_LEN=12288  also the trainer's token budget: a step waits for a row of that many unique tokens
#   OUT              profiles/harbor-run   the capture directory; the bundle is $OUT.agprof
#   PYSPY_STEPS      unset             `a:b`: CPU stacks over optimizer steps a to b - 1
#   AGPROF_SANDBOX_STACKS  unset       1: CPU stacks of the agent in every sandbox (see docs/SANDBOX.md)
#   VLLM_PORT=8000 SERVER_PORT=8200 CAPTURE_PORT=8300
#   AGPROF           agprof            the CLI, e.g. "python -m trl_asyncgrpo_profile.cli"
#
# On Slurm, the same script runs as a one-GPU job; directives to start from:
#   #SBATCH --gres=gpu:1
#   #SBATCH --cpus-per-task=16
#   #SBATCH --time=01:00:00
set -uo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
: "${TRL_SRC:?set TRL_SRC to a TRL checkout, see the top of this file}"
MODEL=${MODEL:-Qwen/Qwen3-1.7B} SANDBOX=${SANDBOX:-singularity}
MAX_STEPS=${MAX_STEPS:-3} CONCURRENCY=${CONCURRENCY:-4} NUM_GENERATIONS=${NUM_GENERATIONS:-4} STEP_LIMIT=${STEP_LIMIT:-8}
LORA_R=${LORA_R:-8} MAX_STALENESS=${MAX_STALENESS:-4} VLLM_MEM=${VLLM_MEM:-0.35} MAX_MODEL_LEN=${MAX_MODEL_LEN:-12288}
VLLM_PORT=${VLLM_PORT:-8000} SERVER_PORT=${SERVER_PORT:-8200} CAPTURE_PORT=${CAPTURE_PORT:-8300}
AGPROF=${AGPROF:-agprof}
OUT=$(realpath -m "${OUT:-profiles/harbor-run}")
# The trainer would capture a second run into $OUT.1 while the OpenEnv server kept writing into $OUT: one run, one directory
[ -e "$OUT" ] && { echo "$OUT already exists: pick another OUT"; exit 1; }
LOGS=$OUT-logs   # vllm.log, harbor.log, train.log, Harbor's trial files
mkdir -p "$LOGS/trials" "$LOGS/tmp"
export PYTHONUNBUFFERED=1 TRL_EXPERIMENTAL_SILENCE=1
VLLM=http://127.0.0.1:$VLLM_PORT SERVER=http://127.0.0.1:$SERVER_PORT

# The tasks, pointed at your image
if [ -z "${DATASET:-}" ]; then
    : "${TASK_IMAGE:?set TASK_IMAGE (or DATASET), see the top of this file}"
    DATASET=$LOGS/dataset
    rm -rf "$DATASET"; cp -r "$HERE/dataset" "$DATASET"
    sed -i "s|^docker_image = .*|docker_image = \"$TASK_IMAGE\"|" "$DATASET"/tasks/*/task.toml
fi

wait_up() {  # URL PID LOG
    until curl -sf "$1/health" > /dev/null; do
        kill -0 "$2" 2>/dev/null || { echo "$3 died during startup:"; tail -n 30 "$3"; exit 1; }
        sleep 2
    done
}

# 1. vLLM. `agprof exec --` only lets py-spy attach to it (for its CPU stacks); drop it if you don't want those.
VLLM_SERVER_DEV_MODE=1 VLLM_ALLOW_RUNTIME_LORA_UPDATING=1 setsid $AGPROF exec -- vllm serve "$MODEL" \
    --host 127.0.0.1 --port $VLLM_PORT --gpu-memory-utilization $VLLM_MEM --max-model-len $MAX_MODEL_LEN \
    --enable-auto-tool-choice --tool-call-parser hermes --reasoning-parser qwen3 \
    --default-chat-template-kwargs '{"enable_thinking": false}' \
    --logprobs-mode processed_logprobs --return-tokens-as-token-ids \
    --enable-lora --max-lora-rank $LORA_R --max-loras $((MAX_STALENESS + 2)) > "$LOGS/vllm.log" 2>&1 &
VLLM_PID=$!
trap 'kill -INT ${SERVER_PID:-} 2>/dev/null; kill -- -$VLLM_PID 2>/dev/null' EXIT
wait_up $VLLM $VLLM_PID "$LOGS/vllm.log"
echo "vLLM ready on $VLLM"

# 2. The OpenEnv server, after vLLM (it probes the engine at start). `agprof exec --out $OUT --` records its sandboxes,
#    trials, model calls and event loop into the trainer's capture directory. One slot more than the trainer's
#    concurrency, for the client's metadata session.
TMPDIR=$LOGS/tmp OPENENV_HARBOR_TRIALS_DIR=$LOGS/trials MAX_CONCURRENT_ENVS=$((CONCURRENCY + 1)) \
    $AGPROF exec --out "$OUT" -- openenv harbor serve --dataset "$DATASET" --llm-url $VLLM --model "$MODEL" \
    --host 127.0.0.1 --port $SERVER_PORT --capture-port $CAPTURE_PORT \
    --expose direct --no-rollouts --no-run-history > "$LOGS/harbor.log" 2>&1 &
SERVER_PID=$!
wait_up $SERVER $SERVER_PID "$LOGS/harbor.log"
echo "OpenEnv server ready on $SERVER"

# 3. The trainer: TRL's example, unchanged. `agprof exec --out $OUT --` runs its trainer's train() inside
#    profile($OUT), the same directory as the OpenEnv server's.
$AGPROF exec --out "$OUT" ${PYSPY_STEPS:+--pyspy-steps $PYSPY_STEPS} --meta example=async_grpo_harbor -- \
    python "$TRL_SRC/examples/async_grpo_harbor/async_grpo_harbor.py" --server $SERVER --vllm-url $VLLM --model "$MODEL" --split "$DATASET" \
    --harness mini-swe-agent --sandbox $SANDBOX --n-tasks 3 --lora-r $LORA_R --learning-rate 1e-5 \
    --max-concurrent-rollouts $CONCURRENCY --num-generations $NUM_GENERATIONS --max-steps $MAX_STEPS \
    --max-staleness $MAX_STALENESS --agent-step-limit $STEP_LIMIT --output-dir "$LOGS/out" > "$LOGS/train.log" 2>&1
rc=$?
echo "trainer exit code $rc (log: $LOGS/train.log)"

# 4. Stop the OpenEnv server first, so it writes its last records, then rebuild the bundle with them: profile() built one
#    when train() returned, while the server was still running.
kill -INT $SERVER_PID 2>/dev/null
for _ in $(seq 30); do kill -0 $SERVER_PID 2>/dev/null || break; sleep 1; done
kill -9 $SERVER_PID 2>/dev/null
$AGPROF build "$OUT"
$AGPROF check "$OUT.agprof"
$AGPROF sandbox "$OUT" | head -n 40
echo "open it with: $AGPROF view $OUT.agprof"
exit $rc
