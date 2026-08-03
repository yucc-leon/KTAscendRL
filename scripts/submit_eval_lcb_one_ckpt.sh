#!/usr/bin/env bash
# One-shot remote-node wrapper: serve a 30B HF ckpt on 8 cards, run LCB v5+v6,
# then kill the serve and exit.
#
# Submit on the cluster with the same web UI you use for training:
#   MODEL_PATH=/sharedata/.../actor/huggingface \
#   MODEL_NAME=coderl_step100 \
#   bash /path/to/KTAscendRL/scripts/submit_eval_lcb_one_ckpt.sh
#
# Optional knobs:
#   FRONTEND_PORT (default 30141) - if multiple eval jobs share a node, bump this
#   BACKEND_BASE_PORT (default 30151)
#   LCB_SUBSETS (default v5,v6) - comma-separated
#   LCB_LIMIT - cap rows for smoke
#   CHECK_ONLY=1 - print plan and exit (no serve, no eval)

set -euo pipefail

SHAREDATA="${SHAREDATA:-/path/to/workspace}"
WORKSPACE="${WORKSPACE:-$SHAREDATA/workspace/KTAscendRL}"
LOG_DIR="${LOG_DIR:-$WORKSPACE/logs}"

MODEL_PATH="${MODEL_PATH:?ERROR: MODEL_PATH must point to an HF directory (e.g. .../actor/huggingface)}"
MODEL_NAME="${MODEL_NAME:?ERROR: MODEL_NAME required, e.g. coderl_step100}"

FRONTEND_PORT="${FRONTEND_PORT:-30141}"
BACKEND_BASE_PORT="${BACKEND_BASE_PORT:-30151}"
DEVICE_GROUPS="${DEVICE_GROUPS:-0,1;2,3;4,5;6,7}"
SERVE_PROFILE="${SERVE_PROFILE:-long}"
TENSOR_PARALLEL_SIZE="${TENSOR_PARALLEL_SIZE:-2}"
HEALTH_TIMEOUT_SECONDS="${HEALTH_TIMEOUT_SECONDS:-1800}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-}"
MAX_NUM_SEQS="${MAX_NUM_SEQS:-}"
MAX_NUM_BATCHED_TOKENS="${MAX_NUM_BATCHED_TOKENS:-}"
GPU_MEMORY_UTILIZATION="${GPU_MEMORY_UTILIZATION:-}"
ENABLE_AUTO_TOOL_CHOICE="${ENABLE_AUTO_TOOL_CHOICE:-1}"
TOOL_CALL_PARSER="${TOOL_CALL_PARSER:-hermes}"
TOOL_CHAT_TEMPLATE="${TOOL_CHAT_TEMPLATE:-}"
VLLM_EXTRA_ARGS="${VLLM_EXTRA_ARGS:-}"
BACKEND_LAUNCH_STAGGER_SECONDS="${BACKEND_LAUNCH_STAGGER_SECONDS:-0}"

LCB_SUBSETS="${LCB_SUBSETS:-official_v5_20240801_20250131,official_v6_20250201_20250531}"
LCB_LIMIT="${LCB_LIMIT:-}"
LCB_SAMPLE_SIZE="${LCB_SAMPLE_SIZE:-}"
LCB_SAMPLE_SEED="${LCB_SAMPLE_SEED:-42}"
LCB_SAMPLE_DIR="${LCB_SAMPLE_DIR:-}"
LCB_MAX_TOKENS="${LCB_MAX_TOKENS:-16384}"
LCB_TEMPERATURE="${LCB_TEMPERATURE:-0.7}"
LCB_TOP_P="${LCB_TOP_P:-0.8}"
LCB_TOP_K="${LCB_TOP_K:-20}"
LCB_MIN_P="${LCB_MIN_P:-0.0}"
LCB_SEED="${LCB_SEED:-42}"
LCB_EVAL_BATCH_SIZE="${LCB_EVAL_BATCH_SIZE:-4}"
LCB_API_TIMEOUT="${LCB_API_TIMEOUT:-1800}"
LCB_STREAM="${LCB_STREAM:-0}"
LCB_STOP_SEQS="${LCB_STOP_SEQS:-}"
LCB_TRUNCATE_FIRST_CODE_BLOCK="${LCB_TRUNCATE_FIRST_CODE_BLOCK:-0}"
LCB_ASSISTANT_PREFILL="${LCB_ASSISTANT_PREFILL:-}"
LCB_EXTRA_BODY="${LCB_EXTRA_BODY:-}"
LCB_NO_THINK="${LCB_NO_THINK:-0}"     # 1 = prepend /no_think to disable Qwen3 thinking
EVAL_DIR="${EVAL_DIR:-$WORKSPACE/eval_results}"
CHECK_ONLY="${CHECK_ONLY:-0}"

if [[ ! -f "$MODEL_PATH/config.json" ]]; then
    echo "ERROR: $MODEL_PATH/config.json missing — is MODEL_PATH a valid HF dir?" >&2
    exit 1
fi

# Make sure the local EvalScope LCB jsonl slices exist before we burn serve
# time. eval_remote_sft_benchmarks.sh exits early if either subset is missing.
LCB_LOCAL_PATH="${LCB_LOCAL_PATH:-$WORKSPACE/data/evalscope_lcb_local}"
LCB_DATASET_DIR="${LCB_DATASET_DIR:-$WORKSPACE/data/livecodebench/code_generation_lite}"
PREPARE_LCB_SCRIPT="${PREPARE_LCB_SCRIPT:-/path/to/workspace/workspace/megatron_ascend_sft/scripts/step35_code_agent_sft/prepare_lcb_evalscope_local.py}"
mkdir -p "$LCB_LOCAL_PATH"
IFS=',' read -r -a __subsets <<< "$LCB_SUBSETS"
for __subset in "${__subsets[@]}"; do
    if [[ ! -f "$LCB_LOCAL_PATH/${__subset}.jsonl" ]]; then
        echo "$(date '+%T') Preparing missing LCB subset: $__subset"
        if [[ ! -f "$PREPARE_LCB_SCRIPT" ]]; then
            echo "ERROR: prepare_lcb_evalscope_local.py not found at $PREPARE_LCB_SCRIPT" >&2
            exit 1
        fi
        if [[ ! -d "$LCB_DATASET_DIR" ]]; then
            echo "ERROR: raw LCB dataset dir missing at $LCB_DATASET_DIR" >&2
            exit 1
        fi
        python "$PREPARE_LCB_SCRIPT" \
            --dataset-dir "$LCB_DATASET_DIR" \
            --output-dir "$LCB_LOCAL_PATH" \
            --subset "$__subset"
    fi
done

ts="$(date +%Y%m%d_%H%M%S)"
SERVE_LOG="$LOG_DIR/eval_${MODEL_NAME}_serve_${ts}.log"
EVAL_LOG="$LOG_DIR/eval_${MODEL_NAME}_eval_${ts}.log"
mkdir -p "$LOG_DIR"

echo "=========================================="
echo "  Eval wrapper: serve + LCB"
echo "  Model:        $MODEL_NAME"
echo "  Path:         $MODEL_PATH"
echo "  Frontend:     http://127.0.0.1:$FRONTEND_PORT/v1"
echo "  Devices:      $DEVICE_GROUPS"
echo "  Serve profile: $SERVE_PROFILE"
echo "  Max len:      ${MAX_MODEL_LEN:-<profile-default>}"
echo "  Max seqs:     ${MAX_NUM_SEQS:-<profile-default>}"
echo "  Max batch:    ${MAX_NUM_BATCHED_TOKENS:-<profile-default>}"
echo "  Mem util:     ${GPU_MEMORY_UTILIZATION:-<profile-default>}"
echo "  Subsets:      $LCB_SUBSETS"
echo "  Limit:        ${LCB_LIMIT:-<full>}"
echo "  Eval dir:     $EVAL_DIR"
echo "  Serve log:    $SERVE_LOG"
echo "  Eval log:     $EVAL_LOG"
echo "=========================================="

if [[ "$CHECK_ONLY" = "1" ]]; then
    echo "CHECK_ONLY=1, exiting without launching serve or eval."
    exit 0
fi

SERVE_PID=""
cleanup() {
    if [[ -n "$SERVE_PID" ]] && kill -0 "$SERVE_PID" 2>/dev/null; then
        echo "$(date '+%T') Stopping serve (PID $SERVE_PID)..."
        kill -- -"$SERVE_PID" 2>/dev/null || kill "$SERVE_PID" 2>/dev/null || true
        sleep 5
    fi
}
trap cleanup EXIT INT TERM

echo "$(date '+%T') Launching 8-card serve in background..."
(
    MODEL_PATH="$MODEL_PATH" \
    SERVED_MODEL_NAME="$MODEL_NAME" \
    FRONTEND_PORT="$FRONTEND_PORT" \
    BACKEND_BASE_PORT="$BACKEND_BASE_PORT" \
    DEVICE_GROUPS="$DEVICE_GROUPS" \
    SERVE_PROFILE="$SERVE_PROFILE" \
    TENSOR_PARALLEL_SIZE="$TENSOR_PARALLEL_SIZE" \
    HEALTH_TIMEOUT_SECONDS="$HEALTH_TIMEOUT_SECONDS" \
    MAX_MODEL_LEN="$MAX_MODEL_LEN" \
    MAX_NUM_SEQS="$MAX_NUM_SEQS" \
    MAX_NUM_BATCHED_TOKENS="$MAX_NUM_BATCHED_TOKENS" \
    GPU_MEMORY_UTILIZATION="$GPU_MEMORY_UTILIZATION" \
    ENABLE_AUTO_TOOL_CHOICE="$ENABLE_AUTO_TOOL_CHOICE" \
    TOOL_CALL_PARSER="$TOOL_CALL_PARSER" \
    TOOL_CHAT_TEMPLATE="$TOOL_CHAT_TEMPLATE" \
    VLLM_EXTRA_ARGS="$VLLM_EXTRA_ARGS" \
    BACKEND_LAUNCH_STAGGER_SECONDS="$BACKEND_LAUNCH_STAGGER_SECONDS" \
    LOG_DIR="$LOG_DIR" \
        setsid bash "$WORKSPACE/scripts/serve_qwen3_30b_sft_8card.sh"
) >"$SERVE_LOG" 2>&1 &
SERVE_PID=$!
echo "$(date '+%T') Serve PID (process group leader): $SERVE_PID"

echo "$(date '+%T') Waiting for frontend to become healthy..."
deadline=$((SECONDS + HEALTH_TIMEOUT_SECONDS))
until curl -fsS "http://127.0.0.1:$FRONTEND_PORT/v1/models" >/dev/null 2>&1; do
    if ! kill -0 "$SERVE_PID" 2>/dev/null; then
        echo "ERROR: serve PID $SERVE_PID exited before health check. See $SERVE_LOG" >&2
        exit 1
    fi
    if [[ "$SECONDS" -ge "$deadline" ]]; then
        echo "ERROR: frontend health timed out after ${HEALTH_TIMEOUT_SECONDS}s. See $SERVE_LOG" >&2
        exit 1
    fi
    sleep 10
done
echo "$(date '+%T') Frontend healthy."

echo "$(date '+%T') Running LCB eval..."
(
    TARGET_OPENAI_BASE_URL="http://127.0.0.1:$FRONTEND_PORT/v1" \
    TARGET_OPENAI_API_KEY=EMPTY \
    MODEL_NAME="$MODEL_NAME" \
    RUN_LCB=1 \
    RUN_BROWSECOMP=0 \
    LCB_SUBSETS="$LCB_SUBSETS" \
    LCB_LIMIT="$LCB_LIMIT" \
    LCB_SAMPLE_SIZE="$LCB_SAMPLE_SIZE" \
    LCB_SAMPLE_SEED="$LCB_SAMPLE_SEED" \
    LCB_SAMPLE_DIR="$LCB_SAMPLE_DIR" \
    LCB_MAX_TOKENS="$LCB_MAX_TOKENS" \
    LCB_TEMPERATURE="$LCB_TEMPERATURE" \
    LCB_TOP_P="$LCB_TOP_P" \
    LCB_TOP_K="$LCB_TOP_K" \
    LCB_MIN_P="$LCB_MIN_P" \
    LCB_SEED="$LCB_SEED" \
    LCB_EVAL_BATCH_SIZE="$LCB_EVAL_BATCH_SIZE" \
    LCB_API_TIMEOUT="$LCB_API_TIMEOUT" \
    LCB_STREAM="$LCB_STREAM" \
    LCB_STOP_SEQS="$LCB_STOP_SEQS" \
    LCB_TRUNCATE_FIRST_CODE_BLOCK="$LCB_TRUNCATE_FIRST_CODE_BLOCK" \
    LCB_ASSISTANT_PREFILL="$LCB_ASSISTANT_PREFILL" \
    LCB_EXTRA_BODY="$LCB_EXTRA_BODY" \
    LCB_NO_THINK="$LCB_NO_THINK" \
    EVAL_DIR="$EVAL_DIR" \
        bash "$WORKSPACE/scripts/eval_remote_sft_benchmarks.sh"
) >"$EVAL_LOG" 2>&1 &
EVAL_PID=$!

wait "$EVAL_PID"
eval_rc=$?
echo "$(date '+%T') Eval finished with rc=$eval_rc. See $EVAL_LOG"
exit "$eval_rc"
