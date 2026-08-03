#!/usr/bin/env bash
# Evaluate multiple CodeRL HF checkpoints on the same LCB sample.
set -euo pipefail

WORKSPACE="${WORKSPACE:-/path/to/KTAscendRL}"
LOG_DIR="${LOG_DIR:-$WORKSPACE/logs}"

CKPT_PATH="${CKPT_PATH:?ERROR: CKPT_PATH must point to a CodeRL checkpoint root}"
EXP_NAME="${EXP_NAME:-$(basename "$CKPT_PATH")}"
CHECKPOINT_STEPS="${CHECKPOINT_STEPS:-}"

LCB_SUBSETS="${LCB_SUBSETS:-official_v6_20250201_20250531}"
LCB_SAMPLE_SIZE="${LCB_SAMPLE_SIZE:-20}"
LCB_SAMPLE_SEED="${LCB_SAMPLE_SEED:-42}"
LCB_MAX_TOKENS="${LCB_MAX_TOKENS:-8192}"
LCB_EVAL_BATCH_SIZE="${LCB_EVAL_BATCH_SIZE:-16}"
LCB_TEMPERATURE="${LCB_TEMPERATURE:-0.7}"
LCB_TOP_P="${LCB_TOP_P:-0.8}"
LCB_TOP_K="${LCB_TOP_K:-20}"
LCB_MIN_P="${LCB_MIN_P:-0.0}"

FRONTEND_PORT_BASE="${FRONTEND_PORT_BASE:-30141}"
BACKEND_BASE_PORT_BASE="${BACKEND_BASE_PORT_BASE:-30151}"
DEVICE_GROUPS="${DEVICE_GROUPS:-0,1;2,3;4,5;6,7}"
TENSOR_PARALLEL_SIZE="${TENSOR_PARALLEL_SIZE:-2}"
SERVE_PROFILE="${SERVE_PROFILE:-long}"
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

EVAL_DIR="${EVAL_DIR:-$WORKSPACE/eval_results/coderl_ckpt_sweep/$EXP_NAME}"
LCB_SAMPLE_DIR="${LCB_SAMPLE_DIR:-$EVAL_DIR/lcb_samples_n${LCB_SAMPLE_SIZE}_seed${LCB_SAMPLE_SEED}}"
CHECK_ONLY="${CHECK_ONLY:-0}"

discover_steps() {
    find "$CKPT_PATH" -maxdepth 4 -path "*/global_step_*/actor/huggingface/config.json" -print 2>/dev/null \
        | sed -E 's#^.*/global_step_([0-9]+)/actor/huggingface/config\.json$#\1#' \
        | sort -n
}

if [[ -n "$CHECKPOINT_STEPS" ]]; then
    IFS=',' read -r -a steps <<< "$CHECKPOINT_STEPS"
else
    mapfile -t steps < <(discover_steps)
fi

if [[ "${#steps[@]}" -eq 0 ]]; then
    echo "ERROR: no checkpoints found under $CKPT_PATH/global_step_*/actor/huggingface" >&2
    exit 1
fi

mkdir -p "$EVAL_DIR" "$LOG_DIR"

echo "=========================================="
echo "  CodeRL LCB checkpoint sweep"
echo "  Experiment: $EXP_NAME"
echo "  Ckpt root:  $CKPT_PATH"
echo "  Steps:      ${steps[*]}"
echo "  Subsets:    $LCB_SUBSETS"
echo "  Sample:     n=$LCB_SAMPLE_SIZE seed=$LCB_SAMPLE_SEED"
echo "  Eval dir:   $EVAL_DIR"
echo "=========================================="

if [[ "$CHECK_ONLY" = "1" ]]; then
    for step in "${steps[@]}"; do
        model_path="$CKPT_PATH/global_step_${step}/actor/huggingface"
        if [[ ! -f "$model_path/config.json" ]]; then
            echo "ERROR: missing $model_path/config.json" >&2
            exit 1
        fi
    done
    echo "CHECK_ONLY=1, all requested HF checkpoints exist."
    exit 0
fi

idx=0
for step in "${steps[@]}"; do
    model_path="$CKPT_PATH/global_step_${step}/actor/huggingface"
    if [[ ! -f "$model_path/config.json" ]]; then
        echo "ERROR: missing $model_path/config.json" >&2
        exit 1
    fi

    model_name="${MODEL_NAME_PREFIX:-$EXP_NAME}_global_step_${step}"
    step_eval_dir="$EVAL_DIR/global_step_${step}"
    frontend_port=$((FRONTEND_PORT_BASE + idx))
    backend_base_port=$((BACKEND_BASE_PORT_BASE + idx * 10))

    echo "$(date '+%F %T') Evaluating $model_name on port $frontend_port"
    MODEL_PATH="$model_path" \
    MODEL_NAME="$model_name" \
    FRONTEND_PORT="$frontend_port" \
    BACKEND_BASE_PORT="$backend_base_port" \
    DEVICE_GROUPS="$DEVICE_GROUPS" \
    TENSOR_PARALLEL_SIZE="$TENSOR_PARALLEL_SIZE" \
    SERVE_PROFILE="$SERVE_PROFILE" \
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
    LCB_SUBSETS="$LCB_SUBSETS" \
    LCB_SAMPLE_SIZE="$LCB_SAMPLE_SIZE" \
    LCB_SAMPLE_SEED="$LCB_SAMPLE_SEED" \
    LCB_SAMPLE_DIR="$LCB_SAMPLE_DIR" \
    LCB_MAX_TOKENS="$LCB_MAX_TOKENS" \
    LCB_EVAL_BATCH_SIZE="$LCB_EVAL_BATCH_SIZE" \
    LCB_TEMPERATURE="$LCB_TEMPERATURE" \
    LCB_TOP_P="$LCB_TOP_P" \
    LCB_TOP_K="$LCB_TOP_K" \
    LCB_MIN_P="$LCB_MIN_P" \
    EVAL_DIR="$step_eval_dir" \
    LOG_DIR="$LOG_DIR" \
        bash "$WORKSPACE/scripts/submit_eval_lcb_one_ckpt.sh"

    idx=$((idx + 1))
done

echo "$(date '+%F %T') Sweep finished."
