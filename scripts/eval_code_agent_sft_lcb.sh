#!/usr/bin/env bash
# Standalone LCB evaluation entry for the Step-3.5 code/agent SFT Megatron checkpoints.
#
# Typical usage on an 8-card serving/eval node:
#   CHECKPOINT_ITERS=4160 bash scripts/eval_code_agent_sft_lcb.sh
#   CHECKPOINT_ITERS=1040,2080,3120,4160 bash scripts/eval_code_agent_sft_lcb.sh
#
# This script intentionally does not launch SFT training. It can be resumed after
# train_full_then_lcb.sh crashes during export/serve/eval.
set -euo pipefail

SHAREDATA="${SHAREDATA:-/path/to/workspace}"
WORKSPACE="${WORKSPACE:-$SHAREDATA/workspace/KTAscendRL}"
CODE_AGENT_SFT_ROOT="${CODE_AGENT_SFT_ROOT:-$SHAREDATA/workspace/megatron_ascend_sft/scripts/step35_code_agent_sft}"

CKPT_ROOT="${CKPT_ROOT:-$SHAREDATA/model/Qwen3-30B-A3B-Base-sft-code-agent-v2}"
HF_CFG_DIR="${HF_CFG_DIR:-/sharedata/sy/code/rl/model/Qwen3-30B-A3B-Base}"
EXPORT_SCRIPT="${EXPORT_SCRIPT:-$CODE_AGENT_SFT_ROOT/export_mg_ckpt_to_hf.sh}"
MODEL_NAME_PREFIX="${MODEL_NAME_PREFIX:-qwen3-30b-a3b-code-agent-v2}"
BASELINE_MODEL_PATH="${BASELINE_MODEL_PATH:-/sharedata/sy/code/rl/model/Qwen3-30B-A3B-Base-sft-new-full-iter_0011000-hf}"

EVAL_ROOT="${EVAL_ROOT:-$WORKSPACE/eval_results/code_agent_sft_lcb}"
LOG_DIR="${LOG_DIR:-$WORKSPACE/logs/code_agent_sft_lcb}"
ONE_CKPT_EVAL_SCRIPT="${ONE_CKPT_EVAL_SCRIPT:-$WORKSPACE/scripts/submit_eval_lcb_one_ckpt.sh}"
PREPARE_LCB_SCRIPT="${PREPARE_LCB_SCRIPT:-$CODE_AGENT_SFT_ROOT/prepare_lcb_evalscope_local.py}"
PATCH_QWEN3_HF_CONFIG_SCRIPT="${PATCH_QWEN3_HF_CONFIG_SCRIPT:-$WORKSPACE/scripts/patch_qwen3_hf_generation_config.py}"
PATCH_QWEN3_HF_CONFIG="${PATCH_QWEN3_HF_CONFIG:-1}"

FRONTEND_PORT="${FRONTEND_PORT:-30141}"
BACKEND_BASE_PORT="${BACKEND_BASE_PORT:-30151}"
DEVICE_GROUPS="${DEVICE_GROUPS:-0,1;2,3;4,5;6,7}"
SERVE_PROFILE="${SERVE_PROFILE:-long}"
TENSOR_PARALLEL_SIZE="${TENSOR_PARALLEL_SIZE:-2}"
HEALTH_TIMEOUT_SECONDS="${HEALTH_TIMEOUT_SECONDS:-1800}"
BACKEND_LAUNCH_STAGGER_SECONDS="${BACKEND_LAUNCH_STAGGER_SECONDS:-60}"

LCB_LOCAL_PATH="${LCB_LOCAL_PATH:-$WORKSPACE/data/evalscope_lcb_local}"
LCB_DATASET_DIR="${LCB_DATASET_DIR:-$WORKSPACE/data/livecodebench/code_generation_lite}"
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
LCB_EVAL_BATCH_SIZE="${LCB_EVAL_BATCH_SIZE:-1}"
LCB_API_TIMEOUT="${LCB_API_TIMEOUT:-3600}"
LCB_STREAM="${LCB_STREAM:-0}"
LCB_STOP_SEQS="${LCB_STOP_SEQS:-}"
LCB_TRUNCATE_FIRST_CODE_BLOCK="${LCB_TRUNCATE_FIRST_CODE_BLOCK:-0}"
LCB_ASSISTANT_PREFILL="${LCB_ASSISTANT_PREFILL:-}"
LCB_EXTRA_BODY="${LCB_EXTRA_BODY:-}"  # model trained with <think> in loss → let it think freely; override with enable_thinking:false if needed
LCB_NO_THINK="${LCB_NO_THINK:-0}"
KTASCEND_PATCH_MOE_RENORM="${KTASCEND_PATCH_MOE_RENORM:-1}"

CHECKPOINT_ITERS="${CHECKPOINT_ITERS:-}"
TRAIN_ITERS="${TRAIN_ITERS:-4160}"
SAVE_INTERVAL="${SAVE_INTERVAL:-1040}"
EVAL_BASELINE="${EVAL_BASELINE:-0}"
EXPORT_ONLY="${EXPORT_ONLY:-0}"
EXPORT_OVERWRITE="${EXPORT_OVERWRITE:-0}"
SKIP_EXPORT="${SKIP_EXPORT:-0}"
SKIP_EXISTING="${SKIP_EXISTING:-0}"
CHECK_ONLY="${CHECK_ONLY:-0}"

mkdir -p "$EVAL_ROOT" "$LOG_DIR" "$LCB_LOCAL_PATH"

require_file() {
    local path="$1"
    if [[ ! -f "$path" ]]; then
        echo "ERROR: missing file: $path" >&2
        exit 1
    fi
}

require_dir() {
    local path="$1"
    if [[ ! -d "$path" ]]; then
        echo "ERROR: missing directory: $path" >&2
        exit 1
    fi
}

prepare_lcb_subsets() {
    local subset
    IFS=',' read -r -a subsets <<< "$LCB_SUBSETS"
    for subset in "${subsets[@]}"; do
        if [[ ! -f "$LCB_LOCAL_PATH/${subset}.jsonl" ]]; then
            echo "$(date '+%T') Preparing LCB subset: $subset"
            require_file "$PREPARE_LCB_SCRIPT"
            require_dir "$LCB_DATASET_DIR"
            python "$PREPARE_LCB_SCRIPT" \
                --dataset-dir "$LCB_DATASET_DIR" \
                --output-dir "$LCB_LOCAL_PATH" \
                --subset "$subset"
        fi
    done
}

build_iterations() {
    if [[ -n "$CHECKPOINT_ITERS" ]]; then
        CHECKPOINT_ITERS="${CHECKPOINT_ITERS//,/ }"
        read -r -a ITERATIONS <<< "$CHECKPOINT_ITERS"
        return
    fi

    ITERATIONS=()
    local iter="$SAVE_INTERVAL"
    while [[ "$iter" -le "$TRAIN_ITERS" ]]; do
        if [[ -d "$CKPT_ROOT/iter_$(printf '%07d' "$iter")" ]]; then
            ITERATIONS+=("$iter")
        fi
        iter=$((iter + SAVE_INTERVAL))
    done
    if [[ "${#ITERATIONS[@]}" -eq 0 ]]; then
        echo "ERROR: no checkpoint iterations found under $CKPT_ROOT; set CHECKPOINT_ITERS explicitly" >&2
        exit 1
    fi
}

eval_done() {
    local eval_dir="$1"
    local model_name="$2"
    local subset
    IFS=',' read -r -a subsets <<< "$LCB_SUBSETS"
    for subset in "${subsets[@]}"; do
        compgen -G "$eval_dir/lcb_${model_name}_${subset}_*" >/dev/null || return 1
    done
    return 0
}

export_iteration() {
    local iteration="$1"
    local tag="$2"
    local hf_dir="$3"

    if [[ "$SKIP_EXPORT" == "1" ]]; then
        require_file "$hf_dir/config.json"
        patch_hf_config "$hf_dir"
        return
    fi
    if [[ -f "$hf_dir/config.json" && "$EXPORT_OVERWRITE" != "1" ]]; then
        echo "$(date '+%T') HF export already exists, skip: $hf_dir"
        patch_hf_config "$hf_dir"
        return
    fi

    require_file "$EXPORT_SCRIPT"
    require_dir "$CKPT_ROOT/iter_$(printf '%07d' "$iteration")"
    echo "$(date '+%T') Exporting $tag to HF: $hf_dir"
    ITERATION="$iteration" \
    CKPT_ROOT="$CKPT_ROOT" \
    HF_SAVE_DIR="$hf_dir" \
    HF_CFG_DIR="$HF_CFG_DIR" \
    EXPORT_OVERWRITE="$EXPORT_OVERWRITE" \
        bash "$EXPORT_SCRIPT"
    patch_hf_config "$hf_dir"
}

patch_hf_config() {
    local hf_dir="$1"
    if [[ "$PATCH_QWEN3_HF_CONFIG" != "1" ]]; then
        return
    fi
    require_file "$PATCH_QWEN3_HF_CONFIG_SCRIPT"
    echo "$(date '+%T') Patching Qwen3 HF generation config: $hf_dir"
    python "$PATCH_QWEN3_HF_CONFIG_SCRIPT" "$hf_dir"
}

run_hf_eval() {
    local model_path="$1"
    local model_name="$2"
    local tag="$3"
    local eval_dir="$EVAL_ROOT/$tag"

    require_file "$model_path/config.json"
    mkdir -p "$eval_dir"

    if [[ "$SKIP_EXISTING" == "1" ]] && eval_done "$eval_dir" "$model_name"; then
        echo "$(date '+%T') Existing LCB outputs found, skip eval: $tag"
        return
    fi

    echo "$(date '+%T') Evaluating $tag"
    MODEL_PATH="$model_path" \
    MODEL_NAME="$model_name" \
    FRONTEND_PORT="$FRONTEND_PORT" \
    BACKEND_BASE_PORT="$BACKEND_BASE_PORT" \
    DEVICE_GROUPS="$DEVICE_GROUPS" \
    SERVE_PROFILE="$SERVE_PROFILE" \
    TENSOR_PARALLEL_SIZE="$TENSOR_PARALLEL_SIZE" \
    HEALTH_TIMEOUT_SECONDS="$HEALTH_TIMEOUT_SECONDS" \
    BACKEND_LAUNCH_STAGGER_SECONDS="$BACKEND_LAUNCH_STAGGER_SECONDS" \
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
    LCB_LOCAL_PATH="$LCB_LOCAL_PATH" \
    LCB_DATASET_DIR="$LCB_DATASET_DIR" \
    PREPARE_LCB_SCRIPT="$PREPARE_LCB_SCRIPT" \
    EVAL_DIR="$eval_dir" \
    LOG_DIR="$LOG_DIR" \
        bash "$ONE_CKPT_EVAL_SCRIPT"
}

require_dir "$WORKSPACE"
require_file "$ONE_CKPT_EVAL_SCRIPT"
require_dir "$CKPT_ROOT"
prepare_lcb_subsets
build_iterations

echo "=========================================="
echo "  Code/Agent SFT LCB Evaluation"
echo "  ckpt root:    $CKPT_ROOT"
echo "  iterations:   ${ITERATIONS[*]}"
echo "  eval root:    $EVAL_ROOT"
echo "  log dir:      $LOG_DIR"
echo "  subsets:      $LCB_SUBSETS"
echo "  limit:        ${LCB_LIMIT:-<full>}"
echo "  sample size:  ${LCB_SAMPLE_SIZE:-<unset>}"
echo "  export only:  $EXPORT_ONLY"
echo "  moe patch:    $KTASCEND_PATCH_MOE_RENORM"
echo "  hf patch:     $PATCH_QWEN3_HF_CONFIG"
echo "=========================================="

if [[ "$CHECK_ONLY" == "1" ]]; then
    echo "CHECK_ONLY complete."
    exit 0
fi

if [[ "$EVAL_BASELINE" == "1" ]]; then
    run_hf_eval "$BASELINE_MODEL_PATH" "${MODEL_NAME_PREFIX}-baseline-iter11000" "baseline_iter11000"
fi

for iteration in "${ITERATIONS[@]}"; do
    tag="iter_$(printf '%07d' "$iteration")"
    hf_dir="${HF_SAVE_DIR:-${CKPT_ROOT}-${tag}-hf}"
    model_name="${MODEL_NAME_PREFIX}-${tag}"

    export_iteration "$iteration" "$tag" "$hf_dir"
    if [[ "$EXPORT_ONLY" == "1" ]]; then
        continue
    fi
    run_hf_eval "$hf_dir" "$model_name" "$tag"
done

echo "Code/agent SFT LCB evaluation complete. Results under: $EVAL_ROOT"
