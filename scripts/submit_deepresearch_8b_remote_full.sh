#!/usr/bin/env bash
# Remote-node DeepResearch/Search-R1 training on Qwen3-8B with larger budgets.
#
# Run this inside a submitted NPU task/container, not on the two-NPU workspace
# machine if you want the larger defaults below.
#
# Example:
#   bash /path/to/KTAscendRL/scripts/submit_deepresearch_8b_remote_full.sh
#
# Useful overrides:
#   N_GPUS=8 TOTAL_TRAINING_STEPS=200 ROLLOUT_N=8 bash scripts/submit_deepresearch_8b_remote_full.sh

set -euo pipefail

WORKSPACE="${WORKSPACE:-/path/to/KTAscendRL}"
cd "$WORKSPACE"

detect_npus() {
    if [ -n "${ASCEND_RT_VISIBLE_DEVICES:-}" ]; then
        echo "$ASCEND_RT_VISIBLE_DEVICES" | tr ',' '\n' | sed '/^$/d' | wc -l
        return
    fi
    if command -v npu-smi >/dev/null 2>&1; then
        local count
        count="$(npu-smi info 2>/dev/null | grep -c "Ascend910" || true)"
        if [ -n "$count" ] && [ "$count" -gt 0 ] 2>/dev/null; then
            echo "$count"
            return
        fi
    fi
    ls -d /dev/davinci[0-9]* 2>/dev/null | wc -l
}

build_visible_devices() {
    local n="$1"
    local out=""
    local i
    for ((i = 0; i < n; i++)); do
        if [ -n "$out" ]; then
            out+=","
        fi
        out+="$i"
    done
    echo "$out"
}

N_GPUS="${N_GPUS:-$(detect_npus)}"
if [ -z "$N_GPUS" ] || [ "$N_GPUS" -le 0 ] 2>/dev/null; then
    N_GPUS=8
fi

export ASCEND_RT_VISIBLE_DEVICES="${ASCEND_RT_VISIBLE_DEVICES:-$(build_visible_devices "$N_GPUS")}"
export N_GPUS
export MODEL_SIZE=8b
export MODEL_PATH="${MODEL_PATH:-/path/to/workspace/models/Qwen3-8B}"

# Search-R1 official data and local wiki-18 retriever.
export DATA_DIR="${DATA_DIR:-$WORKSPACE/data/search_r1/searchR1_processed_direct}"
export AUTO_PREPARE_DATA="${AUTO_PREPARE_DATA:-1}"
export PREBUILT_PARQUET=1
export RUN_MODE=train

# Larger remote defaults. Keep them overridable from the submit UI/env.
export TOTAL_TRAINING_STEPS="${TOTAL_TRAINING_STEPS:-100}"
export TOTAL_EPOCHS="${TOTAL_EPOCHS:-1}"
export SAVE_FREQ="${SAVE_FREQ:-10}"
export TEST_FREQ="${TEST_FREQ:-10}"
export TRAIN_BATCH_SIZE="${TRAIN_BATCH_SIZE:-8}"
export VAL_BATCH_SIZE="${VAL_BATCH_SIZE:-8}"
export PPO_MINI_BATCH_SIZE="${PPO_MINI_BATCH_SIZE:-8}"
export PPO_MICRO_BATCH_SIZE_PER_GPU="${PPO_MICRO_BATCH_SIZE_PER_GPU:-1}"
export ROLLOUT_N="${ROLLOUT_N:-8}"
export MAX_PROMPT_LENGTH="${MAX_PROMPT_LENGTH:-3072}"
export MAX_RESPONSE_LENGTH="${MAX_RESPONSE_LENGTH:-2048}"
export MAX_TOKEN_LEN="${MAX_TOKEN_LEN:-5120}"
export MAX_ASSISTANT_TURNS="${MAX_ASSISTANT_TURNS:-6}"
export MAX_USER_TURNS="${MAX_USER_TURNS:-6}"
export AGENT_NUM_WORKERS="${AGENT_NUM_WORKERS:-8}"
export TOOL_TOPK="${TOOL_TOPK:-5}"
export TOOL_NUM_WORKERS="${TOOL_NUM_WORKERS:-32}"
export TOOL_RATE_LIMIT="${TOOL_RATE_LIMIT:-32}"
export TRAIN_TEMPERATURE="${TRAIN_TEMPERATURE:-1.0}"
export GPU_MEMORY_UTILIZATION="${GPU_MEMORY_UTILIZATION:-0.60}"

# 8B full-parameter GRPO on Ascend needs these for stability.
export TP_SIZE="${TP_SIZE:-2}"
export FSDP_MODEL_DTYPE="${FSDP_MODEL_DTYPE:-bfloat16}"
export ACTOR_PARAM_OFFLOAD="${ACTOR_PARAM_OFFLOAD:-true}"
export ACTOR_OPTIMIZER_OFFLOAD="${ACTOR_OPTIMIZER_OFFLOAD:-true}"
export ROLLOUT_UPDATE_WEIGHTS_BUCKET_MEGABYTES="${ROLLOUT_UPDATE_WEIGHTS_BUCKET_MEGABYTES:-4096}"

# Use enough samples for the requested training steps.
export SMOKE_TRAIN_MAX_SAMPLES="${SMOKE_TRAIN_MAX_SAMPLES:-4096}"
export VAL_MAX_SAMPLES="${VAL_MAX_SAMPLES:-${SMOKE_VAL_MAX_SAMPLES:-128}}"

EXP_TAG="${EXP_TAG:-remote_full_rn${ROLLOUT_N}_ctx${MAX_TOKEN_LEN}}"
export EXPERIMENT_NAME="${EXPERIMENT_NAME:-search_r1_nq_hotpotqa_8b_${EXP_TAG}_$(date +%m%d_%H%M)}"
export LOG_FILE="${LOG_FILE:-$WORKSPACE/logs/deepresearch_search_8b_${EXP_TAG}_$(date +%Y%m%d_%H%M%S).log}"

cat <<EOF
==========================================
  DeepResearch 8B remote full run
  Host:                $(hostname)
  Visible devices:     $ASCEND_RT_VISIBLE_DEVICES
  N_GPUS:              $N_GPUS
  TP_SIZE:             $TP_SIZE
  Model:               $MODEL_PATH
  Steps:               $TOTAL_TRAINING_STEPS
  Train batch:         $TRAIN_BATCH_SIZE
  PPO mini batch:      $PPO_MINI_BATCH_SIZE
  Rollout N:           $ROLLOUT_N
  Max prompt/response: $MAX_PROMPT_LENGTH / $MAX_RESPONSE_LENGTH
  Max token len:       $MAX_TOKEN_LEN
  Max turns:           $MAX_ASSISTANT_TURNS
  Tool topk:           $TOOL_TOPK
  Val max samples:     $VAL_MAX_SAMPLES
  Save/Test freq:      $SAVE_FREQ / $TEST_FREQ
  Experiment:          $EXPERIMENT_NAME
  Log:                 $LOG_FILE
==========================================
EOF

if [ "${CHECK_ONLY:-0}" = "1" ]; then
    exec bash "$WORKSPACE/scripts/submit_deepresearch_search_r1_8b.sh" "$@"
fi

exec bash "$WORKSPACE/scripts/run_deepresearch_search_r1_8b_node.sh" "$@"
