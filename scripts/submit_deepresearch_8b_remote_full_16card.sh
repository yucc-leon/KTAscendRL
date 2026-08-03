#!/usr/bin/env bash
# 16-NPU variant of submit_deepresearch_8b_remote_full.sh
# Identical to the 8-card script except N_GPUS=16 and EXP_TAG includes "16card".
#
# Usage (on the 16-NPU node):
#   bash /path/to/KTAscendRL/scripts/submit_deepresearch_8b_remote_full_16card.sh

set -euo pipefail

WORKSPACE="${WORKSPACE:-/path/to/KTAscendRL}"
cd "$WORKSPACE"

build_visible_devices() {
    local n="$1"
    local out=""
    local i
    for ((i = 0; i < n; i++)); do
        [ -n "$out" ] && out+=","
        out+="$i"
    done
    echo "$out"
}

export N_GPUS="${N_GPUS:-16}"
export ASCEND_RT_VISIBLE_DEVICES="${ASCEND_RT_VISIBLE_DEVICES:-$(build_visible_devices "$N_GPUS")}"
export MODEL_SIZE=8b
export MODEL_PATH="${MODEL_PATH:-/path/to/workspace/models/Qwen3-8B}"

export DATA_DIR="${DATA_DIR:-$WORKSPACE/data/search_r1/searchR1_processed_direct}"
export AUTO_PREPARE_DATA="${AUTO_PREPARE_DATA:-1}"
export PREBUILT_PARQUET=1
export RUN_MODE=train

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

export TP_SIZE="${TP_SIZE:-2}"
export FSDP_MODEL_DTYPE="${FSDP_MODEL_DTYPE:-bfloat16}"
export ACTOR_PARAM_OFFLOAD="${ACTOR_PARAM_OFFLOAD:-true}"
export ACTOR_OPTIMIZER_OFFLOAD="${ACTOR_OPTIMIZER_OFFLOAD:-true}"
export ROLLOUT_UPDATE_WEIGHTS_BUCKET_MEGABYTES="${ROLLOUT_UPDATE_WEIGHTS_BUCKET_MEGABYTES:-4096}"

export SMOKE_TRAIN_MAX_SAMPLES="${SMOKE_TRAIN_MAX_SAMPLES:-4096}"
export VAL_MAX_SAMPLES="${VAL_MAX_SAMPLES:-${SMOKE_VAL_MAX_SAMPLES:-128}}"

EXP_TAG="${EXP_TAG:-16card_rn${ROLLOUT_N}_ctx${MAX_TOKEN_LEN}}"
export EXPERIMENT_NAME="${EXPERIMENT_NAME:-search_r1_nq_hotpotqa_8b_${EXP_TAG}_$(date +%m%d_%H%M)}"
export LOG_FILE="${LOG_FILE:-$WORKSPACE/logs/deepresearch_search_8b_${EXP_TAG}_$(date +%Y%m%d_%H%M%S).log}"

cat <<EOF
==========================================
  DeepResearch 8B remote full run (16-card)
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

exec bash "$WORKSPACE/scripts/run_deepresearch_search_r1_8b_node.sh" "$@"
