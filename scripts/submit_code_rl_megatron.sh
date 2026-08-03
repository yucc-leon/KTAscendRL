#!/bin/bash
# ============================================================================
# Unified Code RL Megatron entrypoint.
#
# Usage:
#   MODEL_SIZE=8b CHECK_ONLY=1 bash scripts/submit_code_rl_megatron.sh
#   MODEL_SIZE=8b CLUSTER_RUN=1 bash scripts/submit_code_rl_megatron.sh
#   CODE_RL_PRESET=lcb_smoke MODEL_SIZE=8b CHECK_ONLY=1 bash scripts/submit_code_rl_megatron.sh
#   MODEL_SIZE=30b_sft CLUSTER_RUN=1 bash scripts/submit_code_rl_megatron.sh
#
# MODEL_SIZE: 4b | 8b | 30b | 30b_sft
# CODE_RL_PRESET: unset | lcb_smoke
# CLUSTER_RUN=1 is required for training to avoid accidental local launches.
# ============================================================================
set -euo pipefail

WORKSPACE="${WORKSPACE:-/path/to/KTAscendRL}"
cd "$WORKSPACE"

MODEL_SIZE="${MODEL_SIZE:-8b}"
CODE_RL_PRESET="${CODE_RL_PRESET:-}"

apply_code_rl_preset() {
    case "$CODE_RL_PRESET" in
        ""|"none")
            return 0
            ;;
        lcb_smoke)
            export MODEL_SIZE="${MODEL_SIZE:-8b}"
            export MODEL_LABEL="${MODEL_LABEL:-8b-base-lcb20}"
            export EXP_NAME="${EXP_NAME:-cr8b-lcb20-lowkv_$(date +%m%d_%H%M)}"
            export CODE_RL_DATA_DIR="${CODE_RL_DATA_DIR:-$WORKSPACE/data/coderl_lcb_v6_sample20_seed42_evalscope_rl}"
            export REWARD_SCRIPT="${REWARD_SCRIPT:-$WORKSPACE/scripts/lcb_code_fence_reward.py}"
            export LCB_REWARD_EARLY_STOP_ON_FAIL="${LCB_REWARD_EARLY_STOP_ON_FAIL:-1}"
            export VAL_BEFORE_TRAIN="${VAL_BEFORE_TRAIN:-True}"
            export TOTAL_TRAINING_STEPS="${TOTAL_TRAINING_STEPS:-1}"
            export TOTAL_EPOCHS="${TOTAL_EPOCHS:-1}"
            export TRAIN_MAX_SAMPLES="${TRAIN_MAX_SAMPLES:-16}"
            export VAL_MAX_SAMPLES="${VAL_MAX_SAMPLES:-20}"
            export TRAIN_BATCH_SIZE="${TRAIN_BATCH_SIZE:-8}"
            export PPO_MINI_BATCH_SIZE="${PPO_MINI_BATCH_SIZE:-8}"
            export ROLLOUT_N="${ROLLOUT_N:-1}"
            export ROLLOUT_TEMPERATURE="${ROLLOUT_TEMPERATURE:-0.7}"
            export ROLLOUT_TOP_P="${ROLLOUT_TOP_P:-0.8}"
            export ROLLOUT_MAX_NUM_SEQS="${ROLLOUT_MAX_NUM_SEQS:-16}"
            export ROLLOUT_GPU_MEMORY_UTILIZATION="${ROLLOUT_GPU_MEMORY_UTILIZATION:-0.6}"
            export MAX_PROMPT_LENGTH="${MAX_PROMPT_LENGTH:-2048}"
            export MAX_RESPONSE_LENGTH="${MAX_RESPONSE_LENGTH:-4096}"
            export ROLLOUT_MAX_MODEL_LEN="${ROLLOUT_MAX_MODEL_LEN:-6144}"
            export ROLLOUT_MAX_NUM_BATCHED_TOKENS="${ROLLOUT_MAX_NUM_BATCHED_TOKENS:-6144}"
            export ACTOR_PPO_MAX_TOKEN_LEN_PER_GPU="${ACTOR_PPO_MAX_TOKEN_LEN_PER_GPU:-6144}"
            export REWARD_TIMEOUT="${REWARD_TIMEOUT:-30}"
            export REWARD_MAX_CASES="${REWARD_MAX_CASES:-100000}"
            export REWARD_PARALLEL="${REWARD_PARALLEL:-4}"
            export SAVE_FREQ="${SAVE_FREQ:-100}"
            export TEST_FREQ="${TEST_FREQ:-100}"
            export LOG_VAL_GENERATIONS="${LOG_VAL_GENERATIONS:-20}"
            ;;
        *)
            echo "ERROR: unknown CODE_RL_PRESET=$CODE_RL_PRESET; expected unset, none, or lcb_smoke."
            exit 2
            ;;
    esac
}

apply_code_rl_preset

if [ "${CHECK_ONLY:-0}" != "1" ] && [ "${DRY_RUN:-0}" != "1" ] && \
   [ "${CLUSTER_RUN:-0}" != "1" ] && [ "${ALLOW_LOCAL_CODERL:-0}" != "1" ]; then
    echo "ERROR: refusing to start CodeRL training without CLUSTER_RUN=1."
    echo "Local validation: MODEL_SIZE=$MODEL_SIZE CHECK_ONLY=1 bash scripts/submit_code_rl_megatron.sh"
    echo "Platform run:     MODEL_SIZE=$MODEL_SIZE CLUSTER_RUN=1 bash scripts/submit_code_rl_megatron.sh"
    exit 2
fi

if [ -n "$CODE_RL_PRESET" ] && [ "$CODE_RL_PRESET" != "none" ]; then
    echo "Using CodeRL preset: $CODE_RL_PRESET"
fi

case "$MODEL_SIZE" in
    4b)
        export MODEL_LABEL="${MODEL_LABEL:-4b}"
        export MODEL_PATH="${MODEL_PATH:-/path/to/workspace/models/Qwen3-4B-Instruct-2507}"
        export EXP_NAME="${EXP_NAME:-code_rl_4b_megatron_$(date +%m%d_%H%M)}"
        export TRAIN_TP="${TRAIN_TP:-2}"
        export TRAIN_PP="${TRAIN_PP:-1}"
        export TRAIN_CP="${TRAIN_CP:-1}"
        export INFER_TP="${INFER_TP:-1}"
        exec bash "$WORKSPACE/scripts/internal/code_rl_megatron_dense.sh" "$@"
        ;;
    8b)
        export MODEL_LABEL="${MODEL_LABEL:-8b}"
        export MODEL_PATH="${MODEL_PATH:-/path/to/workspace/models/Qwen3-8B-Base}"
        export EXP_NAME="${EXP_NAME:-code_rl_8b_base_$(date +%m%d_%H%M)}"
        export TRAIN_TP="${TRAIN_TP:-2}"
        export TRAIN_PP="${TRAIN_PP:-1}"
        export TRAIN_CP="${TRAIN_CP:-1}"
        export INFER_TP="${INFER_TP:-2}"
        export TRAIN_BATCH_SIZE="${TRAIN_BATCH_SIZE:-16}"
        export PPO_MINI_BATCH_SIZE="${PPO_MINI_BATCH_SIZE:-16}"
        export ROLLOUT_N="${ROLLOUT_N:-4}"
        export ROLLOUT_GPU_MEMORY_UTILIZATION="${ROLLOUT_GPU_MEMORY_UTILIZATION:-0.8}"
        export ROLLOUT_MAX_NUM_BATCHED_TOKENS="${ROLLOUT_MAX_NUM_BATCHED_TOKENS:-10240}"
        export ROLLOUT_MAX_MODEL_LEN="${ROLLOUT_MAX_MODEL_LEN:-10240}"
        export ACTOR_PPO_MAX_TOKEN_LEN_PER_GPU="${ACTOR_PPO_MAX_TOKEN_LEN_PER_GPU:-10240}"
        export ACTOR_PARAM_OFFLOAD="${ACTOR_PARAM_OFFLOAD:-True}"
        export ACTOR_GRAD_OFFLOAD="${ACTOR_GRAD_OFFLOAD:-True}"
        export ACTOR_OPTIMIZER_OFFLOAD="${ACTOR_OPTIMIZER_OFFLOAD:-False}"
        export REF_PARAM_OFFLOAD="${REF_PARAM_OFFLOAD:-True}"
        export SAVE_FREQ="${SAVE_FREQ:-50}"
        export TEST_FREQ="${TEST_FREQ:-50}"
        export TOTAL_EPOCHS="${TOTAL_EPOCHS:-1}"
        export LOG_VAL_GENERATIONS="${LOG_VAL_GENERATIONS:-20}"
        if [ "${ASYNC:-0}" = "1" ]; then
            exec bash "$WORKSPACE/scripts/internal/code_rl_megatron_async.sh" "$@"
        fi
        exec bash "$WORKSPACE/scripts/internal/code_rl_megatron_dense.sh" "$@"
        ;;
    30b)
        export MODEL_PATH="${MODEL_PATH:-/path/to/workspace/models/Qwen3-30B-A3B-Instruct-2507}"
        export EXP_NAME="${EXP_NAME:-code_rl_30b_megatron_$(date +%m%d_%H%M)}"
        exec bash "$WORKSPACE/scripts/internal/code_rl_megatron_30b_moe.sh" "$@"
        ;;
    30b_sft)
        SFT_MODEL_PATH="${SFT_MODEL_PATH:-/sharedata/sy/code/rl/model/Qwen3-30B-A3B-Base-sft-new-full-iter_0011000-hf}"
        export MODEL_PATH="${MODEL_PATH:-$SFT_MODEL_PATH}"
        export EXP_NAME="${EXP_NAME:-code_rl_30b_sft_megatron_$(date +%m%d_%H%M)}"
        export CKPT_PATH="${CKPT_PATH:-$WORKSPACE/checkpoints/$EXP_NAME}"
        exec bash "$WORKSPACE/scripts/internal/code_rl_megatron_30b_moe.sh" "$@"
        ;;
    *)
        echo "ERROR: unknown MODEL_SIZE=$MODEL_SIZE; expected 4b, 8b, 30b, or 30b_sft."
        exit 2
        ;;
esac
