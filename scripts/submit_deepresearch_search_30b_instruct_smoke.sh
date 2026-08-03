#!/bin/bash
# One-step Search-R1 official-data GRPO smoke from Qwen3-30B-A3B-Instruct-2507.
set -euo pipefail

WORKSPACE="${WORKSPACE:-/path/to/KTAscendRL}"

export ASCEND_RT_VISIBLE_DEVICES="${ASCEND_RT_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}"
export MODEL_PATH="${MODEL_PATH:-/path/to/workspace/models/Qwen3-30B-A3B-Instruct-2507}"
export N_GPUS="${N_GPUS:-8}"
export TP_SIZE="${TP_SIZE:-2}"
export TRAIN_BATCH_SIZE="${TRAIN_BATCH_SIZE:-8}"
export VAL_BATCH_SIZE="${VAL_BATCH_SIZE:-8}"
export PPO_MINI_BATCH_SIZE="${PPO_MINI_BATCH_SIZE:-8}"
export PPO_MICRO_BATCH_SIZE_PER_GPU="${PPO_MICRO_BATCH_SIZE_PER_GPU:-1}"
export ROLLOUT_N="${ROLLOUT_N:-4}"
export MAX_PROMPT_LENGTH="${MAX_PROMPT_LENGTH:-3072}"
export MAX_RESPONSE_LENGTH="${MAX_RESPONSE_LENGTH:-2048}"
export MAX_TOKEN_LEN="${MAX_TOKEN_LEN:-5120}"
export MAX_ASSISTANT_TURNS="${MAX_ASSISTANT_TURNS:-4}"
export MAX_USER_TURNS="${MAX_USER_TURNS:-4}"
export AGENT_NUM_WORKERS="${AGENT_NUM_WORKERS:-8}"
export START_RETRIEVER="${START_RETRIEVER:-0}"
export RETRIEVAL_SERVICE_URL="${RETRIEVAL_SERVICE_URL:-http://127.0.0.1:8000/retrieve}"
export TEST_FREQ="${TEST_FREQ:-0}"
export SAVE_FREQ="${SAVE_FREQ:-1}"
export TOTAL_EPOCHS="${TOTAL_EPOCHS:-1}"
export GPU_MEMORY_UTILIZATION="${GPU_MEMORY_UTILIZATION:-0.6}"
export EXPERIMENT_NAME="${EXPERIMENT_NAME:-search_r1_nq_hotpotqa_30b_instruct_smoke_$(date +%m%d_%H%M)}"
export RUN_DIR="${RUN_DIR:-$WORKSPACE/outputs/$EXPERIMENT_NAME}"

has_total_steps=0
has_train_max=0
has_val_max=0
has_dataloader_workers=0
for arg in "$@"; do
    if [[ "$arg" == trainer.total_training_steps=* ]]; then
        has_total_steps=1
    elif [[ "$arg" == data.train_max_samples=* ]]; then
        has_train_max=1
    elif [[ "$arg" == data.val_max_samples=* ]]; then
        has_val_max=1
    elif [[ "$arg" == data.dataloader_num_workers=* ]]; then
        has_dataloader_workers=1
    fi
done
if [ "$has_total_steps" = "0" ]; then
    set -- "$@" "trainer.total_training_steps=${TOTAL_TRAINING_STEPS:-1}"
fi
if [ "$has_train_max" = "0" ]; then
    set -- "$@" "data.train_max_samples=${SMOKE_TRAIN_MAX_SAMPLES:-32}"
fi
if [ "$has_val_max" = "0" ]; then
    set -- "$@" "data.val_max_samples=${SMOKE_VAL_MAX_SAMPLES:-8}"
fi
if [ "$has_dataloader_workers" = "0" ]; then
    set -- "$@" "data.dataloader_num_workers=${SMOKE_DATALOADER_NUM_WORKERS:-0}"
fi

exec bash "$WORKSPACE/scripts/submit_deepresearch_search_r1_30b_instruct.sh" "$@"
