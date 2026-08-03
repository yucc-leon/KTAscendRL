#!/bin/bash
# One-step Search-R1 official-data GRPO smoke on Qwen3-8B.
set -euo pipefail

WORKSPACE="${WORKSPACE:-/path/to/KTAscendRL}"

export MODEL_SIZE=8b
export START_RETRIEVER="${START_RETRIEVER:-0}"
export RETRIEVAL_SERVICE_URL="${RETRIEVAL_SERVICE_URL:-http://127.0.0.1:8000/retrieve}"
export TEST_FREQ="${TEST_FREQ:-0}"
export SAVE_FREQ="${SAVE_FREQ:-1}"
export TOTAL_EPOCHS="${TOTAL_EPOCHS:-1}"
export EXPERIMENT_NAME="${EXPERIMENT_NAME:-search_r1_nq_hotpotqa_8b_smoke_$(date +%m%d_%H%M)}"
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
    set -- "$@" "data.train_max_samples=${SMOKE_TRAIN_MAX_SAMPLES:-16}"
fi
if [ "$has_val_max" = "0" ]; then
    set -- "$@" "data.val_max_samples=${SMOKE_VAL_MAX_SAMPLES:-4}"
fi
if [ "$has_dataloader_workers" = "0" ]; then
    set -- "$@" "data.dataloader_num_workers=${SMOKE_DATALOADER_NUM_WORKERS:-0}"
fi

exec bash "$WORKSPACE/scripts/submit_deepresearch_search_r1_8b.sh" "$@"
