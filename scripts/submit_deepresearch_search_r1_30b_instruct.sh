#!/bin/bash
# Search-R1 baseline entry on Qwen3-30B-A3B-Instruct-2507.
set -euo pipefail

WORKSPACE="${WORKSPACE:-/path/to/KTAscendRL}"
DATA_DIR="${DATA_DIR:-$WORKSPACE/data/search_r1/searchR1_processed_direct}"
AUTO_PREPARE_DATA="${AUTO_PREPARE_DATA:-1}"

if [ "$AUTO_PREPARE_DATA" = "1" ] && { [ ! -f "$DATA_DIR/train.parquet" ] || [ ! -f "$DATA_DIR/test.parquet" ]; }; then
    OUTPUT_DIR="$DATA_DIR" bash "$WORKSPACE/scripts/prepare_search_r1_official_data.sh"
fi

export MODEL_SIZE=30b_instruct
export MODEL_PATH="${MODEL_PATH:-/path/to/workspace/models/Qwen3-30B-A3B-Instruct-2507}"
export DATA_DIR
export PREBUILT_PARQUET=1
export START_RETRIEVER="${START_RETRIEVER:-0}"
export RETRIEVAL_SERVICE_URL="${RETRIEVAL_SERVICE_URL:-http://127.0.0.1:8000/retrieve}"
export TOOL_TOPK="${TOOL_TOPK:-3}"
export EXPERIMENT_NAME="${EXPERIMENT_NAME:-search_r1_nq_hotpotqa_30b_instruct_$(date +%m%d_%H%M)}"

exec bash "$WORKSPACE/scripts/submit_deepresearch_search_train.sh" "$@"
