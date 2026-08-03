#!/bin/bash
# ============================================================================
# Search-R1 local-retrieval QA evaluation.
#
# This evaluates a chat model on the preprocessed Search-R1 NQ/HotpotQA parquet
# using a local /retrieve service. It does not call external search APIs.
# ============================================================================
set -euo pipefail

SHAREDATA="${SHAREDATA:-/path/to/workspace}"
WORKSPACE="${WORKSPACE:-$SHAREDATA/workspace/KTAscendRL}"
CONDA_BASE="${CONDA_BASE:-$SHAREDATA/miniforge3}"
CONDA_ENV="${CONDA_ENV:-$CONDA_BASE/envs/verl-rl-train}"
PYTHON="${PYTHON:-$CONDA_ENV/bin/python}"
EVAL_DIR="${EVAL_DIR:-$WORKSPACE/eval_results}"

SEARCH_R1_EVAL_MODEL="${SEARCH_R1_EVAL_MODEL:-${MODEL_NAME:-}}"
SEARCH_R1_DATA_FILE="${SEARCH_R1_DATA_FILE:-$WORKSPACE/data/search_r1/searchR1_processed_direct/test.parquet}"
SEARCH_R1_DATA_SOURCES="${SEARCH_R1_DATA_SOURCES:-}"
SEARCH_R1_LIMIT="${SEARCH_R1_LIMIT:-10}"
SEARCH_R1_START_INDEX="${SEARCH_R1_START_INDEX:-0}"
SEARCH_R1_RANDOM_SEED="${SEARCH_R1_RANDOM_SEED:-}"
SEARCH_R1_TOPK="${SEARCH_R1_TOPK:-3}"
SEARCH_R1_MAX_TURNS="${SEARCH_R1_MAX_TURNS:-6}"
SEARCH_R1_MAX_TOKENS="${SEARCH_R1_MAX_TOKENS:-1024}"
SEARCH_R1_MAX_DOC_CHARS="${SEARCH_R1_MAX_DOC_CHARS:-2000}"
SEARCH_R1_TEMPERATURE="${SEARCH_R1_TEMPERATURE:-0.0}"
SEARCH_R1_TOP_P="${SEARCH_R1_TOP_P:-}"
SEARCH_R1_RETRIES="${SEARCH_R1_RETRIES:-3}"
SEARCH_R1_CHAT_TEMPLATE_ENABLE_THINKING="${SEARCH_R1_CHAT_TEMPLATE_ENABLE_THINKING:-false}"
SEARCH_R1_ASSISTANT_PREFILL="${SEARCH_R1_ASSISTANT_PREFILL:-}"
SEARCH_R1_PROTOCOL="${SEARCH_R1_PROTOCOL:-tool_call}"
RETRIEVAL_SERVICE_URL="${RETRIEVAL_SERVICE_URL:-http://127.0.0.1:8000}"
CHECK_ONLY="${CHECK_ONLY:-0}"
OUTPUT_DIR="${OUTPUT_DIR:-$EVAL_DIR/search_r1_qa_${SEARCH_R1_EVAL_MODEL:-check}_$(date +%m%d_%H%M)}"

mkdir -p "$OUTPUT_DIR"

ARGS=(
    "$WORKSPACE/scripts/eval_search_r1_qa.py"
    --output-dir "$OUTPUT_DIR"
    --data-file "$SEARCH_R1_DATA_FILE"
    --data-sources "$SEARCH_R1_DATA_SOURCES"
    --retriever-url "$RETRIEVAL_SERVICE_URL"
    --limit "$SEARCH_R1_LIMIT"
    --start-index "$SEARCH_R1_START_INDEX"
    --topk "$SEARCH_R1_TOPK"
    --max-turns "$SEARCH_R1_MAX_TURNS"
    --max-tokens "$SEARCH_R1_MAX_TOKENS"
    --max-doc-chars "$SEARCH_R1_MAX_DOC_CHARS"
    --temperature "$SEARCH_R1_TEMPERATURE"
    --retries "$SEARCH_R1_RETRIES"
    --chat-template-enable-thinking "$SEARCH_R1_CHAT_TEMPLATE_ENABLE_THINKING"
    --search-r1-assistant-prefill "$SEARCH_R1_ASSISTANT_PREFILL"
    --protocol "$SEARCH_R1_PROTOCOL"
)

if [ -n "$SEARCH_R1_RANDOM_SEED" ]; then
    ARGS+=(--random-seed "$SEARCH_R1_RANDOM_SEED")
fi
if [ -n "$SEARCH_R1_EVAL_MODEL" ]; then
    ARGS+=(--model "$SEARCH_R1_EVAL_MODEL")
fi
if [ -n "$SEARCH_R1_TOP_P" ]; then
    ARGS+=(--top-p "$SEARCH_R1_TOP_P")
fi
if [ "$CHECK_ONLY" = "1" ]; then
    ARGS+=(--check-only)
fi

echo "=========================================="
echo "  Search-R1 QA Evaluation"
echo "  Python:    $PYTHON"
echo "  Model:     ${SEARCH_R1_EVAL_MODEL:-<unset>}"
echo "  Data:      $SEARCH_R1_DATA_FILE"
echo "  Sources:   ${SEARCH_R1_DATA_SOURCES:-all}"
echo "  Protocol:  $SEARCH_R1_PROTOCOL"
echo "  Retriever: $RETRIEVAL_SERVICE_URL"
echo "  Limit:     $SEARCH_R1_LIMIT"
echo "  Rand seed: ${SEARCH_R1_RANDOM_SEED:-<unset>}"
echo "  Output:    $OUTPUT_DIR"
echo "=========================================="

"$PYTHON" "${ARGS[@]}" 2>&1 | tee "$OUTPUT_DIR/search_r1_eval.log"
