#!/bin/bash
# Zero-shot local search/open/finish rollout smoke test.
set -euo pipefail

SHAREDATA="${SHAREDATA:-/path/to/workspace}"
WORKSPACE="${WORKSPACE:-$SHAREDATA/workspace/KTAscendRL}"
CONDA_BASE="${CONDA_BASE:-$SHAREDATA/miniforge3}"
CONDA_ENV="${CONDA_ENV:-$CONDA_BASE/envs/verl-rl-train}"
PYTHON="${PYTHON:-$CONDA_ENV/bin/python}"
EVAL_DIR="${EVAL_DIR:-$WORKSPACE/eval_results}"

LOCAL_SEARCH_MODEL="${LOCAL_SEARCH_MODEL:-}"
LOCAL_SEARCH_LIMIT="${LOCAL_SEARCH_LIMIT:-3}"
LOCAL_SEARCH_MAX_TURNS="${LOCAL_SEARCH_MAX_TURNS:-8}"
LOCAL_SEARCH_MAX_TOKENS="${LOCAL_SEARCH_MAX_TOKENS:-512}"
LOCAL_SEARCH_TEMPERATURE="${LOCAL_SEARCH_TEMPERATURE:-0.0}"
LOCAL_SEARCH_CHAT_TEMPLATE_ENABLE_THINKING="${LOCAL_SEARCH_CHAT_TEMPLATE_ENABLE_THINKING:-false}"
CHECK_ONLY="${CHECK_ONLY:-0}"
OUTPUT_DIR="${OUTPUT_DIR:-$EVAL_DIR/local_search_zero_shot_${LOCAL_SEARCH_MODEL:-check}_$(date +%m%d_%H%M)}"

mkdir -p "$OUTPUT_DIR"

ARGS=(
    "$WORKSPACE/scripts/run_local_search_rollout.py"
    --output-dir "$OUTPUT_DIR"
    --limit "$LOCAL_SEARCH_LIMIT"
    --max-turns "$LOCAL_SEARCH_MAX_TURNS"
    --max-tokens "$LOCAL_SEARCH_MAX_TOKENS"
    --temperature "$LOCAL_SEARCH_TEMPERATURE"
    --chat-template-enable-thinking "$LOCAL_SEARCH_CHAT_TEMPLATE_ENABLE_THINKING"
)

if [ -n "$LOCAL_SEARCH_MODEL" ]; then
    ARGS+=(--model "$LOCAL_SEARCH_MODEL")
fi
if [ "$CHECK_ONLY" = "1" ]; then
    ARGS+=(--check-only)
fi
if [ -n "${LOCAL_SEARCH_EXTRA_ARGS:-}" ]; then
    # shellcheck disable=SC2206
    EXTRA_ARGS=($LOCAL_SEARCH_EXTRA_ARGS)
    ARGS+=("${EXTRA_ARGS[@]}")
fi

echo "=========================================="
echo "  Local Search Zero-Shot Rollout"
echo "  Python:    $PYTHON"
echo "  Model:     ${LOCAL_SEARCH_MODEL:-<unset>}"
echo "  Limit:     $LOCAL_SEARCH_LIMIT"
echo "  Max turns: $LOCAL_SEARCH_MAX_TURNS"
echo "  Output:    $OUTPUT_DIR"
echo "=========================================="

"$PYTHON" "${ARGS[@]}" 2>&1 | tee "$OUTPUT_DIR/local_search_rollout.log"
