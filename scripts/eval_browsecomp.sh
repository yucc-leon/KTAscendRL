#!/bin/bash
# ============================================================================
# BrowseComp evaluation.
#
# Default target is the OpenAI Responses API because BrowseComp is a browsing
# benchmark and the Responses API supports the built-in web_search tool.
#
# Usage:
#   BROWSECOMP_MODEL=gpt-5 BROWSECOMP_LIMIT=10 OPENAI_API_KEY=... \
#       bash scripts/eval_browsecomp.sh
#
#   CHECK_ONLY=1 bash scripts/eval_browsecomp.sh
#
# For a local OpenAI-compatible server without browsing:
#   BROWSECOMP_PROVIDER=openai-compatible OPENAI_BASE_URL=http://127.0.0.1:8000/v1 \
#   OPENAI_API_KEY=dummy BROWSECOMP_MODEL=/path-or-served-name BROWSECOMP_WITH_BROWSING=0 \
#       bash scripts/eval_browsecomp.sh
#
# For an OpenAI-compatible server plus this script's search/visit agent loop:
#   BROWSECOMP_PROVIDER=openai-compatible-agent OPENAI_BASE_URL=http://host:port/v1 \
#   OPENAI_API_KEY=... BROWSECOMP_MODEL=gpt-4.1 \
#   BROWSECOMP_SCORER_PROVIDER=openai-compatible BROWSECOMP_SCORER_MODEL=gpt-4.1 \
#       bash scripts/eval_browsecomp.sh
# ============================================================================
set -euo pipefail

SHAREDATA="${SHAREDATA:-/path/to/workspace}"
WORKSPACE="${WORKSPACE:-$SHAREDATA/workspace/KTAscendRL}"
CONDA_BASE="${CONDA_BASE:-$SHAREDATA/miniforge3}"
CONDA_ENV="${CONDA_ENV:-$CONDA_BASE/envs/verl-rl-train}"
PYTHON="${PYTHON:-$CONDA_ENV/bin/python}"
LOG_DIR="${LOG_DIR:-$WORKSPACE/logs}"
EVAL_DIR="${EVAL_DIR:-$WORKSPACE/eval_results}"

BROWSECOMP_MODEL="${BROWSECOMP_MODEL:-}"
BROWSECOMP_PROVIDER="${BROWSECOMP_PROVIDER:-openai-responses}"
BROWSECOMP_LIMIT="${BROWSECOMP_LIMIT:-10}"
BROWSECOMP_SEED="${BROWSECOMP_SEED:-0}"
BROWSECOMP_WITH_BROWSING="${BROWSECOMP_WITH_BROWSING:-1}"
BROWSECOMP_TEMPERATURE="${BROWSECOMP_TEMPERATURE:-0.0}"
BROWSECOMP_TOP_P="${BROWSECOMP_TOP_P:-}"
BROWSECOMP_MAX_OUTPUT_TOKENS="${BROWSECOMP_MAX_OUTPUT_TOKENS:-4096}"
BROWSECOMP_CHAT_TEMPLATE_ENABLE_THINKING="${BROWSECOMP_CHAT_TEMPLATE_ENABLE_THINKING:-false}"
BROWSECOMP_SCORER_CHAT_TEMPLATE_ENABLE_THINKING="${BROWSECOMP_SCORER_CHAT_TEMPLATE_ENABLE_THINKING:-unset}"
BROWSECOMP_AGENT_MAX_TURNS="${BROWSECOMP_AGENT_MAX_TURNS:-8}"
BROWSECOMP_AGENT_SEARCH_RESULTS="${BROWSECOMP_AGENT_SEARCH_RESULTS:-5}"
BROWSECOMP_AGENT_PAGE_CHARS="${BROWSECOMP_AGENT_PAGE_CHARS:-12000}"
BROWSECOMP_AGENT_AUTO_VISIT_TOPK="${BROWSECOMP_AGENT_AUTO_VISIT_TOPK:-0}"
BROWSECOMP_AGENT_AUTO_VISIT_CHARS="${BROWSECOMP_AGENT_AUTO_VISIT_CHARS:-4000}"
BROWSECOMP_AGENT_AUTO_VISIT_SKIP_DOMAINS="${BROWSECOMP_AGENT_AUTO_VISIT_SKIP_DOMAINS:-}"
BROWSECOMP_SCORER_WORKERS="${BROWSECOMP_SCORER_WORKERS:-1}"
BROWSECOMP_MAX_PENDING_SCORERS="${BROWSECOMP_MAX_PENDING_SCORERS:-0}"
BROWSECOMP_RETRIES="${BROWSECOMP_RETRIES:-3}"
BROWSECOMP_SEARCH_PROVIDER="${BROWSECOMP_SEARCH_PROVIDER:-bing_rss}"
BROWSECOMP_SEARCH_CACHE="${BROWSECOMP_SEARCH_CACHE:-}"
BROWSECOMP_MAX_SEARCH_CALLS="${BROWSECOMP_MAX_SEARCH_CALLS:-0}"
BROWSECOMP_RESUME="${BROWSECOMP_RESUME:-1}"
BROWSECOMP_SAVE_PRIVATE="${BROWSECOMP_SAVE_PRIVATE:-0}"
CHECK_ONLY="${CHECK_ONLY:-0}"
OUTPUT_DIR="${OUTPUT_DIR:-$EVAL_DIR/browsecomp_${BROWSECOMP_MODEL:-check}_$(date +%m%d_%H%M)}"

mkdir -p "$OUTPUT_DIR" "$LOG_DIR"

export PATH="$CONDA_ENV/bin:$CONDA_BASE/bin:$PATH"

ARGS=(
    "$WORKSPACE/scripts/eval_browsecomp.py"
    --output-dir "$OUTPUT_DIR"
    --provider "$BROWSECOMP_PROVIDER"
    --limit "$BROWSECOMP_LIMIT"
    --seed "$BROWSECOMP_SEED"
    --temperature "$BROWSECOMP_TEMPERATURE"
    --max-output-tokens "$BROWSECOMP_MAX_OUTPUT_TOKENS"
    --chat-template-enable-thinking "$BROWSECOMP_CHAT_TEMPLATE_ENABLE_THINKING"
    --scorer-chat-template-enable-thinking "$BROWSECOMP_SCORER_CHAT_TEMPLATE_ENABLE_THINKING"
    --agent-max-turns "$BROWSECOMP_AGENT_MAX_TURNS"
    --agent-search-results "$BROWSECOMP_AGENT_SEARCH_RESULTS"
    --agent-page-chars "$BROWSECOMP_AGENT_PAGE_CHARS"
    --agent-auto-visit-topk "$BROWSECOMP_AGENT_AUTO_VISIT_TOPK"
    --agent-auto-visit-chars "$BROWSECOMP_AGENT_AUTO_VISIT_CHARS"
    --agent-auto-visit-skip-domains "$BROWSECOMP_AGENT_AUTO_VISIT_SKIP_DOMAINS"
    --scorer-workers "$BROWSECOMP_SCORER_WORKERS"
    --max-pending-scorers "$BROWSECOMP_MAX_PENDING_SCORERS"
    --retries "$BROWSECOMP_RETRIES"
    --search-provider "$BROWSECOMP_SEARCH_PROVIDER"
    --max-search-calls "$BROWSECOMP_MAX_SEARCH_CALLS"
)

if [ -n "$BROWSECOMP_MODEL" ]; then
    ARGS+=(--model "$BROWSECOMP_MODEL")
fi
if [ "$BROWSECOMP_WITH_BROWSING" = "1" ]; then
    ARGS+=(--with-web-search)
fi
if [ -n "$BROWSECOMP_TOP_P" ]; then
    ARGS+=(--top-p "$BROWSECOMP_TOP_P")
fi
if [ "$BROWSECOMP_RESUME" = "1" ]; then
    ARGS+=(--resume)
fi
if [ "$BROWSECOMP_SAVE_PRIVATE" = "1" ]; then
    ARGS+=(--save-private)
fi
if [ "$CHECK_ONLY" = "1" ]; then
    ARGS+=(--check-only)
fi
if [ -n "${BROWSECOMP_SCORER_MODEL:-}" ]; then
    ARGS+=(--scorer-model "$BROWSECOMP_SCORER_MODEL")
fi
if [ -n "${BROWSECOMP_SCORER_PROVIDER:-}" ]; then
    ARGS+=(--scorer-provider "$BROWSECOMP_SCORER_PROVIDER")
fi
if [ -n "${BROWSECOMP_SCORER_BASE_URL:-}" ]; then
    ARGS+=(--scorer-base-url "$BROWSECOMP_SCORER_BASE_URL")
fi
if [ -n "${BROWSECOMP_SCORER_API_KEY:-}" ]; then
    ARGS+=(--scorer-api-key "$BROWSECOMP_SCORER_API_KEY")
fi
if [ -n "$BROWSECOMP_SEARCH_CACHE" ]; then
    ARGS+=(--search-cache "$BROWSECOMP_SEARCH_CACHE")
fi
if [ -n "${BROWSECOMP_EXTRA_ARGS:-}" ]; then
    # shellcheck disable=SC2206
    EXTRA_ARGS=($BROWSECOMP_EXTRA_ARGS)
    ARGS+=("${EXTRA_ARGS[@]}")
fi

echo "=========================================="
echo "  BrowseComp Evaluation"
echo "  Python:       $PYTHON"
echo "  Model:        ${BROWSECOMP_MODEL:-<unset>}"
echo "  Provider:     $BROWSECOMP_PROVIDER"
echo "  With browse:  $BROWSECOMP_WITH_BROWSING"
echo "  Limit:        $BROWSECOMP_LIMIT"
echo "  Agent turns:  $BROWSECOMP_AGENT_MAX_TURNS"
echo "  Search:       $BROWSECOMP_SEARCH_PROVIDER"
echo "  Search max:   $BROWSECOMP_MAX_SEARCH_CALLS"
echo "  Search cache: ${BROWSECOMP_SEARCH_CACHE:-<disabled>}"
echo "  Output:       $OUTPUT_DIR"
echo "=========================================="

"$PYTHON" "${ARGS[@]}" 2>&1 | tee "$OUTPUT_DIR/browsecomp.log"

echo "=========================================="
echo "  BrowseComp complete"
echo "  Summary: $OUTPUT_DIR/browsecomp_summary.json"
echo "  Log:     $OUTPUT_DIR/browsecomp.log"
echo "=========================================="
