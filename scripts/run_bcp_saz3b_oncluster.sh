#!/usr/bin/env bash
# =============================================================================
# BrowseComp-Plus (BCP) first baseline eval of P0-A SAZ-3B, on-cluster.
#
# ONE tp job, two co-located processes:
#   1. vLLM serve of the 3B HF checkpoint (tool calling ON, hermes parser)
#   2. eval_browsecomp_plus_local.py against http://127.0.0.1:$PORT/v1
#      with the BCP dense retriever (Qwen3-Embedding-0.6B, CPU, in-process).
#
# Judging is SKIPPED on-cluster (cluster egress to the external judge is
# unknown / cluster nodes usually have no internet). Run records are saved;
# a 2nd pass judges them from the dev box. We still PROBE judge reachability
# here and print the result so a future single-pass is possible.
# =============================================================================
set -euo pipefail

WORKSPACE="${WORKSPACE:-/path/to/KTAscendRL}"
BCP_DIR="$WORKSPACE/external/BrowseComp-Plus"
EVAL_PY="$BCP_DIR/.venv/bin/python"
TORCH_SITE_PACKAGES="/path/to/workspace/envs/sglang_npu2/lib/python3.11/site-packages"

MODEL_PATH="${MODEL_PATH:-/path/to/workspace/workspace/SearchAgentTraining/checkpoints/saz_3b_allfix_2n/global_step_250/actor/huggingface}"
SERVED_MODEL_NAME="${SERVED_MODEL_NAME:-saz-3b-step250}"
SERVE_PORT="${SERVE_PORT:-30141}"
TENSOR_PARALLEL_SIZE="${TENSOR_PARALLEL_SIZE:-1}"
SERVE_DEVICES="${SERVE_DEVICES:-0}"
SERVE_PROFILE="${SERVE_PROFILE:-short}"     # short = max_model_len 8192

LIMIT="${LIMIT:-40}"
SEED="${SEED:-20260527}"
MAX_ITERATIONS="${MAX_ITERATIONS:-6}"
TOPK="${TOPK:-5}"

# dense retriever (BCP's own corpus)
DENSE_INDEX_GLOB="${DENSE_INDEX_GLOB:-$BCP_DIR/indexes/qwen3-embedding-0.6b/corpus.shard*.pkl}"
DENSE_MODEL_NAME="${DENSE_MODEL_NAME:-Qwen/Qwen3-Embedding-0.6B}"

# judge (probe only here; real judging happens in 2nd pass on dev box)
JUDGE_BASE_URL="${JUDGE_BASE_URL:-http://127.0.0.1:30131/v1}"
JUDGE_MODEL="${JUDGE_MODEL:-gpt-4.1}"
JUDGE_KEY_FILE="${JUDGE_KEY_FILE:-}"

STAMP="$(date +%Y%m%d_%H%M%S)"
LOG_DIR="$WORKSPACE/logs"
mkdir -p "$LOG_DIR"
SERVE_LOG="$LOG_DIR/bcp_serve_${SERVED_MODEL_NAME}_${STAMP}.log"
OUT_DIR="${OUT_DIR:-$WORKSPACE/eval_results/bcp_saz3b_step250_$(date +%Y%m%d)}"
mkdir -p "$OUT_DIR"

export HF_HOME="${HF_HOME:-$WORKSPACE/.cache/huggingface}"

SERVE_PID=""
cleanup() {
    echo ">>> cleanup: stopping serve($SERVE_PID)"
    [ -n "$SERVE_PID" ] && kill "$SERVE_PID" 2>/dev/null || true
    [ -n "$SERVE_PID" ] && pkill -P "$SERVE_PID" 2>/dev/null || true
}
trap cleanup EXIT

echo "============================================================"
echo "  BCP first baseline: $SERVED_MODEL_NAME"
echo "  Model:     $MODEL_PATH"
echo "  Serve:     port $SERVE_PORT  TP=$TENSOR_PARALLEL_SIZE  devices=$SERVE_DEVICES  profile=$SERVE_PROFILE"
echo "  Retriever: dense Qwen3-Embedding-0.6B (CPU, in-process)  k=$TOPK"
echo "  Eval:      limit=$LIMIT seed=$SEED max_iter=$MAX_ITERATIONS  (judging SKIPPED on-cluster)"
echo "  HF_HOME:   $HF_HOME"
echo "  Output:    $OUT_DIR"
echo "============================================================"

# ---- 0. probe judge reachability from this cluster node ---------------------
echo ">>> [0] probing judge reachability from cluster node ..."
JUDGE_REACH="UNKNOWN"
if [ -n "$JUDGE_KEY_FILE" ] && [ -f "$JUDGE_KEY_FILE" ]; then
    if curl -sS --noproxy '*' --max-time 20 \
            -H "Authorization: Bearer $(cat "$JUDGE_KEY_FILE")" \
            "$JUDGE_BASE_URL/models" 2>/dev/null | grep -q '"gpt-4.1"'; then
        JUDGE_REACH="REACHABLE"
    else
        JUDGE_REACH="UNREACHABLE"
    fi
fi
echo "    JUDGE_REACHABILITY_FROM_CLUSTER=$JUDGE_REACH"

# ---- 1. vLLM serve ----------------------------------------------------------
echo ">>> [1] launching vLLM serve (tool calling ON, hermes) ..."
ASCEND_RT_VISIBLE_DEVICES="$SERVE_DEVICES" \
MODEL_PATH="$MODEL_PATH" \
SERVED_MODEL_NAME="$SERVED_MODEL_NAME" \
PORT="$SERVE_PORT" \
TENSOR_PARALLEL_SIZE="$TENSOR_PARALLEL_SIZE" \
SERVE_PROFILE="$SERVE_PROFILE" \
ENABLE_AUTO_TOOL_CHOICE=1 \
TOOL_CALL_PARSER=hermes \
WAIT_HEALTH=0 \
bash "$WORKSPACE/scripts/serve_qwen3_30b_sft.sh" > "$SERVE_LOG" 2>&1 &
SERVE_PID=$!
echo "    serve pid=$SERVE_PID  log=$SERVE_LOG"

echo ">>> waiting for vLLM /v1/models ..."
for i in $(seq 1 120); do   # up to 20 min
    if curl -fsS --max-time 5 "http://127.0.0.1:${SERVE_PORT}/v1/models" >/dev/null 2>&1; then
        echo "    serve READY (after ~$((i*10))s)"; break
    fi
    if ! kill -0 "$SERVE_PID" 2>/dev/null; then
        echo "ERROR: serve died. tail:"; tail -60 "$SERVE_LOG"; exit 1
    fi
    sleep 10
    [ "$i" = 120 ] && { echo "ERROR: serve health timeout"; tail -60 "$SERVE_LOG"; exit 1; }
done

# ---- 2. eval client (skip-judge) -------------------------------------------
echo ">>> [2] running BCP eval (dense retriever, skip-judge) ..."
export PYTHONPATH="$TORCH_SITE_PACKAGES${PYTHONPATH:+:$PYTHONPATH}"
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
export TRANSFORMERS_OFFLINE="${TRANSFORMERS_OFFLINE:-1}"
"$EVAL_PY" "$WORKSPACE/scripts/eval_browsecomp_plus_local.py" \
    --bcp-dir "$BCP_DIR" \
    --model "$SERVED_MODEL_NAME" \
    --base-url "http://127.0.0.1:${SERVE_PORT}/v1" \
    --output-dir "$OUT_DIR" \
    --limit "$LIMIT" \
    --seed "$SEED" \
    --max-iterations "$MAX_ITERATIONS" \
    --k "$TOPK" \
    --get-document \
    --retriever dense \
    --dense-index-glob "$DENSE_INDEX_GLOB" \
    --dense-model-name "$DENSE_MODEL_NAME" \
    --dense-normalize \
    --dense-normalize-corpus \
    --dense-local-files-only \
    --dense-device cpu \
    --dense-torch-dtype float32 \
    --skip-judge

echo "============================================================"
echo "  DONE (on-cluster, judging skipped)."
echo "  Run records: $OUT_DIR/runs"
echo "  JUDGE_REACHABILITY_FROM_CLUSTER=$JUDGE_REACH"
echo "  Next: 2nd-pass judge run-records from dev box -> accuracy."
echo "============================================================"
