#!/usr/bin/env bash
# Co-located BrowseComp-Plus eval: serve target model on NPU (vLLM, tool-calling on),
# wait for /v1/models, then run the in-house BCP agent eval (dense retriever + gpt-4.1 judge)
# against the local endpoint. Everything runs on one tp NPU node.
set -uo pipefail

WS=/path/to/KTAscendRL
cd "$WS"

# ---- tunables (overridable via env) ----
MODEL_PATH="${MODEL_PATH:-/path/to/workspace/workspace/SearchAgentTraining/checkpoints/saz_3b_allfix_2n/global_step_250/actor/huggingface}"
SERVED_MODEL_NAME="${SERVED_MODEL_NAME:-saz-3b-step250}"
PORT="${PORT:-30191}"
TENSOR_PARALLEL_SIZE="${TENSOR_PARALLEL_SIZE:-2}"
LIMIT="${LIMIT:-40}"
SEED="${SEED:-20260527}"
OUTPUT_DIR="${OUTPUT_DIR:-$WS/eval_results/bcp_saz3b_step250_$(date +%Y%m%d)}"
JUDGE_BASE_URL="${JUDGE_BASE_URL:-http://127.0.0.1:30131/v1}"
JUDGE_MODEL="${JUDGE_MODEL:-gpt-4.1}"
JUDGE_KEY_FILE="${JUDGE_KEY_FILE:-$WS/eval_results/.secrets/judge_api_key}"
DENSE_MODEL="${DENSE_MODEL:-$WS/external/BrowseComp-Plus/indexes/qwen3-embedding-0.6b-model}"

EVAL_PY="$WS/external/BrowseComp-Plus/.venv/bin/python"
SGLANG_SP=/path/to/workspace/envs/sglang_npu2/lib/python3.11/site-packages

# isolate caches under a writable home for this job
export HOME="$WS/.cache/bcp_job_home"
export XDG_CACHE_HOME="$HOME/.cache"
mkdir -p "$XDG_CACHE_HOME" "$OUTPUT_DIR"
export no_proxy="127.0.0.1,localhost,0.0.0.0,::1"; export NO_PROXY="$no_proxy"

echo "==================== BCP co-located eval ===================="
echo "  model:        $MODEL_PATH"
echo "  served name:  $SERVED_MODEL_NAME"
echo "  endpoint:     http://127.0.0.1:$PORT/v1"
echo "  TP:           $TENSOR_PARALLEL_SIZE"
echo "  limit:        $LIMIT (seed $SEED)"
echo "  output:       $OUTPUT_DIR"
echo "  judge:        $JUDGE_MODEL @ $JUDGE_BASE_URL"
echo "============================================================="

# ---- 1. serve vLLM in background (tool calling on) ----
SERVE_LOG="$OUTPUT_DIR/serve.log"
echo "[serve] launching vLLM, log -> $SERVE_LOG"
MODEL_PATH="$MODEL_PATH" \
SERVED_MODEL_NAME="$SERVED_MODEL_NAME" \
PORT="$PORT" \
TENSOR_PARALLEL_SIZE="$TENSOR_PARALLEL_SIZE" \
SERVE_PROFILE="${SERVE_PROFILE:-long}" \
MAX_MODEL_LEN="${MAX_MODEL_LEN:-16384}" \
MAX_NUM_SEQS="${MAX_NUM_SEQS:-16}" \
MAX_NUM_BATCHED_TOKENS="${MAX_NUM_BATCHED_TOKENS:-16384}" \
GPU_MEMORY_UTILIZATION="${GPU_MEMORY_UTILIZATION:-0.85}" \
ENABLE_AUTO_TOOL_CHOICE=1 \
TOOL_CALL_PARSER=hermes \
WAIT_HEALTH=0 \
setsid bash "$WS/scripts/serve_qwen3_30b_sft.sh" > "$SERVE_LOG" 2>&1 &
SERVE_WRAP_PID=$!

cleanup() {
  echo "[cleanup] stopping serve process group"
  pkill -f "vllm.entrypoints.openai.api_server.*--port $PORT" 2>/dev/null || true
  kill -- -"$SERVE_WRAP_PID" 2>/dev/null || true
}
trap cleanup EXIT

# ---- 2. wait for /v1/models ----
echo "[serve] waiting for health (up to 1800s)..."
deadline=$((SECONDS + 1800))
until curl -fsS --noproxy '*' "http://127.0.0.1:$PORT/v1/models" >/dev/null 2>&1; do
  if [ "$SECONDS" -ge "$deadline" ]; then
    echo "ERROR: serve health timeout. Tail of serve log:" >&2
    tail -n 60 "$SERVE_LOG" >&2
    exit 1
  fi
  sleep 10
done
echo "[serve] HEALTHY: http://127.0.0.1:$PORT/v1/models"

# ---- 3. judge reachability from this node ----
JUDGE_KEY="$(cat "$JUDGE_KEY_FILE")"
JUDGE_HOST="$(echo "$JUDGE_BASE_URL" | sed -E 's#^https?://([^/:]+).*#\1#')"
JUDGE_OK=1
JUDGE_DIRECT=0
# Probe with ambient proxy first (openai SDK default); if that fails, probe direct.
if curl -fsS --max-time 25 "$JUDGE_BASE_URL/models" \
     -H "Authorization: Bearer $JUDGE_KEY" -o /dev/null; then
  echo "[judge] reachable via ambient proxy -> inline judging ON"
elif curl -fsS --noproxy '*' --max-time 25 "$JUDGE_BASE_URL/models" \
     -H "Authorization: Bearer $JUDGE_KEY" -o /dev/null; then
  echo "[judge] reachable DIRECT (no proxy) -> inline judging ON, bypass proxy for judge host"
  JUDGE_DIRECT=1
else
  echo "[judge] NOT reachable from cluster node -> will --skip-judge (judge later from dev box)"
  JUDGE_OK=0
fi

# ---- 4. run eval ----
EVAL_ARGS=(
  "$WS/scripts/eval_browsecomp_plus_local.py"
  --bcp-dir "$WS/external/BrowseComp-Plus"
  --model "$SERVED_MODEL_NAME"
  --base-url "http://127.0.0.1:$PORT/v1"
  --output-dir "$OUTPUT_DIR"
  --limit "$LIMIT"
  --seed "$SEED"
  --get-document
  --k 5
  --max-iterations 6
  --retriever dense
  --dense-index-glob "$WS/external/BrowseComp-Plus/indexes/qwen3-embedding-0.6b/corpus.shard*.pkl"
  --dense-model-name "$DENSE_MODEL"
  --dense-normalize
  --dense-normalize-corpus
  --dense-local-files-only
  --dense-device cpu
  --dense-torch-dtype float32
  --request-timeout 300
  --judge-timeout 90
)
if [ "$JUDGE_OK" = "1" ]; then
  EVAL_ARGS+=(--judge-base-url "$JUDGE_BASE_URL" --judge-model "$JUDGE_MODEL" --judge-api-key "$JUDGE_KEY")
else
  EVAL_ARGS+=(--skip-judge)
fi

EVAL_NO_PROXY="$no_proxy"
if [ "$JUDGE_DIRECT" = "1" ]; then
  EVAL_NO_PROXY="$no_proxy,$JUDGE_HOST"
fi

echo "[eval] starting BCP agent eval..."
cd "$WS/scripts"
HF_HUB_OFFLINE=1 \
HF_ENDPOINT=https://huggingface.co \
PYTHONPATH="$SGLANG_SP" \
no_proxy="$EVAL_NO_PROXY" NO_PROXY="$EVAL_NO_PROXY" \
"$EVAL_PY" "${EVAL_ARGS[@]}"
EVAL_RC=$?

echo "[eval] finished rc=$EVAL_RC"
echo "[summary]"; cat "$OUTPUT_DIR/summary.json" 2>/dev/null || true
exit $EVAL_RC
