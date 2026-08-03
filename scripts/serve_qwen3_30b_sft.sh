#!/usr/bin/env bash
# Serve the Qwen3-30B-A3B SFT checkpoint through a vLLM OpenAI-compatible API.
#
# Default MODEL_ROOT is the Megatron checkpoint directory. The script resolves
# the latest exported Hugging Face directory beside it, for example:
#   /sharedata/sy/code/rl/model/Qwen3-30B-A3B-Base-sft-new-full-iter_0011000-hf
#
# Usage on the remote serving node:
#   bash scripts/serve_qwen3_30b_sft.sh
#   SERVE_PROFILE=short PORT=30141 bash scripts/serve_qwen3_30b_sft.sh
#   ASCEND_RT_VISIBLE_DEVICES=0,1 PORT=30141 bash scripts/serve_qwen3_30b_sft.sh
set -euo pipefail

SHAREDATA="${SHAREDATA:-/path/to/workspace}"
WORKSPACE="${WORKSPACE:-$SHAREDATA/workspace/KTAscendRL}"
CONDA_BASE="${CONDA_BASE:-$SHAREDATA/miniforge3}"
CONDA_ENV="${CONDA_ENV:-$CONDA_BASE/envs/verl-rl-train}"
PYTHON="${PYTHON:-$CONDA_ENV/bin/python}"

MODEL_ROOT="${MODEL_ROOT:-/sharedata/sy/code/rl/model/Qwen3-30B-A3B-Base-sft-new-full}"
SERVED_MODEL_NAME="${SERVED_MODEL_NAME:-qwen3-30b-a3b-sft}"
HOST="${HOST:-0.0.0.0}"
PORT="${PORT:-30141}"
SERVE_PROFILE="${SERVE_PROFILE:-long}"
TENSOR_PARALLEL_SIZE="${TENSOR_PARALLEL_SIZE:-2}"
DTYPE="${DTYPE:-bfloat16}"
TRUST_REMOTE_CODE="${TRUST_REMOTE_CODE:-1}"
ENABLE_AUTO_TOOL_CHOICE="${ENABLE_AUTO_TOOL_CHOICE:-1}"
TOOL_CALL_PARSER="${TOOL_CALL_PARSER:-hermes}"
TOOL_CHAT_TEMPLATE="${TOOL_CHAT_TEMPLATE:-}"
LOG_DIR="${LOG_DIR:-$WORKSPACE/logs}"
CHECK_ONLY="${CHECK_ONLY:-0}"
WAIT_HEALTH="${WAIT_HEALTH:-1}"
HEALTH_TIMEOUT_SECONDS="${HEALTH_TIMEOUT_SECONDS:-900}"

case "$SERVE_PROFILE" in
    short)
        MAX_MODEL_LEN="${MAX_MODEL_LEN:-8192}"
        MAX_NUM_SEQS="${MAX_NUM_SEQS:-128}"
        MAX_NUM_BATCHED_TOKENS="${MAX_NUM_BATCHED_TOKENS:-8192}"
        GPU_MEMORY_UTILIZATION="${GPU_MEMORY_UTILIZATION:-0.90}"
        ;;
    long)
        MAX_MODEL_LEN="${MAX_MODEL_LEN:-32768}"
        MAX_NUM_SEQS="${MAX_NUM_SEQS:-64}"
        MAX_NUM_BATCHED_TOKENS="${MAX_NUM_BATCHED_TOKENS:-32768}"
        GPU_MEMORY_UTILIZATION="${GPU_MEMORY_UTILIZATION:-0.92}"
        ;;
    *)
        echo "ERROR: SERVE_PROFILE must be short or long, got: $SERVE_PROFILE" >&2
        exit 1
        ;;
esac

resolve_hf_model_path() {
    if [ -n "${MODEL_PATH:-}" ]; then
        echo "$MODEL_PATH"
        return
    fi

    if [ -f "$MODEL_ROOT/config.json" ]; then
        echo "$MODEL_ROOT"
        return
    fi

    local iter hf_path
    if [ -f "$MODEL_ROOT/latest_checkpointed_iteration.txt" ]; then
        iter="$(tr -d '[:space:]' < "$MODEL_ROOT/latest_checkpointed_iteration.txt")"
        hf_path="${MODEL_ROOT}-iter_$(printf '%07d' "$iter")-hf"
        if [ -f "$hf_path/config.json" ]; then
            echo "$hf_path"
            return
        fi
    fi

    hf_path="$(find "$(dirname "$MODEL_ROOT")" -maxdepth 1 -type d -name "$(basename "$MODEL_ROOT")-iter_*-hf" | sort | tail -n 1)"
    if [ -n "$hf_path" ] && [ -f "$hf_path/config.json" ]; then
        echo "$hf_path"
        return
    fi

    echo "ERROR: could not resolve a Hugging Face model directory from MODEL_ROOT=$MODEL_ROOT" >&2
    echo "Set MODEL_PATH=/path/to/exported-hf-dir, or export the Megatron checkpoint to HF first." >&2
    exit 1
}

MODEL_PATH="$(resolve_hf_model_path)"
mkdir -p "$LOG_DIR"

set +u
source /usr/local/Ascend/ascend-toolkit/set_env.sh 2>/dev/null || \
    source /usr/local/Ascend/ascend-toolkit/latest/bin/setenv.bash 2>/dev/null || true
source /usr/local/Ascend/nnal/atb/set_env.sh 2>/dev/null || true
set -u

export PATH="$CONDA_ENV/bin:$CONDA_BASE/bin:$PATH"
export PYTHONNOUSERSITE="${PYTHONNOUSERSITE:-1}"
export PYTHONPATH="$WORKSPACE/verl:${PYTHONPATH:-}"
export VLLM_ATTENTION_BACKEND="${VLLM_ATTENTION_BACKEND:-XFORMERS}"
export VLLM_ASCEND_ENABLE_NZ="${VLLM_ASCEND_ENABLE_NZ:-0}"
export VLLM_WORKER_MULTIPROC_METHOD="${VLLM_WORKER_MULTIPROC_METHOD:-spawn}"
export PYTORCH_NPU_ALLOC_CONF="${PYTORCH_NPU_ALLOC_CONF:-expandable_segments:True}"
export TOKENIZERS_PARALLELISM="${TOKENIZERS_PARALLELISM:-false}"
export STREAMS_PER_DEVICE="${STREAMS_PER_DEVICE:-32}"
export HCCL_BUFFSIZE="${HCCL_BUFFSIZE:-1536}"
export HCCL_OP_EXPANSION_MODE="${HCCL_OP_EXPANSION_MODE:-AIV}"
export HF_HOME="${HF_HOME:-$WORKSPACE/.cache/huggingface}"
export no_proxy="${no_proxy:-127.0.0.1,localhost,0.0.0.0,::1}"
export NO_PROXY="${NO_PROXY:-$no_proxy}"

if [ ! -x "$PYTHON" ]; then
    echo "ERROR: Python not found or not executable: $PYTHON" >&2
    exit 1
fi
if [ ! -f "$MODEL_PATH/config.json" ]; then
    echo "ERROR: MODEL_PATH is not an exported Hugging Face model directory: $MODEL_PATH" >&2
    exit 1
fi

echo "=========================================="
echo "  Qwen3-30B-A3B SFT vLLM Serve"
echo "  Python:     $PYTHON"
echo "  Model:      $MODEL_PATH"
echo "  Name:       $SERVED_MODEL_NAME"
echo "  Endpoint:   http://$HOST:$PORT/v1"
echo "  Profile:    $SERVE_PROFILE"
echo "  TP:         $TENSOR_PARALLEL_SIZE"
echo "  Max len:    $MAX_MODEL_LEN"
echo "  Max seqs:   $MAX_NUM_SEQS"
echo "  Max batch:  $MAX_NUM_BATCHED_TOKENS"
echo "  Mem util:   $GPU_MEMORY_UTILIZATION"
echo "  Tool call:  $ENABLE_AUTO_TOOL_CHOICE"
if [ "$ENABLE_AUTO_TOOL_CHOICE" = "1" ]; then
    echo "  Tool parser: $TOOL_CALL_PARSER"
fi
echo "  Log dir:    $LOG_DIR"
echo "=========================================="

"$PYTHON" - <<'PY'
import importlib
for name in ("torch", "torch_npu", "vllm", "vllm_ascend"):
    mod = importlib.import_module(name)
    print(f"{name}: {getattr(mod, '__version__', 'unknown')}")
PY

if [ "$CHECK_ONLY" = "1" ]; then
    echo "CHECK_ONLY complete. No server was started."
    exit 0
fi

RUN_ARGS=(
    -m vllm.entrypoints.openai.api_server
    --model "$MODEL_PATH"
    --served-model-name "$SERVED_MODEL_NAME"
    --host "$HOST"
    --port "$PORT"
    --tensor-parallel-size "$TENSOR_PARALLEL_SIZE"
    --dtype "$DTYPE"
    --max-model-len "$MAX_MODEL_LEN"
    --max-num-seqs "$MAX_NUM_SEQS"
    --max-num-batched-tokens "$MAX_NUM_BATCHED_TOKENS"
    --gpu-memory-utilization "$GPU_MEMORY_UTILIZATION"
)

if [ "$TRUST_REMOTE_CODE" = "1" ]; then
    RUN_ARGS+=(--trust-remote-code)
fi
if [ "$ENABLE_AUTO_TOOL_CHOICE" = "1" ]; then
    RUN_ARGS+=(--enable-auto-tool-choice --tool-call-parser "$TOOL_CALL_PARSER")
    if [ -n "$TOOL_CHAT_TEMPLATE" ]; then
        RUN_ARGS+=(--chat-template "$TOOL_CHAT_TEMPLATE")
    fi
fi
if [ -n "${VLLM_EXTRA_ARGS:-}" ]; then
    # shellcheck disable=SC2206
    EXTRA_ARGS=($VLLM_EXTRA_ARGS)
    RUN_ARGS+=("${EXTRA_ARGS[@]}")
fi

LOG_FILE="$LOG_DIR/serve_${SERVED_MODEL_NAME}_${HOST}_${PORT}_$(date +%Y%m%d_%H%M%S).log"
if [ "$WAIT_HEALTH" = "1" ]; then
    "$PYTHON" "${RUN_ARGS[@]}" 2>&1 | tee "$LOG_FILE" &
    SERVER_PID=$!
    echo "Server PID: $SERVER_PID"
    echo "Log: $LOG_FILE"

    deadline=$((SECONDS + HEALTH_TIMEOUT_SECONDS))
    until curl -fsS "http://127.0.0.1:$PORT/v1/models" >/dev/null 2>&1; do
        if ! kill -0 "$SERVER_PID" 2>/dev/null; then
            echo "ERROR: server exited before health check passed. See $LOG_FILE" >&2
            wait "$SERVER_PID"
            exit 1
        fi
        if [ "$SECONDS" -ge "$deadline" ]; then
            echo "ERROR: server health check timed out after ${HEALTH_TIMEOUT_SECONDS}s. See $LOG_FILE" >&2
            kill "$SERVER_PID" 2>/dev/null || true
            wait "$SERVER_PID" 2>/dev/null || true
            exit 1
        fi
        sleep 5
    done
    echo "Health check OK: http://127.0.0.1:$PORT/v1/models"
    wait "$SERVER_PID"
else
    echo "Log: $LOG_FILE"
    exec "$PYTHON" "${RUN_ARGS[@]}" 2>&1 | tee "$LOG_FILE"
fi
