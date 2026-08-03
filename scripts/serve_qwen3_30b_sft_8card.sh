#!/usr/bin/env bash
# Serve Qwen3-30B-A3B SFT on 8 Ascend cards as 4 independent TP=2 vLLM
# backends behind one OpenAI-compatible round-robin endpoint.
#
# Usage on the remote serving node:
#   bash scripts/serve_qwen3_30b_sft_8card.sh
#   MODEL_PATH=/path/to/hf FRONTEND_PORT=30141 bash scripts/serve_qwen3_30b_sft_8card.sh
set -euo pipefail

SHAREDATA="${SHAREDATA:-/path/to/workspace}"
WORKSPACE="${WORKSPACE:-$SHAREDATA/workspace/KTAscendRL}"
CONDA_BASE="${CONDA_BASE:-$SHAREDATA/miniforge3}"
CONDA_ENV="${CONDA_ENV:-$CONDA_BASE/envs/verl-rl-train}"
PYTHON="${PYTHON:-$CONDA_ENV/bin/python}"
LOG_DIR="${LOG_DIR:-$WORKSPACE/logs}"

FRONTEND_HOST="${FRONTEND_HOST:-0.0.0.0}"
FRONTEND_PORT="${FRONTEND_PORT:-30141}"
BACKEND_HOST="${BACKEND_HOST:-127.0.0.1}"
BACKEND_BASE_PORT="${BACKEND_BASE_PORT:-30151}"
DEVICE_GROUPS="${DEVICE_GROUPS:-0,1;2,3;4,5;6,7}"
SERVE_PROFILE="${SERVE_PROFILE:-long}"
TENSOR_PARALLEL_SIZE="${TENSOR_PARALLEL_SIZE:-2}"
SERVED_MODEL_NAME="${SERVED_MODEL_NAME:-qwen3-30b-a3b-sft}"
ENABLE_AUTO_TOOL_CHOICE="${ENABLE_AUTO_TOOL_CHOICE:-1}"
TOOL_CALL_PARSER="${TOOL_CALL_PARSER:-hermes}"
TOOL_CHAT_TEMPLATE="${TOOL_CHAT_TEMPLATE:-}"
HEALTH_TIMEOUT_SECONDS="${HEALTH_TIMEOUT_SECONDS:-1200}"
PROXY_TIMEOUT_SECONDS="${PROXY_TIMEOUT_SECONDS:-1800}"
CHECK_ONLY="${CHECK_ONLY:-0}"
# Stagger backend launches by this many seconds to avoid ACL-graph launcher.cxx
# compile race that segfaults the system C++ compiler when many vLLM workers
# call it simultaneously. 0 = no stagger (original behavior, fine for <=4 backends).
BACKEND_LAUNCH_STAGGER_SECONDS="${BACKEND_LAUNCH_STAGGER_SECONDS:-0}"
KTASCEND_PATCH_MOE_RENORM="${KTASCEND_PATCH_MOE_RENORM:-1}"

# Runtime patch for MoE renorm — only needed in the vLLM serve process
if [[ "$KTASCEND_PATCH_MOE_RENORM" == "1" ]]; then
    export KTASCEND_PATCH_MOE_RENORM
    export PYTHONPATH="$WORKSPACE/scripts/runtime_patches:${PYTHONPATH:-}"
fi

mkdir -p "$LOG_DIR"

IFS=';' read -r -a groups <<< "$DEVICE_GROUPS"
if [ "${#groups[@]}" -eq 0 ]; then
    echo "ERROR: DEVICE_GROUPS is empty" >&2
    exit 1
fi

PIDS=()
BACKENDS=()

cleanup() {
    local pid
    for pid in "${PIDS[@]:-}"; do
        kill "$pid" 2>/dev/null || true
    done
    wait 2>/dev/null || true
}
trap cleanup EXIT INT TERM

echo "=========================================="
echo "  Qwen3-30B-A3B SFT 8-card Serve"
echo "  Frontend:   http://$FRONTEND_HOST:$FRONTEND_PORT/v1"
echo "  Backends:   ${#groups[@]} x TP=$TENSOR_PARALLEL_SIZE"
echo "  Devices:    $DEVICE_GROUPS"
echo "  Profile:    $SERVE_PROFILE"
echo "  Tool call:  $ENABLE_AUTO_TOOL_CHOICE"
if [ "$ENABLE_AUTO_TOOL_CHOICE" = "1" ]; then
    echo "  Tool parser: $TOOL_CALL_PARSER"
fi
echo "  Log dir:    $LOG_DIR"
echo "=========================================="

if [ "$CHECK_ONLY" = "1" ]; then
    echo "CHECK_ONLY complete. Planned backend endpoints:"
    for idx in "${!groups[@]}"; do
        echo "  backend $idx devices=${groups[$idx]} http://$BACKEND_HOST:$((BACKEND_BASE_PORT + idx))/v1"
    done
    echo "  frontend http://$FRONTEND_HOST:$FRONTEND_PORT/v1"
    "$PYTHON" -m py_compile "$WORKSPACE/scripts/openai_round_robin_proxy.py"
    exit 0
fi

for idx in "${!groups[@]}"; do
    group="${groups[$idx]}"
    port=$((BACKEND_BASE_PORT + idx))
    backend="http://$BACKEND_HOST:$port/v1"
    log_file="$LOG_DIR/serve_${SERVED_MODEL_NAME}_backend${idx}_$(date +%Y%m%d_%H%M%S).log"
    BACKENDS+=("$backend")

    if [ "$idx" -gt 0 ] && [ "$BACKEND_LAUNCH_STAGGER_SECONDS" -gt 0 ]; then
        echo "  staggering ${BACKEND_LAUNCH_STAGGER_SECONDS}s before launching backend $idx..."
        sleep "$BACKEND_LAUNCH_STAGGER_SECONDS"
    fi
    echo "Starting backend $idx: devices=$group endpoint=$backend log=$log_file"
    (
        export ASCEND_RT_VISIBLE_DEVICES="$group"
        export HOST="$BACKEND_HOST"
        export PORT="$port"
        export SERVE_PROFILE
        export TENSOR_PARALLEL_SIZE
        export SERVED_MODEL_NAME
        export ENABLE_AUTO_TOOL_CHOICE
        export TOOL_CALL_PARSER
        export TOOL_CHAT_TEMPLATE
        export LOG_DIR
        export WAIT_HEALTH=0
        exec bash "$WORKSPACE/scripts/serve_qwen3_30b_sft.sh"
    ) >"$log_file" 2>&1 &
    PIDS+=("$!")
done

deadline=$((SECONDS + HEALTH_TIMEOUT_SECONDS))
for backend in "${BACKENDS[@]}"; do
    echo "Waiting for $backend/models ..."
    until curl -fsS "$backend/models" >/dev/null 2>&1; do
        for pid in "${PIDS[@]}"; do
            if ! kill -0 "$pid" 2>/dev/null; then
                echo "ERROR: a backend exited before health check passed. Check logs in $LOG_DIR" >&2
                exit 1
            fi
        done
        if [ "$SECONDS" -ge "$deadline" ]; then
            echo "ERROR: backend health check timed out after ${HEALTH_TIMEOUT_SECONDS}s. Check logs in $LOG_DIR" >&2
            exit 1
        fi
        sleep 5
    done
    echo "Health OK: $backend/models"
done

proxy_log="$LOG_DIR/serve_${SERVED_MODEL_NAME}_proxy_$(date +%Y%m%d_%H%M%S).log"
proxy_args=(
    "$WORKSPACE/scripts/openai_round_robin_proxy.py"
    --host "$FRONTEND_HOST"
    --port "$FRONTEND_PORT"
    --timeout "$PROXY_TIMEOUT_SECONDS"
)
for backend in "${BACKENDS[@]}"; do
    proxy_args+=(--backend "$backend")
done

echo "Starting proxy: http://$FRONTEND_HOST:$FRONTEND_PORT/v1 log=$proxy_log"
"$PYTHON" "${proxy_args[@]}" >"$proxy_log" 2>&1 &
PIDS+=("$!")

until curl -fsS "http://127.0.0.1:$FRONTEND_PORT/v1/models" >/dev/null 2>&1; do
    if ! kill -0 "${PIDS[-1]}" 2>/dev/null; then
        echo "ERROR: proxy exited before health check passed. See $proxy_log" >&2
        exit 1
    fi
    sleep 2
done

echo "Frontend health OK: http://127.0.0.1:$FRONTEND_PORT/v1/models"
echo "Use TARGET_OPENAI_BASE_URL=http://<serve-host>:$FRONTEND_PORT/v1 for eval."
wait
