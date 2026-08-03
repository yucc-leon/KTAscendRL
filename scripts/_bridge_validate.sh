#!/usr/bin/env bash
# Bridge-validation pod: serve POPE step60 on 2 NPU (1 backend TP2) + SandboxFusion,
# then run bridge_validate.py (baseline vs bridge-prefix, sandbox-verified) on the
# 30 dead-hard training problems in data/pope/bridge_validation_set.jsonl.
set -uo pipefail
WS=/path/to/KTAscendRL
cd "$WS"
CONDA_BASE=/path/to/workspace/miniforge3
LOG_DIR="$WS/logs"; mkdir -p "$LOG_DIR"
MODEL_PATH="$WS/checkpoints/cr8b-rl-pope-step200-0618/global_step_60/actor/huggingface"
SANDBOX_URL="http://127.0.0.1:8080/run_code"
PING="http://127.0.0.1:8080/v1/ping"

cleanup(){ [ -n "${SBX:-}" ] && kill "$SBX" 2>/dev/null; [ -n "${SRV:-}" ] && kill -- -"$SRV" 2>/dev/null; }
trap cleanup EXIT INT TERM

echo "$(date '+%T') starting SandboxFusion..."
( cd "$WS/SandboxFusion" && "$CONDA_BASE/envs/sandbox/bin/python" -m uvicorn sandbox.server.server:app \
    --host 0.0.0.0 --port 8080 --log-level warning ) > "$LOG_DIR/bridge_sandbox.log" 2>&1 &
SBX=$!
for i in $(seq 1 40); do curl -s "$PING" 2>/dev/null | grep -q pong && { echo "sandbox ready"; break; }; sleep 2;
  [ "$i" -eq 40 ] && { echo "ERR sandbox not ready"; tail -40 "$LOG_DIR/bridge_sandbox.log"; exit 1; }; done

echo "$(date '+%T') starting 2-NPU serve (TP2, 1 backend)..."
( MODEL_PATH="$MODEL_PATH" SERVED_MODEL_NAME="bridge-val" \
  FRONTEND_PORT=30141 BACKEND_BASE_PORT=30151 \
  DEVICE_GROUPS="0,1" TENSOR_PARALLEL_SIZE=2 SERVE_PROFILE=long \
  MAX_MODEL_LEN=28672 HEALTH_TIMEOUT_SECONDS=1800 LOG_DIR="$LOG_DIR" \
  setsid bash "$WS/scripts/serve_qwen3_30b_sft_8card.sh" ) > "$LOG_DIR/bridge_serve.log" 2>&1 &
SRV=$!
echo "$(date '+%T') waiting for serve health..."
deadline=$((SECONDS+1800))
until curl -fsS "http://127.0.0.1:30141/v1/models" >/dev/null 2>&1; do
  kill -0 "$SRV" 2>/dev/null || { echo "ERR serve died"; tail -60 "$LOG_DIR/bridge_serve.log"; exit 1; }
  [ "$SECONDS" -gt "$deadline" ] && { echo "ERR serve health timeout"; exit 1; }
  sleep 10
done
echo "$(date '+%T') serve healthy. running bridge validation..."

env -u http_proxy -u https_proxy -u ALL_PROXY -u all_proxy no_proxy=127.0.0.1,localhost \
  "$CONDA_BASE/envs/verl-megatron/bin/python" "$WS/scripts/bridge_validate.py" \
  --endpoint http://127.0.0.1:30141/v1 --model bridge-val \
  --sandbox-url "$SANDBOX_URL" --n 30 \
  2>&1 | tee "$LOG_DIR/bridge_validate.log"
echo "BRIDGE_VALIDATE_DONE"
