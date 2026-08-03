#!/usr/bin/env bash
# NPU pool-expansion: serve POPE step60 on 4 NPU + SandboxFusion, then label which
# untapped code_rl problems are HARD for step60 (0/K pass gold tests). Expands the
# hard seed pool. Run as a --gpu 2 (4 NPU) pod.
set -uo pipefail
WS=/path/to/KTAscendRL; cd "$WS"
CONDA_BASE=/path/to/workspace/miniforge3; LOG_DIR="$WS/logs"; mkdir -p "$LOG_DIR"
MODEL_PATH="$WS/checkpoints/cr8b-rl-pope-step200-0618/global_step_60/actor/huggingface"

cleanup(){ [ -n "${SBX:-}" ] && kill "$SBX" 2>/dev/null; [ -n "${SRV:-}" ] && kill -- -"$SRV" 2>/dev/null; }
trap cleanup EXIT INT TERM

echo "$(date '+%T') start sandbox..."
( cd "$WS/SandboxFusion" && "$CONDA_BASE/envs/sandbox/bin/python" -m uvicorn sandbox.server.server:app \
    --host 0.0.0.0 --port 8080 --log-level warning ) > "$LOG_DIR/labelhard_sandbox.log" 2>&1 &
SBX=$!
for i in $(seq 1 40); do curl -s http://127.0.0.1:8080/v1/ping 2>/dev/null | grep -q pong && { echo sandbox ok; break; }; sleep 2;
  [ "$i" -eq 40 ] && { echo "ERR sandbox"; tail -30 "$LOG_DIR/labelhard_sandbox.log"; exit 1; }; done

echo "$(date '+%T') serve step60 on 4 NPU (TP2x2)..."
( MODEL_PATH="$MODEL_PATH" SERVED_MODEL_NAME="step60" FRONTEND_PORT=30141 BACKEND_BASE_PORT=30151 \
  DEVICE_GROUPS="0,1;2,3" TENSOR_PARALLEL_SIZE=2 SERVE_PROFILE=long MAX_MODEL_LEN=20480 \
  HEALTH_TIMEOUT_SECONDS=1800 LOG_DIR="$LOG_DIR" \
  setsid bash "$WS/scripts/serve_qwen3_30b_sft_8card.sh" ) > "$LOG_DIR/labelhard_serve.log" 2>&1 &
SRV=$!
deadline=$((SECONDS+1800))
until curl -fsS "http://127.0.0.1:30141/v1/models" >/dev/null 2>&1; do
  kill -0 "$SRV" 2>/dev/null || { echo "ERR serve died"; tail -60 "$LOG_DIR/labelhard_serve.log"; exit 1; }
  [ "$SECONDS" -gt "$deadline" ] && { echo "ERR serve timeout"; exit 1; }; sleep 10
done
echo "$(date '+%T') serve healthy. labeling..."
env -u http_proxy -u https_proxy -u ALL_PROXY -u all_proxy no_proxy=127.0.0.1,localhost \
  EP="http://127.0.0.1:30141/v1" MODEL=step60 K="${K:-4}" WORKERS="${WORKERS:-32}" N="${N:-5000}" \
  "$CONDA_BASE/envs/verl-megatron/bin/python" "$WS/scripts/label_hard.py" 2>&1 | tee "$LOG_DIR/label_hard.log"
echo "LABEL_HARD_DONE"
