#!/bin/bash
# On-distribution verified distillation pilot.
#   sandbox(8080) + Qwen3_5_35B_A3B teacher (4xTP2 vLLM, verl-rl-train/vllm0.17)
#   -> smoke(1 gen, printed) -> distill_codeRL_teacher.py over N_PROBLEMS problems.
set -uo pipefail
WS=/path/to/KTAscendRL
cd "$WS"
export HOME="$WS/.cache/claude_home"; export XDG_CACHE_HOME="$HOME/.cache"
export TRITON_CACHE_DIR="$HOME/.triton/cache"; export VLLM_CACHE_ROOT="$HOME/vllm"; export TORCH_HOME="$HOME/torch"
export no_proxy="127.0.0.1,localhost,0.0.0.0,::1"; export NO_PROXY="$no_proxy"
mkdir -p "$TRITON_CACHE_DIR" "$VLLM_CACHE_ROOT" "$XDG_CACHE_HOME"
source /usr/local/Ascend/ascend-toolkit/set_env.sh 2>/dev/null || true

CONDA=/path/to/workspace/miniforge3
TEACHER_DIR="${TEACHER_DIR:-/path/to/workspace/models/Qwen3_5_35B_A3B}"
MODEL_NAME="${MODEL_NAME:-teacher}"
FRONTEND_PORT="${FRONTEND_PORT:-30141}"
SANDBOX_PORT="${SANDBOX_PORT:-8080}"
N_PROBLEMS="${N_PROBLEMS:-256}"
N_SAMPLES="${N_SAMPLES:-4}"
MAX_TOKENS="${MAX_TOKENS:-16384}"
TEMPERATURE="${TEMPERATURE:-0.7}"
TOPP="${TOPP:-0.95}"
TAG="${TAG:-distill_pilot_$(date +%m%d_%H%M)}"
OUT="${OUT:-$WS/data/distill_codeRL/${TAG}.jsonl}"
STATS="${STATS:-$WS/data/distill_codeRL/${TAG}.stats.json}"
mkdir -p "$(dirname "$OUT")"

DPY="$CONDA/envs/verl-rl-train/bin/python"     # has qwen3_5 + transformers + requests
SBPY="$CONDA/envs/sandbox/bin/python"

PIDS=()
cleanup(){ for p in "${PIDS[@]:-}"; do kill "$p" 2>/dev/null || true; done; pkill -f openai_round_robin_proxy 2>/dev/null || true; pkill -f "uvicorn sandbox.server.server" 2>/dev/null || true; }
trap cleanup EXIT INT TERM

echo "===== [1/4] sandbox on :$SANDBOX_PORT ====="
( cd "$WS/SandboxFusion" && "$SBPY" -m uvicorn sandbox.server.server:app --host 0.0.0.0 --port "$SANDBOX_PORT" --log-level warning ) &
PIDS+=("$!")
for i in $(seq 1 60); do
  curl -fsS -m 3 "http://127.0.0.1:$SANDBOX_PORT/v1/ping" >/dev/null 2>&1 && { echo "sandbox OK"; break; }
  sleep 3; [ "$i" = 60 ] && { echo "ERROR sandbox not healthy"; exit 1; }
done
# functional sandbox check
curl -fsS -m 10 -X POST "http://127.0.0.1:$SANDBOX_PORT/run_code" -H 'Content-Type: application/json' \
  -d '{"code":"print(2+2)","language":"python"}' | head -c 200; echo

echo "===== [2/4] serve teacher $TEACHER_DIR (4xTP2) ====="
MODEL_PATH="$TEACHER_DIR" SERVED_MODEL_NAME="$MODEL_NAME" FRONTEND_PORT="$FRONTEND_PORT" \
  SERVE_PROFILE=long MAX_MODEL_LEN=20480 ENABLE_AUTO_TOOL_CHOICE=0 \
  KTASCEND_PATCH_MOE_RENORM="${KTASCEND_PATCH_MOE_RENORM:-0}" \
  HEALTH_TIMEOUT_SECONDS=2400 \
  bash "$WS/scripts/serve_qwen3_30b_sft_8card.sh" &
PIDS+=("$!")
echo "waiting frontend http://127.0.0.1:$FRONTEND_PORT/v1/models (up to 40min)..."
for i in $(seq 1 480); do
  curl -fsS -m 3 "http://127.0.0.1:$FRONTEND_PORT/v1/models" >/dev/null 2>&1 && { echo "teacher frontend OK"; break; }
  kill -0 "${PIDS[-1]}" 2>/dev/null || { echo "ERROR serve process died"; exit 1; }
  sleep 5; [ "$i" = 480 ] && { echo "ERROR teacher serve timeout"; exit 1; }
done

echo "===== [3/4] SMOKE: 1 generation (eyeball for garbage) ====="
# distill/smoke use only tokenizer+http; skip torch_npu autoload (serve still needs it, so scope here only)
export TORCH_DEVICE_BACKEND_AUTOLOAD=0
# verify with the SAME soft extraction the RL reward uses: take the LAST code block,
# allow multiple blocks (reasoning models draft code in <think>), don't reject example usage.
# (Without this, strict single-block gating throws away ~60% of valid gens before testing.)
export LCB_REWARD_REQUIRE_SINGLE_CODE_BLOCK=0
export LCB_REWARD_FORBID_EXAMPLE_USAGE=0
"$DPY" - "$TEACHER_DIR" "$MODEL_NAME" "$FRONTEND_PORT" <<'PY'
import sys, requests
from transformers import AutoTokenizer
td, model, port = sys.argv[1], sys.argv[2], sys.argv[3]
tok = AutoTokenizer.from_pretrained(td)
msgs=[{"role":"user","content":"Write a python function is_prime(n) that returns True iff n is prime. Provide the solution in a single ```python code block."}]
p=tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=True)
r=requests.post(f"http://127.0.0.1:{port}/v1/completions", json={"model":model,"prompt":p,"max_tokens":2048,"temperature":0.7,"top_p":0.95}, timeout=300)
c=r.json()["choices"][0]
print("finish_reason:", c.get("finish_reason"))
print("---- TEXT (first 1500 chars) ----")
print(c["text"][:1500])
print("---- TEXT (last 400 chars) ----")
print(c["text"][-400:])
PY

echo "===== [4/4] distill pilot: $N_PROBLEMS problems x $N_SAMPLES ====="
"$DPY" "$WS/scripts/distill_codeRL_teacher.py" \
  --teacher-dir "$TEACHER_DIR" --model-name "$MODEL_NAME" \
  --base-url "http://127.0.0.1:$FRONTEND_PORT" \
  --sandbox-url "http://127.0.0.1:$SANDBOX_PORT/run_code" \
  --n-problems "$N_PROBLEMS" --n-samples "$N_SAMPLES" \
  --max-tokens "$MAX_TOKENS" --temperature "$TEMPERATURE" --top-p "$TOPP" \
  --workers 16 --out "$OUT" --stats "$STATS"
echo "DISTILL PILOT DONE -> $OUT"
