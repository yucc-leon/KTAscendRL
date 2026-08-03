#!/usr/bin/env bash
set -euo pipefail
WS=/path/to/KTAscendRL; cd "$WS"
export HOME="$WS/.cache/claude_home"; export XDG_CACHE_HOME="$HOME/.cache"
export TRITON_CACHE_DIR="$HOME/.triton/cache"; export TORCHINDUCTOR_CACHE_DIR="$HOME/torchinductor"
export VLLM_CACHE_ROOT="$HOME/vllm"; export TORCH_HOME="$HOME/torch"
export no_proxy="127.0.0.1,localhost,0.0.0.0,::1"; export NO_PROXY="$no_proxy"
mkdir -p "$TRITON_CACHE_DIR" "$TORCHINDUCTOR_CACHE_DIR" "$VLLM_CACHE_ROOT" "$XDG_CACHE_HOME" "$TORCH_HOME"
for step in 50 100; do
  ck="$WS/checkpoints/cr25-nodca-kod-pilot2-0607/global_step_${step}/actor/huggingface"
  edir="$WS/eval_results/diag_cr25_pilot/pilot2-step${step}"; mkdir -p "$edir"
  echo "=== eval pilot2 step${step} ==="
  DEVICE_GROUPS="0,1" TENSOR_PARALLEL_SIZE=2 SERVE_PROFILE=long \
  MAX_MODEL_LEN=16384 MAX_NUM_SEQS=16 MAX_NUM_BATCHED_TOKENS=16384 GPU_MEMORY_UTILIZATION=0.85 \
  ENABLE_AUTO_TOOL_CHOICE=0 VLLM_EXTRA_ARGS=--enforce-eager HEALTH_TIMEOUT_SECONDS=2400 \
  LCB_SUBSETS=official_v6_20250201_20250531 LCB_MAX_TOKENS=12288 \
  LCB_TEMPERATURE=0.7 LCB_TOP_P=0.8 LCB_TOP_K=20 LCB_EVAL_BATCH_SIZE=16 \
  MODEL_PATH="$ck" MODEL_NAME=pilot2-step${step} \
  EVAL_DIR="$edir" FRONTEND_PORT=30141 BACKEND_BASE_PORT=30151 \
  bash "$WS/scripts/submit_eval_lcb_one_ckpt.sh" || echo "WARN step${step} eval rc=$?"
  sleep 15
done
