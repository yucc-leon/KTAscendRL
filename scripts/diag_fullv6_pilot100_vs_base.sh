#!/usr/bin/env bash
# Diagnostic: re-evaluate Qwen3-8B-Base vs CodeRL pilot100 (step50/step100) on the
# FULL LiveCodeBench v6 (131 problems) under identical serve/sampling settings,
# then run the extraction-robust analyzer. Purpose: separate true capability change
# from (a) 20-sample selection bias and (b) EvalScope last-block extraction artifacts.
#
# Runs locally on the 2-NPU box: a single TP=2 vLLM-Ascend backend on devices 0,1.
set -euo pipefail

WORKSPACE="${WORKSPACE:-/path/to/KTAscendRL}"
cd "$WORKSPACE"

# This box runs as user `claude` but HOME defaults to /root (not writable),
# so vLLM/triton/torch caches fail with EPERM. Redirect every cache to a
# workspace-local writable home and propagate to all child processes.
export HOME="$WORKSPACE/.cache/claude_home"
export XDG_CACHE_HOME="$HOME/.cache"
export TRITON_CACHE_DIR="$HOME/.triton/cache"
export TORCHINDUCTOR_CACHE_DIR="$HOME/torchinductor"
export VLLM_CACHE_ROOT="$HOME/vllm"
export TORCH_HOME="$HOME/torch"
export TORCHINDUCTOR_FX_GRAPH_CACHE=0
mkdir -p "$TRITON_CACHE_DIR" "$TORCHINDUCTOR_CACHE_DIR" "$VLLM_CACHE_ROOT" "$XDG_CACHE_HOME" "$TORCH_HOME"

# An HTTP proxy (ALL_PROXY/http_proxy) is set in this environment and was
# silently routing loopback serve/eval traffic through the proxy, which
# returns 503. Force loopback to bypass the proxy for both the serve health
# checks and the EvalScope OpenAI client.
export no_proxy="127.0.0.1,localhost,0.0.0.0,::1,${no_proxy:-}"
export NO_PROXY="$no_proxy"

DIAG_ROOT="${DIAG_ROOT:-$WORKSPACE/eval_results/diag_pilot100_fullv6}"
LOG_DIR="${LOG_DIR:-$WORKSPACE/logs}"
mkdir -p "$DIAG_ROOT" "$LOG_DIR"

LCB_SUBSETS="${LCB_SUBSETS:-official_v6_20250201_20250531}"

# Consistent serve + sampling knobs for ALL models (2-card friendly).
COMMON_ENV=(
  DEVICE_GROUPS="0,1"
  TENSOR_PARALLEL_SIZE=2
  SERVE_PROFILE=long
  MAX_MODEL_LEN=16384
  MAX_NUM_SEQS=16
  MAX_NUM_BATCHED_TOKENS=16384
  GPU_MEMORY_UTILIZATION=0.85
  ENABLE_AUTO_TOOL_CHOICE=0
  VLLM_EXTRA_ARGS=--enforce-eager
  HEALTH_TIMEOUT_SECONDS=2400
  LCB_SUBSETS="$LCB_SUBSETS"
  LCB_MAX_TOKENS=12288
  LCB_TEMPERATURE=0.7
  LCB_TOP_P=0.8
  LCB_TOP_K=20
  LCB_EVAL_BATCH_SIZE=16
)

# model_name : model_path  (evaluated sequentially; single backend reused)
declare -a NAMES=(
  "qwen3-8b-base"
  "pilot100-step50"
  "pilot100-step100"
)
declare -A PATHS=(
  ["qwen3-8b-base"]="/path/to/workspace/models/Qwen3-8B-Base"
  ["pilot100-step50"]="$WORKSPACE/checkpoints/coderl_8b_base_pilot100_0601_v2/global_step_50/actor/huggingface"
  ["pilot100-step100"]="$WORKSPACE/checkpoints/coderl_8b_base_pilot100_0601_v2/global_step_100/actor/huggingface"
)

for name in "${NAMES[@]}"; do
  mpath="${PATHS[$name]}"
  edir="$DIAG_ROOT/$name"
  mkdir -p "$edir"
  echo "=================================================================="
  echo "$(date '+%F %T') Evaluating $name  ($mpath)  -> $edir"
  echo "=================================================================="
  env "${COMMON_ENV[@]}" \
    MODEL_PATH="$mpath" \
    MODEL_NAME="$name" \
    EVAL_DIR="$edir" \
    FRONTEND_PORT=30141 \
    BACKEND_BASE_PORT=30151 \
    bash "$WORKSPACE/scripts/submit_eval_lcb_one_ckpt.sh" \
    || echo "WARNING: eval for $name returned non-zero (continuing)"
  # give NPUs a moment to release before next serve
  sleep 20
done

echo "$(date '+%F %T') All evals done. Reports under $DIAG_ROOT/*/reports/*/live_code_bench.json"
