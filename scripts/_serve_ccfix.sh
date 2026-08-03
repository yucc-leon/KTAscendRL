#!/usr/bin/env bash
set -euo pipefail
WS=/path/to/KTAscendRL; cd "$WS"
export HOME="$WS/.cache/claude_home"; export XDG_CACHE_HOME="$HOME/.cache"
export TRITON_CACHE_DIR="$HOME/.triton/cache"; export VLLM_CACHE_ROOT="$HOME/vllm"; export TORCH_HOME="$HOME/torch"
export no_proxy="127.0.0.1,localhost,0.0.0.0,::1"; export NO_PROXY="$no_proxy"
mkdir -p "$TRITON_CACHE_DIR" "$VLLM_CACHE_ROOT" "$XDG_CACHE_HOME"
MODEL_PATH="$WS/checkpoints/cr8b-cleancode-sft-hf-0608-fixeos" SERVED_MODEL_NAME=ccfix \
FRONTEND_PORT=30141 BACKEND_BASE_PORT=30151 DEVICE_GROUPS="0,1" TENSOR_PARALLEL_SIZE=2 \
SERVE_PROFILE=long MAX_MODEL_LEN=18432 MAX_NUM_SEQS=16 MAX_NUM_BATCHED_TOKENS=18432 \
GPU_MEMORY_UTILIZATION=0.85 ENABLE_AUTO_TOOL_CHOICE=0 VLLM_EXTRA_ARGS=--enforce-eager \
setsid bash "$WS/scripts/serve_qwen3_30b_sft_8card.sh"
