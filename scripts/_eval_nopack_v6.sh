#!/usr/bin/env bash
set -euo pipefail
WS=/path/to/KTAscendRL; cd "$WS"
export HOME="$WS/.cache/claude_home"; export no_proxy="127.0.0.1,localhost,0.0.0.0"; export NO_PROXY="$no_proxy"
edir="$WS/eval_results/diag_cr25_pilot/cr8b-l1-sft-nopack-step250"; mkdir -p "$edir"
TARGET_OPENAI_BASE_URL="http://127.0.0.1:30141/v1" TARGET_OPENAI_API_KEY=EMPTY \
MODEL_NAME=sft-nopack RUN_LCB=1 RUN_BROWSECOMP=0 \
LCB_SUBSETS=official_v6_20250201_20250531 LCB_MAX_TOKENS=14336 \
LCB_TEMPERATURE=0.7 LCB_TOP_P=0.8 LCB_TOP_K=20 LCB_EVAL_BATCH_SIZE=8 LCB_API_TIMEOUT=1800 \
EVAL_DIR="$edir" bash "$WS/scripts/eval_remote_sft_benchmarks.sh"
