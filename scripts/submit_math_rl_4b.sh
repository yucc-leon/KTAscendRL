#!/bin/bash
# Math RL 4B 正式训练 — 提交到 8 卡集群
# 用法: bash scripts/submit_math_rl_4b.sh
set -euo pipefail
cd /path/to/KTAscendRL

export WANDB_API_KEY="${WANDB_API_KEY:-}"
export RECIPE=math_rl
export MODEL_SIZE=4b

LOGFILE="logs/math_rl_4b_prod_$(date +%m%d_%H%M).log"
echo "Log: $LOGFILE"

bash scripts/cluster_entrypoint.sh 2>&1 | tee "$LOGFILE"
