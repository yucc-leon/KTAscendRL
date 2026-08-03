#!/bin/bash
# Math RL 30B-A3B 正式训练 — 提交到 16 卡集群
# 用法: bash scripts/submit_math_rl_30b.sh
set -euo pipefail
cd /path/to/KTAscendRL

export WANDB_API_KEY="${WANDB_API_KEY:-}"
export RECIPE=math_rl
export MODEL_SIZE=30b

LOGFILE="logs/math_rl_30b_prod_$(date +%m%d_%H%M).log"
echo "Log: $LOGFILE"

bash scripts/cluster_entrypoint.sh 2>&1 | tee "$LOGFILE"
