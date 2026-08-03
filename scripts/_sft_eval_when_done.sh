#!/usr/bin/env bash
set -uo pipefail
WS=/path/to/KTAscendRL
D="$WS/output/sft/qwen3_8b_teach_probe/v0-20260624-130839"
LOG="$WS/logs/sft_eval_chain.log"; echo "$(date '+%F %T') watcher start" >>"$LOG"
for i in $(seq 1 180); do
  st=$(tp task get 7430 2>/dev/null | grep -oE '任务成功|任务失败' | tail -1)
  ck=$(ls -td "$D"/checkpoint-* 2>/dev/null | head -1)
  if [ -n "$st" ] && [ -n "$ck" ]; then
    echo "$(date '+%F %T') SFT $st, ckpt=$ck -> submit fast eval" >>"$LOG"
    CMD="cd $WS && FAST=1 CKPT_HF='$ck' MODEL_NAME=sftprobe-fast bash $WS/scripts/_eval_rl_ckpt.sh"
    for r in $(seq 1 60); do
      o=$(tp task submit --name "sftprobe-eval" --dc 19 --image 346 --cpu 48 --mem 384 --gpu 2 --replicas 1 --max-run-seconds 18000 -y --cmd "$CMD" 2>&1)
      echo "$(date '+%F %T') $o" >>"$LOG"
      echo "$o" | grep -qiE "配额不足|quota|不足|已存在|error" || { echo "SUBMITTED" >>"$LOG"; exit 0; }
      sleep 300
    done
    exit 0
  fi
  sleep 60
done
