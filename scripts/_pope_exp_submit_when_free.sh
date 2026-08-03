#!/usr/bin/env bash
# Auto-submit the POPE-EXPANDED 8-NPU RL run as soon as quota frees 8 cards (--gpu 4).
# Polls every 5min up to 12h. Dedup-checks by name. CMD carries `cd` (the bug that
# killed passk 7177 overnight was a missing cd in --cmd).
set -uo pipefail
WS=/path/to/KTAscendRL
NAME="pope-exp-0622"
CMD="cd $WS && MTP_ENABLE=True STAGE=l3 bash $WS/scripts/_launch_pope_expanded_rl.sh"
LOG="$WS/logs/pope_exp_submit_watch.log"
deadline=$(( $(date +%s) + 12*3600 ))
echo "$(date '+%F %T') watcher start (waiting for 8 NPU)" >>"$LOG"
while [ "$(date +%s)" -lt "$deadline" ]; do
  if tp task list 2>/dev/null | grep -E "$NAME" | grep -qE "运行中|资源准备中|准备中|Running|Pending"; then
    echo "$(date '+%F %T') $NAME already live, watcher exits" >>"$LOG"; exit 0
  fi
  out=$(tp task submit --name "$NAME" --dc 19 --image 346 --cpu 64 --mem 512 --gpu 4 \
        --replicas 1 --max-run-seconds 36000 -y --cmd "$CMD" 2>&1)
  echo "$(date '+%F %T') $out" >>"$LOG"
  if ! echo "$out" | grep -qiE "配额不足|quota|不足|insufficient|已存在|error"; then
    echo "$(date '+%F %T') SUBMITTED OK" >>"$LOG"; exit 0
  fi
  sleep 300
done
echo "$(date '+%F %T') watcher TIMEOUT 12h, never got 8 NPU" >>"$LOG"; exit 1
