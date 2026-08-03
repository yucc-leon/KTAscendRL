#!/usr/bin/env bash
# Retry-submit the Pass@K pod until the shared NPU pool has room. Polls every 5min,
# up to 8h. Exits 0 once submission succeeds (no quota error), nonzero on timeout.
set -uo pipefail
WS=/path/to/KTAscendRL
NAME="passk-pope60-v6"
CMD="cd $WS && LCB_REPEATS=8 LCB_EVAL_BATCH_SIZE=32 MODEL_NAME=passk-pope60-v6-k8 bash $WS/scripts/_passk_pope60.sh"
LOG="$WS/logs/passk_submit_watch.log"
deadline=$(( $(date +%s) + 8*3600 ))
echo "$(date '+%F %T') watcher start, will retry until cards free" >>"$LOG"
while [ "$(date +%s)" -lt "$deadline" ]; do
  # bail if a passk pod is already live (avoid dup)
  if tp task list 2>/dev/null | grep -E "passk-pope60-v6" | grep -qE "运行中|资源准备中|准备中|Running|Pending"; then
    echo "$(date '+%F %T') passk pod already live, watcher exits" >>"$LOG"; exit 0
  fi
  out=$(cd "$WS" && tp task submit --name "$NAME" --dc 19 --image 346 \
        --cpu 48 --mem 384 --gpu 2 --replicas 1 --max-run-seconds 36000 -y \
        --cmd "$CMD" 2>&1)
  echo "$(date '+%F %T') $out" >>"$LOG"
  if ! echo "$out" | grep -qiE "配额不足|quota|不足|insufficient|error"; then
    echo "$(date '+%F %T') SUBMITTED OK" >>"$LOG"; exit 0
  fi
  sleep 300
done
echo "$(date '+%F %T') watcher TIMEOUT after 8h, never got cards" >>"$LOG"; exit 1
