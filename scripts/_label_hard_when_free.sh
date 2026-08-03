#!/usr/bin/env bash
# Submit the NPU pool-expansion (label-hard) pod when >=4 NPU free. Polls 5min up to 10h.
set -uo pipefail
WS=/path/to/KTAscendRL
NAME="label-hard"; CMD="cd $WS && K=4 WORKERS=32 N=5000 bash $WS/scripts/_label_hard.sh"
LOG="$WS/logs/labelhard_submit_watch.log"
deadline=$(( $(date +%s) + 10*3600 ))
echo "$(date '+%F %T') watcher start (waiting for 4 NPU)" >>"$LOG"
while [ "$(date +%s)" -lt "$deadline" ]; do
  if tp task list 2>/dev/null | grep -E "$NAME" | grep -qE "运行中|资源准备中|准备中|Running|Pending"; then
    echo "$(date '+%F %T') $NAME live, watcher exits" >>"$LOG"; exit 0; fi
  out=$(tp task submit --name "$NAME" --dc 19 --image 346 --cpu 48 --mem 384 --gpu 2 \
        --replicas 1 --max-run-seconds 36000 -y --cmd "$CMD" 2>&1)
  echo "$(date '+%F %T') $out" >>"$LOG"
  echo "$out" | grep -qiE "配额不足|quota|不足|insufficient|已存在|error" || { echo "$(date '+%F %T') SUBMITTED OK" >>"$LOG"; exit 0; }
  sleep 300
done
echo "$(date '+%F %T') TIMEOUT 10h" >>"$LOG"; exit 1
