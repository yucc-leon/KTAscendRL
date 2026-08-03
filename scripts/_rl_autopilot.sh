#!/bin/bash
# Generic RL autopilot — self-driving supervisor for ONE RL line (POPE, curriculum, ...).
# All line-specific values come from env so one script serves many lines without editing a
# running instance. Handles: new ckpt -> FAST eval (--gpu 4); eval fail -> retry once then park;
# training pod ended (log stale) -> resubmit (verl auto-resume); fast-v6 >= thresh -> full headline.
# Liveness = train-log mtime; eval result = eval-log content. Idempotent; restartable (state files).
set +e
WS=/path/to/KTAscendRL
cd "$WS" || exit 1

# ---- line config (defaults target the POPE line) ----
EXP_NAME="${EXP_NAME:-cr8b-rl-pope-step200-0618}"
LABEL="${LABEL:-pope}"
LAUNCH_CMD="${LAUNCH_CMD:-MTP_ENABLE=True STAGE=l3 bash $WS/scripts/_launch_pope_rl.sh}"
POD_PAT="${POD_PAT:-pope}"                 # how to spot a live training pod for this line in `tp task list`
TOTAL_STEPS="${TOTAL_STEPS:-150}"
SAVE_FREQ="${SAVE_FREQ:-20}"
STATE_DIR="${STATE_DIR:-logs/${LABEL}_autopilot_state}"
STATUS_FILE="${STATUS_FILE:-docs/${LABEL}_autopilot_status.md}"
APLOG="${APLOG:-logs/${LABEL}_autopilot.log}"
SEED_INFLIGHT="${SEED_INFLIGHT:-}"          # "N podid" to pre-track an already-submitted eval (optional)

CKPT_DIR="checkpoints/$EXP_NAME"
TRAIN_LOG="logs/$EXP_NAME.log"
RESULTS=docs/results_0617.md

ROUND_SLEEP="${ROUND_SLEEP:-300}"
MAX_ROUNDS="${MAX_ROUNDS:-288}"
STALE_SECS="${STALE_SECS:-3600}"
CONT_COOLDOWN="${CONT_COOLDOWN:-2400}"
EVAL_TIMEOUT="${EVAL_TIMEOUT:-18000}"  # 5h: eval pods queue behind training on a busy cluster; 2h was too short -> false-timeout retries
HEADLINE_THRESH="${HEADLINE_THRESH:-0.33}"
DRY="${DRY:-0}"

mkdir -p "$STATE_DIR"
touch "$STATE_DIR/evaled.txt" "$STATE_DIR/failed.txt" "$STATE_DIR/headline_done.txt" "$STATE_DIR/inflight"
[ -f "$STATE_DIR/cont.count" ] || echo 0 > "$STATE_DIR/cont.count"
[ -f "$STATE_DIR/last_cont.ts" ] || echo 0 > "$STATE_DIR/last_cont.ts"

now() { date +%s; }
say() { echo "[$(date '+%m-%d %H:%M:%S')] [$LABEL] $*" >> "$APLOG"; echo "[$LABEL] $*" >&2; }  # stderr: never pollute $(submit_eval) capture

if [ -n "$SEED_INFLIGHT" ] && [ ! -s "$STATE_DIR/inflight" ]; then
  set -- $SEED_INFLIGHT
  if ! grep -qw "$1" "$STATE_DIR/evaled.txt"; then echo "$1 $2 1 fast $(now)" > "$STATE_DIR/inflight"; say "seed inflight: $SEED_INFLIGHT"; fi
fi

ckpt_complete() {
  local n=$1 d="$CKPT_DIR/global_step_$n/actor/huggingface"
  [ -f "$d/model.safetensors.index.json" ] || return 1
  local c; c=$(ls "$d"/model-*.safetensors 2>/dev/null | wc -l); [ "$c" -eq 36 ]
}
eval_log_for() { ls -t logs/eval_$1_eval_*.log 2>/dev/null | head -1; }
serve_log_for() { ls -t logs/eval_$1_serve_*.log 2>/dev/null | head -1; }
scrape_scores() {  # scan ALL logs for this MODEL_NAME (newest first) — a retry's empty new log must not mask an earlier successful one
  local mn=$1 lg v5 v6
  for lg in $(ls -t logs/eval_${mn}_eval_*.log 2>/dev/null); do
    v5=$(grep -aE "mean_acc_pass@1.*official_v5" "$lg" 2>/dev/null | tail -1 | grep -oE "0\.[0-9]+" | tail -1)
    v6=$(grep -aE "mean_acc_pass@1.*official_v6" "$lg" 2>/dev/null | tail -1 | grep -oE "0\.[0-9]+" | tail -1)
    [ -n "$v5" ] && [ -n "$v6" ] && { echo "v5=$v5 v6=$v6"; return 0; }
  done
  return 1
}
pod_terminal() {
  local s; s=$(tp task list 2>/dev/null | awk -v id="$1" '$1==id{print $4}')
  case "$s" in 任务成功|任务失败|任务取消) return 0;; *) return 1;; esac
}
submit_eval() {  # $1=N $2=fast|full -> echoes podid
  local n=$1 kind=$2 mn fastenv name
  if [ "$kind" = fast ]; then mn="${LABEL}-step${n}-fast"; fastenv="FAST=1"; name="flo-${LABEL}-step${n}-fe";
  else mn="${LABEL}-step${n}-full"; fastenv="FAST=0"; name="flo-${LABEL}-step${n}-full"; fi
  local ckpt="$WS/$CKPT_DIR/global_step_$n/actor/huggingface"
  local cmd="$fastenv CKPT_HF=$ckpt MODEL_NAME=$mn bash $WS/scripts/_eval_rl_ckpt.sh"
  if [ "$DRY" = 1 ]; then say "DRY submit_eval N=$n kind=$kind name=$name"; echo "DRYPOD"; return; fi
  local out pid
  out=$(tp task submit --name "$name" --dc 19 --image 346 --cpu 32 --mem 256 --gpu 4 --replicas 1 \
      --max-run-seconds 7200 -y --cmd "$cmd" 2>&1)
  pid=$(echo "$out" | grep -oE '^[0-9]{3,}' | head -1)
  # pid parse from submit output is unreliable; the pod (unique name) is the source of truth
  [ -z "$pid" ] && { sleep 3; pid=$(tp task list 2>/dev/null | awk -v nm="$name" '$2==nm{print $1; exit}'); }
  say "submit_eval N=$n kind=$kind -> pod=$pid"; echo "$pid"
}
resubmit_training() {
  local k; k=$(cat "$STATE_DIR/cont.count"); k=$((k+1))
  if [ "$DRY" = 1 ]; then say "DRY resubmit_training cont#$k"; return; fi
  local out pid
  out=$(tp task submit --name "flo-${LABEL}-cont$k" --dc 19 --image 346 --cpu 64 --mem 512 --gpu 4 \
      --replicas 1 --max-run-seconds 36000 -y --cmd "$LAUNCH_CMD" 2>&1)
  pid=$(echo "$out" | grep -oE '^[0-9]{3,}' | head -1)
  echo "$k" > "$STATE_DIR/cont.count"; now > "$STATE_DIR/last_cont.ts"
  say "resubmit_training cont#$k -> pod=$pid"
}
training_alive() {
  [ -f "$TRAIN_LOG" ] || return 1
  local mt age; mt=$(stat -c %Y "$TRAIN_LOG" 2>/dev/null || echo 0); age=$(( $(now) - mt )); [ "$age" -lt "$STALE_SECS" ]
}
latest_step() { grep -aoE "training/global_step:[0-9]+" "$TRAIN_LOG" 2>/dev/null | tail -1 | grep -oE "[0-9]+"; }
list_has_live_training() {  # 资源准备中 also counts as live — else a just-submitted pod (not yet 运行中) triggers a duplicate resubmit
  tp task list 2>/dev/null | grep -E "flo-${LABEL}|$POD_PAT" | grep -v -E "fe|fast|full|eval" | grep -qE "运行中|资源准备|准备中|Running|Pending"
}
refresh_status() {
  local cur ent; cur=$(latest_step); cur=${cur:-?}
  ent=$(grep -aoE "actor/entropy:[0-9.]+" "$TRAIN_LOG" 2>/dev/null | tail -1 | grep -oE "[0-9.]+$")
  {
    echo "# $LABEL ($EXP_NAME) autopilot — updated $(date '+%m-%d %H:%M:%S')"; echo
    echo "- training: global_step=$cur / $TOTAL_STEPS, entropy=$ent, log_fresh=$(training_alive && echo yes || echo STALE)"
    echo "- cont (resubmits): $(cat "$STATE_DIR/cont.count"); inflight eval: $(tr -d '\n' < "$STATE_DIR/inflight")"; echo
    echo "## evaled checkpoints (fast, no-hint vs step200 v6=0.313)"
    echo "| step | v5 | v6 |"; echo "|---|---|---|"
    sort -n "$STATE_DIR/evaled.txt" 2>/dev/null | while read -r n a b; do echo "| $n | ${a#v5=} | ${b#v6=} |"; done; echo
    [ -s "$STATE_DIR/failed.txt" ] && { echo "- parked (eval failed x2): $(tr '\n' ' ' < "$STATE_DIR/failed.txt")"; echo; }
    [ -s "$STATE_DIR/headline_done.txt" ] && echo "- full v5+v6 headline done: $(tr '\n' ' ' < "$STATE_DIR/headline_done.txt")"
    echo; echo "## held-out val trend (val-core reward mean@1)"
    echo "| val# | apps | code_contests | taco |"; echo "|---|---|---|---|"
    mapfile -t _V < <(grep -aoE "val-core/(apps|taco|code_contests)/reward/mean@1:[0-9.]+" "$TRAIN_LOG" 2>/dev/null)
    local _i=0 _g=1
    while [ $_i -lt ${#_V[@]} ] && [ $((_i+2)) -lt ${#_V[@]} ]; do
      printf "| %s | %.4f | %.4f | %.4f |\n" "$_g" "${_V[$((_i+1))]#*:}" "${_V[$((_i+2))]#*:}" "${_V[$_i]#*:}"
      _i=$((_i+3)); _g=$((_g+1))
    done
  } > "$STATUS_FILE"
}

say "=== $LABEL autopilot start (EXP=$EXP_NAME DRY=$DRY) ==="
for ((r=1; r<=MAX_ROUNDS; r++)); do
  # 1) inflight eval
  if [ -s "$STATE_DIR/inflight" ]; then
    read -r N PID ATT KIND TS < "$STATE_DIR/inflight"
    mn="${LABEL}-step${N}-${KIND}"; sc=$(scrape_scores "$mn")
    if [ -n "$sc" ]; then
      if [ "$KIND" = fast ]; then
        grep -qw "$N" "$STATE_DIR/evaled.txt" || echo "$N $sc" >> "$STATE_DIR/evaled.txt"
        grep -q "${LABEL} step${N} FAST" "$RESULTS" 2>/dev/null || printf '\n- %s step%s FAST eval (autopilot, pod %s): %s  [vs step200 0.313]\n' "$LABEL" "$N" "$PID" "$sc" >> "$RESULTS"
        say "eval DONE step$N fast: $sc"
      else
        grep -qw "$N" "$STATE_DIR/headline_done.txt" || echo "$N" >> "$STATE_DIR/headline_done.txt"
        printf '\n- %s step%s FULL v5+v6 (autopilot HEADLINE, pod %s): %s\n' "$LABEL" "$N" "$PID" "$sc" >> "$RESULTS"
        say "HEADLINE DONE step$N: $sc"
      fi
      : > "$STATE_DIR/inflight"
    else
      svl=$(serve_log_for "$mn"); failed=0
      [ -n "$svl" ] && grep -q "exited before health check" "$svl" 2>/dev/null && failed=1
      pod_terminal "$PID" && failed=1
      [ $(( $(now) - ${TS:-0} )) -gt "$EVAL_TIMEOUT" ] && failed=1
      if [ "$failed" = 1 ]; then
        if [ "${ATT:-1}" -lt 2 ]; then
          say "eval FAILED step$N (att $ATT) -> retry"; NP=$(submit_eval "$N" "$KIND"); echo "$N ${NP:-NA} $((ATT+1)) $KIND $(now)" > "$STATE_DIR/inflight"
        else
          say "eval FAILED step$N x2 -> PARK"; grep -qw "$N" "$STATE_DIR/failed.txt" || echo "$N" >> "$STATE_DIR/failed.txt"; : > "$STATE_DIR/inflight"
        fi
      fi
    fi
  fi
  # 2) new checkpoint -> fast eval (only if no inflight)
  if [ ! -s "$STATE_DIR/inflight" ]; then
    for ((n=SAVE_FREQ; n<=TOTAL_STEPS; n+=SAVE_FREQ)); do
      grep -qw "$n" "$STATE_DIR/evaled.txt" && continue
      grep -qw "$n" "$STATE_DIR/failed.txt" && continue
      if ckpt_complete "$n"; then
        say "new checkpoint step$n -> fast eval"; PID=$(submit_eval "$n" fast)
        if [ -n "$PID" ]; then echo "$n $PID 1 fast $(now)" > "$STATE_DIR/inflight"; else say "step$n submit got no pod (cluster full) — retry next round"; fi
        break
      fi
    done
  fi
  # 3) headline if best fast-v6 >= thresh
  if [ ! -s "$STATE_DIR/inflight" ] && [ -s "$STATE_DIR/evaled.txt" ]; then
    best=$(awk '{gsub("v6=","",$3); print $1, $3}' "$STATE_DIR/evaled.txt" | sort -k2 -gr | head -1)
    bstep=$(echo "$best" | awk '{print $1}'); bv6=$(echo "$best" | awk '{print $2}')
    if [ -n "$bv6" ] && awk "BEGIN{exit !($bv6 >= $HEADLINE_THRESH)}" && ! grep -qw "$bstep" "$STATE_DIR/headline_done.txt"; then
      say "step$bstep fast-v6=$bv6 >= $HEADLINE_THRESH -> FULL headline"; PID=$(submit_eval "$bstep" full)
      [ -n "$PID" ] && echo "$bstep $PID 1 full $(now)" > "$STATE_DIR/inflight" || say "headline submit no pod — retry next round"
    fi
  fi
  # 4) training liveness -> resubmit
  cur=$(latest_step); cur=${cur:-0}
  if [ "$cur" -lt "$TOTAL_STEPS" ] && ! training_alive; then
    since=$(( $(now) - $(cat "$STATE_DIR/last_cont.ts") ))
    if [ "$since" -gt "$CONT_COOLDOWN" ] && ! list_has_live_training; then
      say "training STALE at step$cur (<$TOTAL_STEPS) & no live pod -> resubmit"; resubmit_training
    else say "training maybe stale at step$cur (since=${since}s) -> wait"; fi
  fi
  refresh_status
  say "round $r/$MAX_ROUNDS done (step=$cur, evaled=$(wc -l < "$STATE_DIR/evaled.txt"))"
  [ "$DRY" = 1 ] && { say "DRY single-round complete"; break; }
  sleep "$ROUND_SLEEP"
done
say "=== $LABEL autopilot exit after $r rounds ==="
