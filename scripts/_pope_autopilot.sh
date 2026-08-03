#!/bin/bash
# POPE autopilot — self-driving supervisor for the 24h autonomous POPE run.
# Handles ALL branches without human intervention (user may be away from computer):
#   - new checkpoint -> submit FAST eval (--gpu 4), scrape v5/v6
#   - eval failed -> retry once, then park that ckpt
#   - training pod ended (log stale) -> resubmit (verl auto-resume, MTP_ENABLE=True n-gram)
#   - a ckpt clearly breaks 0.313 (fast-v6 >= HEADLINE_THRESH) -> run full v5+v6 once = headline
#   - refresh docs/pope_autopilot_status.md every round
# Liveness = POPE log mtime (pod id falls off `tp task list`); eval result = eval-log content.
# Idempotent + fault-tolerant; state in logs/autopilot_state/ so it can be killed & restarted.
set +e
WS=/path/to/KTAscendRL
cd "$WS" || exit 1

CKPT_DIR=checkpoints/cr8b-rl-pope-step200-0618
POPE_LOG=logs/cr8b-rl-pope-step200-0618.log
TOTAL_STEPS=150
SAVE_FREQ=20
ST=logs/autopilot_state
RESULTS=docs/results_0617.md
STATUS=docs/pope_autopilot_status.md
APLOG=logs/pope_autopilot.log

ROUND_SLEEP="${ROUND_SLEEP:-300}"     # 5 min/round
MAX_ROUNDS="${MAX_ROUNDS:-288}"        # ~24h
STALE_SECS="${STALE_SECS:-3600}"       # log idle > 60min => training stopped (single step can be ~25min+val)
CONT_COOLDOWN="${CONT_COOLDOWN:-2400}" # don't resubmit training more than once per 40min
EVAL_TIMEOUT="${EVAL_TIMEOUT:-7800}"   # an eval pod older than this w/o result => failed
HEADLINE_THRESH="${HEADLINE_THRESH:-0.33}"  # fast-v6 at/above this & best => fire full eval
DRY="${DRY:-0}"

mkdir -p "$ST"
touch "$ST/evaled.txt" "$ST/failed.txt" "$ST/headline_done.txt"
[ -f "$ST/cont.count" ] || echo 0 > "$ST/cont.count"
[ -f "$ST/last_cont.ts" ] || echo 0 > "$ST/last_cont.ts"
# inflight eval: single line "N podid attempt kind startts" ; empty file = none
touch "$ST/inflight"

now() { date +%s; }
say() { echo "[$(date '+%m-%d %H:%M:%S')] $*" | tee -a "$APLOG"; }

# --- seed: step20 eval already in flight as pod 6959 (don't double-submit) ---
if [ ! -s "$ST/inflight" ] && ! grep -qw 20 "$ST/evaled.txt" && ! grep -qw 20 "$ST/failed.txt"; then
  if tp task list 2>/dev/null | grep -q 6959; then
    echo "20 6959 1 fast $(now)" > "$ST/inflight"
    say "seed: tracking step20 eval as pod 6959"
  fi
fi

ckpt_complete() {  # $1=N ; 36 shards + index present
  local n=$1 d="$CKPT_DIR/global_step_$n/actor/huggingface"
  [ -f "$d/model.safetensors.index.json" ] || return 1
  local c; c=$(ls "$d"/model-*.safetensors 2>/dev/null | wc -l)
  [ "$c" -eq 36 ]
}

eval_log_for() { ls -t logs/eval_$1_eval_*.log 2>/dev/null | head -1; }
serve_log_for() { ls -t logs/eval_$1_serve_*.log 2>/dev/null | head -1; }

scrape_scores() {  # $1=MODEL_NAME -> prints "v5=X v6=Y" or empty
  local lg; lg=$(eval_log_for "$1"); [ -z "$lg" ] && return 1
  local v5 v6
  v5=$(grep -aE "mean_acc_pass@1.*official_v5" "$lg" 2>/dev/null | tail -1 | grep -oE "0\.[0-9]+" | tail -1)
  v6=$(grep -aE "mean_acc_pass@1.*official_v6" "$lg" 2>/dev/null | tail -1 | grep -oE "0\.[0-9]+" | tail -1)
  [ -n "$v5" ] && [ -n "$v6" ] && { echo "v5=$v5 v6=$v6"; return 0; }
  return 1
}

pod_terminal() {  # $1=podid -> 0 if terminal status seen
  local s; s=$(tp task list 2>/dev/null | awk -v id="$1" '$1==id{print $4}')
  case "$s" in 任务成功|任务失败|任务取消) return 0;; *) return 1;; esac
}

submit_eval() {  # $1=N $2=fast|full -> echoes podid (or empty on dry/fail)
  local n=$1 kind=$2 mn fastenv name
  if [ "$kind" = fast ]; then mn="pope-step${n}-fast"; fastenv="FAST=1"; name="flo-pope-step${n}-fe";
  else mn="pope-step${n}-full"; fastenv="FAST=0"; name="flo-pope-step${n}-full"; fi
  local ckpt="$WS/$CKPT_DIR/global_step_$n/actor/huggingface"
  local cmd="$fastenv CKPT_HF=$ckpt MODEL_NAME=$mn bash $WS/scripts/_eval_rl_ckpt.sh"
  if [ "$DRY" = 1 ]; then say "DRY submit_eval N=$n kind=$kind name=$name"; echo "DRYPOD"; return; fi
  local out; out=$(tp task submit --name "$name" --dc 19 --image 346 --cpu 32 --mem 256 --gpu 4 \
      --replicas 1 --max-run-seconds 7200 -y --cmd "$cmd" 2>&1)
  local pid; pid=$(echo "$out" | grep -oE '^[0-9]{3,}' | head -1)
  say "submit_eval N=$n kind=$kind -> pod=$pid"
  echo "$pid"
}

resubmit_training() {
  local k; k=$(cat "$ST/cont.count"); k=$((k+1))
  if [ "$DRY" = 1 ]; then say "DRY resubmit_training cont#$k"; return; fi
  local out; out=$(tp task submit --name "flo-pope-cont$k" --dc 19 --image 346 --cpu 64 --mem 512 \
      --gpu 4 --replicas 1 --max-run-seconds 36000 -y \
      --cmd "MTP_ENABLE=True STAGE=l3 bash $WS/scripts/_launch_pope_rl.sh" 2>&1)
  local pid; pid=$(echo "$out" | grep -oE '^[0-9]{3,}' | head -1)
  echo "$k" > "$ST/cont.count"; now > "$ST/last_cont.ts"
  say "resubmit_training cont#$k -> pod=$pid (MTP_ENABLE=True n-gram, verl auto-resume)"
}

training_alive() {  # 0 = alive (log fresh), 1 = stale
  [ -f "$POPE_LOG" ] || return 1
  local mt age; mt=$(stat -c %Y "$POPE_LOG" 2>/dev/null || echo 0); age=$(( $(now) - mt ))
  [ "$age" -lt "$STALE_SECS" ]
}

latest_step() { grep -aoE "training/global_step:[0-9]+" "$POPE_LOG" 2>/dev/null | tail -1 | grep -oE "[0-9]+"; }

list_has_live_training() {  # 0 if a running pope training pod exists in list
  tp task list 2>/dev/null | grep -E "flo-pope-cont|cr8b-rl-pope|pope" | grep -v -E "fe|fast|full|eval" | grep -q 运行中
}

refresh_status() {
  local cur; cur=$(latest_step); cur=${cur:-?}
  local ent; ent=$(grep -aoE "actor/entropy:[0-9.]+" "$POPE_LOG" 2>/dev/null | tail -1 | grep -oE "[0-9.]+$")
  {
    echo "# POPE autopilot status — updated $(date '+%m-%d %H:%M:%S')"
    echo
    echo "- training: global_step=$cur / $TOTAL_STEPS, entropy=$ent, log_fresh=$(training_alive && echo yes || echo STALE)"
    echo "- cont (training resubmits): $(cat "$ST/cont.count")"
    echo "- inflight eval: $(cat "$ST/inflight" 2>/dev/null | tr -d '\n')"
    echo
    echo "## evaled checkpoints (fast, no-hint vs step200 baseline v6=0.313)"
    echo "| step | v5 | v6 |"
    echo "|---|---|---|"
    sort -n "$ST/evaled.txt" 2>/dev/null | while read -r n a b; do echo "| $n | ${a#v5=} | ${b#v6=} |"; done
    echo
    [ -s "$ST/failed.txt" ] && { echo "- parked (eval failed x2): $(tr '\n' ' ' < "$ST/failed.txt")"; echo; }
    [ -s "$ST/headline_done.txt" ] && echo "- full v5+v6 (headline) done for steps: $(tr '\n' ' ' < "$ST/headline_done.txt")"
    echo
    echo "## held-out NO-HINT val trend (val-core reward mean@1; baseline apps0.0/contests0.05/taco0.04)"
    echo "this is the POPE transfer signal — does prefix-exploration raise no-hint hard-problem solving?"
    echo "| val# | apps | code_contests | taco |"
    echo "|---|---|---|---|"
    mapfile -t _V < <(grep -aoE "val-core/(apps|taco|code_contests)/reward/mean@1:[0-9.]+" "$POPE_LOG" 2>/dev/null)
    _i=0; _g=1
    while [ $_i -lt ${#_V[@]} ] && [ $((_i+2)) -lt ${#_V[@]} ]; do
      _t=${_V[$_i]#*:}; _a=${_V[$((_i+1))]#*:}; _c=${_V[$((_i+2))]#*:}
      printf "| %s | %.4f | %.4f | %.4f |\n" "$_g" "$_a" "$_c" "$_t"
      _i=$((_i+3)); _g=$((_g+1))
    done
  } > "$STATUS"
}

say "=== POPE autopilot start (DRY=$DRY rounds=$MAX_ROUNDS sleep=${ROUND_SLEEP}s) ==="

for ((r=1; r<=MAX_ROUNDS; r++)); do
  # ---------- 1) handle inflight eval ----------
  if [ -s "$ST/inflight" ]; then
    read -r N PID ATT KIND TS < "$ST/inflight"
    mn="pope-step${N}-${KIND}"
    sc=$(scrape_scores "$mn")
    if [ -n "$sc" ]; then
      # success
      if [ "$KIND" = fast ]; then
        grep -qw "$N" "$ST/evaled.txt" || echo "$N $sc" >> "$ST/evaled.txt"
        grep -q "step${N} FAST eval" "$RESULTS" 2>/dev/null || \
          printf '\n- POPE step%s FAST eval (autopilot, pod %s): %s  [vs step200 0.313]\n' "$N" "$PID" "$sc" >> "$RESULTS"
        say "eval DONE step$N fast: $sc"
      else
        grep -qw "$N" "$ST/headline_done.txt" || echo "$N" >> "$ST/headline_done.txt"
        printf '\n- POPE step%s FULL v5+v6 (autopilot HEADLINE, pod %s): %s  [vs step200 0.313]\n' "$N" "$PID" "$sc" >> "$RESULTS"
        say "HEADLINE DONE step$N full: $sc"
      fi
      : > "$ST/inflight"
    else
      # not done — failed?  (serve crash OR pod terminal w/o scores OR timeout)
      svl=$(serve_log_for "$mn"); failed=0
      [ -n "$svl" ] && grep -q "exited before health check" "$svl" 2>/dev/null && failed=1
      pod_terminal "$PID" && failed=1
      [ $(( $(now) - ${TS:-0} )) -gt "$EVAL_TIMEOUT" ] && failed=1
      if [ "$failed" = 1 ]; then
        if [ "${ATT:-1}" -lt 2 ]; then
          say "eval FAILED step$N (att $ATT) -> retry"
          NP=$(submit_eval "$N" "$KIND")
          echo "$N ${NP:-NA} $((ATT+1)) $KIND $(now)" > "$ST/inflight"
        else
          say "eval FAILED step$N twice -> PARK"
          grep -qw "$N" "$ST/failed.txt" || echo "$N" >> "$ST/failed.txt"
          : > "$ST/inflight"
        fi
      fi
    fi
  fi

  # ---------- 2) new checkpoint -> submit fast eval (only if no inflight) ----------
  if [ ! -s "$ST/inflight" ]; then
    for ((n=SAVE_FREQ; n<=TOTAL_STEPS; n+=SAVE_FREQ)); do
      grep -qw "$n" "$ST/evaled.txt" && continue
      grep -qw "$n" "$ST/failed.txt" && continue
      if ckpt_complete "$n"; then
        say "new checkpoint step$n complete -> fast eval"
        PID=$(submit_eval "$n" fast)
        echo "$n ${PID:-NA} 1 fast $(now)" > "$ST/inflight"
        break
      fi
    done
  fi

  # ---------- 3) headline: best fast-v6 >= thresh, not yet full-evaled ----------
  if [ ! -s "$ST/inflight" ] && [ -s "$ST/evaled.txt" ]; then
    best=$(awk '{gsub("v6=","",$3); print $1, $3}' "$ST/evaled.txt" | sort -k2 -gr | head -1)
    bstep=$(echo "$best" | awk '{print $1}'); bv6=$(echo "$best" | awk '{print $2}')
    if [ -n "$bv6" ] && awk "BEGIN{exit !($bv6 >= $HEADLINE_THRESH)}" && ! grep -qw "$bstep" "$ST/headline_done.txt"; then
      say "step$bstep fast-v6=$bv6 >= $HEADLINE_THRESH -> fire FULL headline eval"
      PID=$(submit_eval "$bstep" full)
      echo "$bstep ${PID:-NA} 1 full $(now)" > "$ST/inflight"
    fi
  fi

  # ---------- 4) training liveness -> resubmit if stale & not finished ----------
  cur=$(latest_step); cur=${cur:-0}
  if [ "$cur" -lt "$TOTAL_STEPS" ] && ! training_alive; then
    since=$(( $(now) - $(cat "$ST/last_cont.ts") ))
    if [ "$since" -gt "$CONT_COOLDOWN" ] && ! list_has_live_training; then
      say "training STALE at step$cur (<$TOTAL_STEPS) & no live pod -> resubmit"
      resubmit_training
    else
      say "training looks stale at step$cur but cooldown/list-check not clear (since=${since}s) -> wait"
    fi
  fi

  refresh_status
  say "round $r/$MAX_ROUNDS done (step=$cur, evaled=$(wc -l < "$ST/evaled.txt"))"
  [ "$DRY" = 1 ] && { say "DRY single-round complete"; break; }
  sleep "$ROUND_SLEEP"
done
say "=== POPE autopilot exit after $r rounds ==="
