#!/usr/bin/env bash
# Overnight cold-start pipeline (authorized): wait vd-general -> mix data ->
# cold-start SFT from BASE -> FAST v6 eval (bisheng fix). Logs everything.
set -uo pipefail
WS=/path/to/KTAscendRL; cd "$WS"
PY=/path/to/workspace/miniforge3/envs/verl-megatron/bin/python
BASE=/sharedata/models/Qwen/Qwen3-8B-Base
BISHENG=/usr/local/Ascend/cann-8.5.0/aarch64-linux/bin/bisheng
L="$WS/logs/coldstart_pipeline.log"
log(){ echo "$(date '+%F %T') $*" >>"$L"; }
status(){ tp task get "$1" 2>/dev/null | grep -oE '任务成功|任务失败|任务取消' | tail -1; }
submit_retry(){ # name gpu cmd  -> echoes pod id on success
  local name="$1" gpu="$2" cmd="$3" out id
  for r in $(seq 1 96); do
    out=$(tp task submit --name "$name" --dc 19 --image 346 --cpu 48 --mem 384 --gpu "$gpu" --replicas 1 --max-run-seconds 28800 -y --cmd "$cmd" 2>&1)
    if ! echo "$out" | grep -qiE "配额不足|quota|不足|insufficient|error|已存在"; then
      id=$(echo "$out" | grep -aoE '^[0-9]{4,}' | head -1); log "submitted $name -> $id"; echo "$id"; return 0
    fi
    sleep 300
  done; return 1
}
wait_done(){ local id="$1" lim="${2:-200}"; for i in $(seq 1 "$lim"); do s=$(status "$id"); [ -n "$s" ] && { echo "$s"; return; }; sleep 120; done; echo TIMEOUT; }

log "=== pipeline start ==="
# 1) wait vd-general
log "waiting vd-general(7481)..."
for i in $(seq 1 120); do [ -n "$(status 7481)" ] && break; sleep 60; done
log "vd-general status: $(status 7481) | general_traces=$(wc -l <data/pope/general_traces.jsonl 2>/dev/null)"
# 2) mix
HARD_UPWEIGHT=2 $PY scripts/mix_coldstart.py >>"$L" 2>&1
log "mixed: coldstart_train=$(wc -l <data/pope/coldstart_train.jsonl 2>/dev/null)"
# 3) cold-start SFT from BASE
SFT_CMD="cd $WS && MODEL_PATH=$BASE TRAIN_DATA=$WS/data/pope/coldstart_train.jsonl OUTPUT_DIR=$WS/output/sft/coldstart_teach NUM_TRAIN_EPOCHS=3 MAX_LENGTH=8192 bash $WS/scripts/run_qwen3_8b_sft.sh"
SFT_ID=$(submit_retry "coldstart-sft" 4 "$SFT_CMD") || { log "SFT submit failed"; exit 1; }
log "SFT pod=$SFT_ID, waiting..."
log "SFT done: $(wait_done "$SFT_ID" 300)"
CK=$(ls -td "$WS"/output/sft/coldstart_teach/v*/checkpoint-* 2>/dev/null | head -1)
log "final ckpt: $CK"
[ -z "$CK" ] && { log "no ckpt, abort eval"; exit 1; }
# 4) FAST v6 eval with bisheng fix (graph mode, 4 NPU)
EVAL_CMD="cd $WS && export CC=$BISHENG CXX=$BISHENG && export TRITON_CACHE_DIR=$WS/.cache/cseval/triton VLLM_CACHE_ROOT=$WS/.cache/cseval/vllm && mkdir -p \$TRITON_CACHE_DIR \$VLLM_CACHE_ROOT && FAST=1 CKPT_HF='$CK' MODEL_NAME=coldstart-fast DEVICE_GROUPS='0,1;2,3' TENSOR_PARALLEL_SIZE=2 bash $WS/scripts/_eval_rl_ckpt.sh"
EV_ID=$(submit_retry "coldstart-eval" 2 "$EVAL_CMD") || { log "eval submit failed"; exit 1; }
log "eval pod=$EV_ID, waiting..."
log "eval done: $(wait_done "$EV_ID" 200)"
sleep 60
for sub in v5_20240801 v6_20250201; do
  d=$(find eval_results -path "*coldstart-fast*official_${sub}*" -name "*.json" -path "*report*" 2>/dev/null | head -1)
  [ -n "$d" ] && log "coldstart fast $sub = $($PY -c "import json;print(round(json.load(open('$d')).get('score',0),4))" 2>/dev/null)"
done
log "=== PIPELINE DONE (cold-start fast vs SFT-L1 0.244 / step60 0.3435) ==="
