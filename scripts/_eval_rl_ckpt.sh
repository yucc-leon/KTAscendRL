#!/bin/bash
# Eval a verl RL checkpoint on LCB v5+v6. RL already saves HF under
# <ckpt>/global_step_N/actor/huggingface, so NO mcore->HF needed — just re-patch eos to 151645
# (verl re-introduces 151643 in config.json) then serve+eval. Run as a root pod.
# Required env: CKPT_HF (the .../actor/huggingface dir), MODEL_NAME (eval label).
set -e
WS=/path/to/KTAscendRL
: "${CKPT_HF:?set CKPT_HF=.../global_step_N/actor/huggingface}"
: "${MODEL_NAME:?set MODEL_NAME}"
python - "$CKPT_HF" <<'PYEOS' || true
import json,sys
for f in ("config.json","generation_config.json"):
    p=f"{sys.argv[1]}/{f}"
    try:
        d=json.load(open(p)); d["eos_token_id"]=151645; json.dump(d,open(p,"w"),indent=2); print("eos patched",f)
    except Exception as e: print("eos skip",f,e)
PYEOS
# FAST=1 => fixed 64-problem stratified subset (30 hard/20 med/14 easy) + 16k tokens => ~35min model-
# selection eval instead of ~hours full v5+v6. Use FAST for iteration; full (FAST unset) only for headline.
if [ "${FAST:-0}" = "1" ]; then
  EXTRA_ENV="LCB_LOCAL_PATH=$WS/data/evalscope_lcb_fast LCB_MAX_TOKENS=${LCB_MAX_TOKENS:-16384}"
else
  EXTRA_ENV="LCB_MAX_TOKENS=${LCB_MAX_TOKENS:-30720}"
fi
env $EXTRA_ENV MODEL_PATH="$CKPT_HF" MODEL_NAME="$MODEL_NAME" \
LCB_SUBSETS="${LCB_SUBSETS:-official_v5_20240801_20250131,official_v6_20250201_20250531}" \
LCB_TEMPERATURE=0.7 \
bash "$WS/scripts/submit_eval_lcb_one_ckpt.sh"
echo "EVAL_RL_CKPT_DONE $MODEL_NAME (FAST=${FAST:-0})"
