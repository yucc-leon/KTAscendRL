#!/usr/bin/env bash
# cr25 experiment: submit a FAST-64 LCB v6 eval pod for a given HF model dir.
# Reuses _eval_rl_ckpt.sh (patches eos->151645, serves TP2, runs LCB fast subset).
# Usage:
#   CKPT_HF=models/cr25-qwen25-7b-base-evalsrc MODEL_NAME=cr25-base-fast \
#     bash scripts/submit_cr25_eval.sh
set -euo pipefail
WS=/path/to/KTAscendRL
BISHENG=/usr/local/Ascend/cann-8.5.0/aarch64-linux/bin/bisheng
: "${CKPT_HF:?set CKPT_HF=<HF model dir, absolute or relative to WS>}"
: "${MODEL_NAME:?set MODEL_NAME=<eval label>}"
SUBSETS="${LCB_SUBSETS:-official_v6_20250201_20250531}"
GPU="${GPU:-2}"   # NPU = 2 x GPU -> 4 NPU (2 TP2 backends)
NAME="${NAME:-$MODEL_NAME}"
# resolve CKPT_HF to absolute
case "$CKPT_HF" in /*) ABS="$CKPT_HF";; *) ABS="$WS/$CKPT_HF";; esac

CMD="cd $WS && export CC=$BISHENG CXX=$BISHENG \
&& export TRITON_CACHE_DIR=$WS/.cache/cr25eval/triton VLLM_CACHE_ROOT=$WS/.cache/cr25eval/vllm \
&& mkdir -p \$TRITON_CACHE_DIR \$VLLM_CACHE_ROOT \
&& FAST=1 CKPT_HF='$ABS' MODEL_NAME='$MODEL_NAME' \
LCB_SUBSETS='$SUBSETS' DEVICE_GROUPS='0,1;2,3' TENSOR_PARALLEL_SIZE=2 \
bash $WS/scripts/_eval_rl_ckpt.sh"

echo "Submitting eval: name=$NAME model=$MODEL_NAME ckpt=$ABS subsets=$SUBSETS gpu=$GPU"
tp task submit --name "$NAME" --dc 19 --image 346 \
  --cpu 48 --mem 384 --gpu "$GPU" --replicas 1 --max-run-seconds 14400 -y \
  --cmd "$CMD"
