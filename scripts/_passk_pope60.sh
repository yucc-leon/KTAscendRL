#!/usr/bin/env bash
# Pass@K diagnostic: POPE step60 on full v6, K samples @ high temperature.
# Question this answers: on the v6 problems we currently FAIL (the 0/N death-knot),
# is Pass@K >> Pass@1 (diversity/convergence bottleneck → diversity-SFT/MGPO justified)
# or Pass@K ~= 0 (capability gap → solution-conditioned distillation必需)?
# Runs on 4 NPU (2 backends x TP2). Post-process computes Pass@1..K from per-sample reviews.
set -euo pipefail
WS=/path/to/KTAscendRL
export MODEL_PATH="$WS/checkpoints/cr8b-rl-pope-step200-0618/global_step_60/actor/huggingface"
export MODEL_NAME="${MODEL_NAME:-passk-pope60-v6-k${LCB_REPEATS:-16}}"
# --- 4-card serve: 2 backends x TP2 (not the 8-card default) ---
export DEVICE_GROUPS="${DEVICE_GROUPS:-0,1;2,3}"
export TENSOR_PARALLEL_SIZE="${TENSOR_PARALLEL_SIZE:-2}"
export SERVE_PROFILE="${SERVE_PROFILE:-long}"
export MAX_MODEL_LEN="${MAX_MODEL_LEN:-28672}"
# --- Pass@K sampling: high temp/top_p to probe reachable solution diversity ---
export LCB_SUBSETS="${LCB_SUBSETS:-official_v6_20250201_20250531}"
export LCB_REPEATS="${LCB_REPEATS:-16}"
export LCB_TEMPERATURE="${LCB_TEMPERATURE:-1.0}"
export LCB_TOP_P="${LCB_TOP_P:-0.95}"
export LCB_TOP_K="${LCB_TOP_K:-40}"
export LCB_MAX_TOKENS="${LCB_MAX_TOKENS:-24576}"
export LCB_EVAL_BATCH_SIZE="${LCB_EVAL_BATCH_SIZE:-16}"
export LCB_API_TIMEOUT="${LCB_API_TIMEOUT:-2400}"
echo "PASSK_PLAN model=$MODEL_NAME K=$LCB_REPEATS temp=$LCB_TEMPERATURE top_p=$LCB_TOP_P max_tok=$LCB_MAX_TOKENS cards=$DEVICE_GROUPS"
bash "$WS/scripts/submit_eval_lcb_one_ckpt.sh"
echo "PASSK_EVAL_DONE $MODEL_NAME"
