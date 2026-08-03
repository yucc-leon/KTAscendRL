#!/bin/bash
# Ready-to-fire L4 SFT launch (10x data, ~14x tokens vs L3). Needs an 8-NPU node.
# Submit with:  tp task submit --name cr8b-l4-sft --image 346 --dc 19 --gpu 4 --cpu 64 --mem 512 \
#                 --max-run-seconds 36000 -y --cmd "cd <WS> && bash scripts/_launch_l4_sft.sh"
# Saves every 1500 iters -> checkpoints at ~0.4/0.8/1.2/1.7 epochs to plot v6-vs-SFT-tokens.
set -uo pipefail
WS=/path/to/KTAscendRL
export EXP_NAME="${EXP_NAME:-cr8b-l4-sft-mcore-0610}"
export DATA_PREFIX="${DATA_PREFIX:-$WS/data/coderl_l4_codemath_full/l4}"
export TRAIN_ITERS="${TRAIN_ITERS:-6000}"     # ~1.7 epoch over 57404 packed docs (GBS16); 3587 iters/epoch
export SAVE_INTERVAL="${SAVE_INTERVAL:-1500}" # checkpoints at 1500/3000/4500/6000
export PACK="${PACK:-1}"
export LR="${LR:-1.25e-6}"; export MIN_LR="${MIN_LR:-1.25e-7}"
echo "L4 SFT: EXP=$EXP_NAME DATA=$DATA_PREFIX ITERS=$TRAIN_ITERS SAVE=$SAVE_INTERVAL"
bash "$WS/scripts/sft_l1_qwen3_8b.sh"
