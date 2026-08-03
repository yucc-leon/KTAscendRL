#!/usr/bin/env bash
# cr25 CORRECTION: Qwen3-8B-Base cold-start SFT on 3-protocol-conditional data
# (A:B:C balanced). SAME ms-swift recipe as the failing monoculture run
# (full FT, lr 1e-5, 3ep, max_len 8192, template qwen3). ONLY changed variable =
# protocol diversity of the data. Saves only the final checkpoint (disk hygiene).
set -euo pipefail
WS=/path/to/KTAscendRL
BASE="${BASE:-/sharedata/models/Qwen/Qwen3-8B-Base}"
DATA="${DATA:-$WS/data/cr25_correction/train.jsonl}"
OUT="${OUT:-$WS/output/sft/cr25_correction}"
NAME="${NAME:-cr25-correction-sft}"
GPU="${GPU:-4}"   # NPU = 2 x GPU -> 8 NPU (NPROC_PER_NODE=8)

CMD="cd $WS && MODEL_PATH='$BASE' \
MODEL_TYPE=qwen3 TEMPLATE=qwen3 \
TRAIN_DATA='$DATA' RAW_DATA='$DATA' \
OUTPUT_DIR='$OUT' \
NUM_TRAIN_EPOCHS=3 MAX_LENGTH=8192 \
SAVE_STEPS=100000 \
NPROC_PER_NODE=8 ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 \
bash $WS/scripts/run_qwen3_8b_sft.sh"

echo "Submitting CORRECTION SFT: $NAME  base=$BASE  data=$DATA  out=$OUT  gpu=$GPU"
tp task submit --name "$NAME" --dc 19 --image 346 \
  --cpu 48 --mem 384 --gpu "$GPU" --replicas 1 --max-run-seconds 28800 -y \
  --cmd "$CMD"
