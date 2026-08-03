#!/usr/bin/env bash
# cr25 cross-base validation — Step 1: CLEAN cold-start SFT on Qwen2.5-7B-Base
# using the corrected 3-protocol data (same as the Qwen3 correction run), rendered
# with the Qwen2.5 template. ms-swift, HF-native. Saves only the final checkpoint.
set -euo pipefail
WS=/path/to/KTAscendRL
BASE="${BASE:-/sharedata/zzt/models/Qwen/Qwen2.5-7B}"
DATA="${DATA:-$WS/data/cr25_correction/train.jsonl}"
OUT="${OUT:-$WS/output/sft/cr25_correction_qwen25}"
NAME="${NAME:-cr25-correction-sft-q25}"
GPU="${GPU:-4}"   # NPU = 2 x GPU -> 8 NPU

CMD="cd $WS && MODEL_PATH='$BASE' \
MODEL_TYPE=qwen2 TEMPLATE=qwen2_5 \
TRAIN_DATA='$DATA' RAW_DATA='$DATA' \
OUTPUT_DIR='$OUT' \
NUM_TRAIN_EPOCHS=3 MAX_LENGTH=8192 \
SAVE_STEPS=100000 \
NPROC_PER_NODE=8 ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 \
bash $WS/scripts/run_qwen3_8b_sft.sh"

echo "Submitting Q2.5 correction SFT: $NAME base=$BASE data=$DATA out=$OUT gpu=$GPU"
tp task submit --name "$NAME" --dc 19 --image 346 \
  --cpu 48 --mem 384 --gpu "$GPU" --replicas 1 --max-run-seconds 28800 -y \
  --cmd "$CMD"
