#!/usr/bin/env bash
# cr25: Qwen2.5-7B-Base cold-start SFT — SAME recipe as the Qwen3-8B cold-start
# that scored fast-v6 0.0312 (ms-swift run_qwen3_8b_sft.sh: full FT, lr 1e-5,
# 3 epochs, max_len 8192, per_dev_bs 1, grad_accum 8, zero3, 8 NPU). Only the
# base + model_type/template + data-output path change. Reuses the SAME 11k
# coldstart_train.jsonl. Submitted as a tp pod (--gpu 4 => 8 NPU).
set -euo pipefail
WS=/path/to/KTAscendRL
BASE="${BASE:-/sharedata/zzt/models/Qwen/Qwen2.5-7B}"
DATA="${DATA:-$WS/data/pope/coldstart_train.jsonl}"
OUT="${OUT:-$WS/output/sft/cr25_coldstart}"
NAME="${NAME:-cr25-coldstart-sft}"
GPU="${GPU:-4}"   # NPU = 2 x GPU -> 8 NPU (NPROC_PER_NODE=8)

# Identical hyperparams to the Qwen3 cold-start; only model_type/template + base differ.
CMD="cd $WS && MODEL_PATH='$BASE' \
MODEL_TYPE=qwen2 TEMPLATE=qwen2_5 \
TRAIN_DATA='$DATA' RAW_DATA='$DATA' \
OUTPUT_DIR='$OUT' \
NUM_TRAIN_EPOCHS=3 MAX_LENGTH=8192 \
NPROC_PER_NODE=8 ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 \
bash $WS/scripts/run_qwen3_8b_sft.sh"

echo "Submitting cold-start SFT: $NAME  base=$BASE  data=$DATA  out=$OUT  gpu=$GPU"
tp task submit --name "$NAME" --dc 19 --image 346 \
  --cpu 48 --mem 384 --gpu "$GPU" --replicas 1 --max-run-seconds 28800 -y \
  --cmd "$CMD"
