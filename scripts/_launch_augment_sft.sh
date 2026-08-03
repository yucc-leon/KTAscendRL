#!/bin/bash
# Anti-overfit SFT on the skill-rich augmentation corpus (augA originals + augA-on-B-variants).
# Lessons baked in (see docs/coderl_recipe_lessons): small corpus => FEW packed docs => 1 epoch,
# LOW LR, save often + pick ckpt by FORMAT health (not loss). Do NOT scale epochs to a tiny set.
#
# Submit:  tp task submit --name cr8b-augsft --image 346 --dc 19 --gpu 4 --cpu 64 --mem 512 \
#            --max-run-seconds 18000 -y --cmd "cd <WS> && bash scripts/_launch_augment_sft.sh"
set -uo pipefail
WS=/path/to/KTAscendRL
export EXP_NAME="${EXP_NAME:-cr8b-augsft-cont-step200-0617}"
export DATA_PREFIX="${DATA_PREFIX:-$WS/data/augment_sft/aug}"
# CONTINUE-train from the best RL model step200 (v6=0.313, mcore tp1pp2 from HF convert) — the SFT base
# l4hl-2000 was deleted; step200 is our best surviving model. Tests: does skill-rich/hard-focused aug
# data lift the current best? 1 epoch low LR to avoid clobbering the RL-tuned policy.
export CKPT_LOAD_DIR="${CKPT_LOAD_DIR:-$WS/models/rl_step200-mcore-tp1pp2}"
# 209 packed docs (16K). 1 epoch @ GBS8 = ceil(209/8) = 27 iters. Save 3x to pick by format health.
export GBS="${GBS:-8}"
export TRAIN_ITERS="${TRAIN_ITERS:-27}"
export SAVE_INTERVAL="${SAVE_INTERVAL:-9}"
export PACK="${PACK:-1}"
# low LR: continuing an already-SFT'd model — don't clobber it (anti-overfit lesson).
export LR="${LR:-1.0e-6}"; export MIN_LR="${MIN_LR:-1.0e-7}"
export WARMUP="${WARMUP:-0.1}"
echo "AUG SFT (continue from $CKPT_LOAD_DIR): EXP=$EXP_NAME DATA=$DATA_PREFIX GBS=$GBS ITERS=$TRAIN_ITERS SAVE=$SAVE_INTERVAL LR=$LR"
bash "$WS/scripts/sft_l1_qwen3_8b.sh"
