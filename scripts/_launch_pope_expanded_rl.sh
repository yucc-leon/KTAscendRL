#!/bin/bash
# POPE-EXPANDED RL: warm-start from POPE step60 (best, v6=0.3435) on the 5x-bigger
# dead-hard pool (412->2845 prefixes, train 6127 rows = 383 steps/epoch vs old 76).
# Fixes the step76 epoch-boundary churn: bigger pool + SAVE_FREQ 20->10 so progress
# persists before preemption. Fresh EXP_NAME (does NOT resume/touch the old POPE run).
WS=/path/to/KTAscendRL
STAGE="${STAGE:-l3}"
# A: warm-start init from POPE step60 HF (fresh optimizer, step 0)
WARM="${WARM:-$WS/checkpoints/cr8b-rl-pope-step200-0618/global_step_60/actor/huggingface}"
WANDB_API_KEY_FILE=/path/to/workspace/.wandb_api_key WANDB_PROXY='http://proxy.example.com:1080' \
MTP_ENABLE="${MTP_ENABLE:-True}" MTP_METHOD="${MTP_METHOD:-ngram}" \
MODEL_SIZE=8b MODEL_PATH="$WARM" MODEL_LABEL=popeexp \
EXP_NAME="${EXP_NAME:-cr8b-rl-pope-expanded-0622}" \
CODE_RL_DATA_DIR=$WS/data/code_rl_pope_l3_expanded \
REWARD_SCRIPT=$WS/scripts/lcb_code_fence_reward.py \
LCB_REWARD_REQUIRE_SINGLE_CODE_BLOCK=0 LCB_REWARD_FORMAT_SCORE=0 LCB_REWARD_BAD_FORMAT_SCORE=0 LCB_REWARD_FORBID_EXAMPLE_USAGE=0 \
USE_KL_LOSS=False KL_LOSS_COEF=0 CLIP_RATIO_HIGH=0.28 TRAIN_CP=4 \
TRAIN_MAX_SAMPLES=8192 VAL_MAX_SAMPLES=64 TOTAL_TRAINING_STEPS=250 \
TRAIN_BATCH_SIZE=16 PPO_MINI_BATCH_SIZE=16 ROLLOUT_N=8 \
MAX_PROMPT_LENGTH=2048 MAX_RESPONSE_LENGTH=16384 ACTOR_PPO_MAX_TOKEN_LEN_PER_GPU=16384 \
ACTOR_OPTIMIZER_OFFLOAD=True ROLLOUT_MAX_MODEL_LEN=18432 ROLLOUT_MAX_NUM_BATCHED_TOKENS=18432 \
ROLLOUT_MAX_NUM_SEQS=32 ROLLOUT_GPU_MEMORY_UTILIZATION=0.55 ACTOR_LR=1e-6 \
VAL_BEFORE_TRAIN=True SAVE_FREQ=10 TEST_FREQ=10 MAX_ACTOR_CKPT_TO_KEEP=8 \
SKIP_FINAL_VALIDATION=0 CLUSTER_RUN=1 bash $WS/scripts/submit_code_rl_megatron.sh
