#!/usr/bin/env bash
# Positive-control PILOT: Qwen2.5-7B-Instruct (1M weights, DCA disabled so it loads
# on vLLM-Ascend) + KodCode/coder1 data + code_r1 functional-test reward.
# Purpose: decide "stack vs model" — does a published-style CodeR1 recipe lift LCB
# on this Megatron/MindSpeed + vLLM-Ascend stack? If yes, Qwen3-8B-Base is the
# bottleneck; if flat, the stack has a deeper issue.
#
# Submit knobs kept identical to the verified smoke (cr25-nodca-kod-smk) except:
#   TRAIN_MAX_SAMPLES 512 -> 4096, TOTAL_TRAINING_STEPS 20 -> 100,
#   SAVE_FREQ 20 -> 50, TEST_FREQ 10 -> 25.
set -euo pipefail

WS=/path/to/KTAscendRL
NAME="${NAME:-cr25-nodca-kod-pilot}"
EXP="${EXP:-cr25-nodca-kod-pilot-0607}"

CMD="cd $WS && \
MODEL_SIZE=8b \
MODEL_PATH=$WS/models/Qwen2.5-7B-Instruct-1M-nodca \
MODEL_LABEL=qwen25-7b-nodca \
EXP_NAME=$EXP \
CODE_RL_DATA_DIR=$WS/data/kodcode_coder1_refined \
REWARD_SCRIPT=$WS/scripts/kodcode_code_r1_reward.py \
CODE_R1_PROMPT=1 \
TRAIN_MAX_SAMPLES=4096 VAL_MAX_SAMPLES=128 \
TOTAL_TRAINING_STEPS=100 \
TRAIN_BATCH_SIZE=8 PPO_MINI_BATCH_SIZE=8 ROLLOUT_N=8 \
MAX_PROMPT_LENGTH=2048 MAX_RESPONSE_LENGTH=4096 \
ROLLOUT_MAX_MODEL_LEN=6144 ROLLOUT_MAX_NUM_BATCHED_TOKENS=8192 \
ROLLOUT_MAX_NUM_SEQS=16 ROLLOUT_GPU_MEMORY_UTILIZATION=0.6 \
ACTOR_LR=5e-7 \
REWARD_MAX_CASES=100000 REWARD_PARALLEL=8 \
SAVE_FREQ=50 TEST_FREQ=25 SKIP_FINAL_VALIDATION=1 \
CLUSTER_RUN=1 bash scripts/submit_code_rl_megatron.sh"

echo "Submitting pilot: $NAME / $EXP"
echo "CMD head: ${CMD:0:100}"
tp task submit --name "$NAME" --dc 19 --image 346 \
  --cpu 64 --mem 512 --gpu 4 --replicas 1 --max-run-seconds 32400 -y \
  --cmd "$CMD"
