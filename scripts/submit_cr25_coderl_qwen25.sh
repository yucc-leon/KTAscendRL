#!/usr/bin/env bash
# cr25 cross-base — Step 2: GRPO code-RL on the Qwen2.5-7B cold-start checkpoint.
# Reuses the Qwen3 0.313 code-RL pipeline (verl + mbridge online HF->mcore +
# vllm-ascend rollout + SandboxFusion reward + difficulty-tiered pool).
# verl auto-derives Qwen2 arch (qkv-bias on, qk-layernorm off, rope) and eos/stop
# from the checkpoint's tokenizer/generation_config -> the ckpt MUST already carry
# ChatML eos (config 151645, generation_config [151645,151643]); patched before submit.
# Algorithm: GRPO, no-KL (USE_KL_LOSS=False), clip-high 0.28.
set -euo pipefail
WS=/path/to/KTAscendRL
: "${MODEL_PATH:?set MODEL_PATH=<qwen2.5-7b coldstart HF ckpt, eos-patched>}"
NAME="${NAME:-cr25-q25-coderl}"
EXP="${EXP:-cr25-q25-coderl-$(date +%m%d_%H%M)}"
DATA="${CODE_RL_DATA_DIR:-$WS/data/code_rl_curriculum}"
STEPS="${TOTAL_TRAINING_STEPS:-60}"
GPU="${GPU:-4}"   # NPU = 2 x GPU -> 8 NPU
BISHENG=/usr/local/Ascend/cann-8.5.0/aarch64-linux/bin/bisheng

# CC=bisheng (CANN clang-15) is the graph-mode enabler: without it the vllm-ascend
# rollout ACL graph capture fails (AclmdlRICaptureEnd 507903, stream capture invalidated).
CMD="cd $WS && export CC=$BISHENG CXX=$BISHENG \
&& export TRITON_CACHE_DIR=$WS/.cache/cr25rl/triton VLLM_CACHE_ROOT=$WS/.cache/cr25rl/vllm \
&& mkdir -p \$TRITON_CACHE_DIR \$VLLM_CACHE_ROOT \
&& MODEL_SIZE=8b \
MODEL_PATH='$MODEL_PATH' MODEL_LABEL=qwen25-7b-cs \
EXP_NAME=$EXP \
CODE_RL_DATA_DIR='$DATA' \
REWARD_SCRIPT=$WS/scripts/code_rl_reward.py \
USE_KL_LOSS=False CLIP_RATIO_HIGH=0.28 \
ROLLOUT_ENFORCE_EAGER=${ROLLOUT_ENFORCE_EAGER:-True} \
TOTAL_TRAINING_STEPS=$STEPS TOTAL_EPOCHS=1 \
VAL_BEFORE_TRAIN=True TEST_FREQ=${TEST_FREQ:-10} SAVE_FREQ=${SAVE_FREQ:-30} \
LOG_VAL_GENERATIONS=20 \
CLUSTER_RUN=1 bash scripts/submit_code_rl_megatron.sh"

echo "Submitting Q2.5 code-RL: $NAME exp=$EXP model=$MODEL_PATH data=$DATA steps=$STEPS gpu=$GPU"
tp task submit --name "$NAME" --dc 19 --image 346 \
  --cpu 64 --mem 512 --gpu "$GPU" --replicas 1 --max-run-seconds 64800 -y \
  --cmd "$CMD"
