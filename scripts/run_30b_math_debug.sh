#!/bin/bash
# ============================================================================
# 30B-A3B Math RL 调试脚本
#
# 用途：在 16 NPU 机器上快速调试 Qwen3-30B-A3B-Instruct-2507 的 Math RL 训练
# 前置条件：
#   - 16 NPU (die) 可用
#   - conda 环境 verl-rl-train 已就绪
#   - 模型已下载到 /path/to/workspace/models/Qwen3-30B-A3B-Instruct-2507
#   - 数据已准备好 data/math/train.parquet
#
# 用法：
#   bash scripts/run_30b_math_debug.sh
#
# 调试策略：
#   Phase 1: 先跑 1 step 验证能跑通（小 batch，保守内存）
#   Phase 2: 逐步放大 batch / rollout_n / gpu_mem
# ============================================================================
set -euo pipefail

SHAREDATA="/path/to/workspace"
WORKSPACE="$SHAREDATA/workspace/KTAscendRL"
CONDA_ENV="$SHAREDATA/miniforge3/envs/verl-rl-train"
PYTHON="$CONDA_ENV/bin/python"
MODEL_PATH="$SHAREDATA/models/Qwen3-30B-A3B-Instruct-2507"
LOG_DIR="$WORKSPACE/logs"
CKPT_PATH="$WORKSPACE/checkpoints/math_rl_30b_debug_$(date +%m%d_%H%M)"

mkdir -p "$LOG_DIR" "$CKPT_PATH"

# ── CANN 环境 ──
set +eu
source /usr/local/Ascend/ascend-toolkit/set_env.sh 2>/dev/null || true
source /usr/local/Ascend/nnal/atb/set_env.sh 2>/dev/null || true
source /usr/local/Ascend/nnal/asdsip/set_env.sh 2>/dev/null || true
set -eu

export PATH="$CONDA_ENV/bin:$SHAREDATA/miniforge3/bin:$PATH"

# ── NPU 环境变量 ──
export VLLM_ATTENTION_BACKEND=XFORMERS
export VLLM_ASCEND_ENABLE_NZ=0
export HYDRA_FULL_ERROR=1
export RAY_DEDUP_LOGS=0
export PYTHONUNBUFFERED=1
export ASCEND_LAUNCH_BLOCKING=0
export ASCEND_GLOBAL_EVENT_ENABLE=0
export ASCEND_SLOG_PRINT_TO_STDOUT=0
export ASCEND_GLOBAL_LOG_LEVEL=3
export HCCL_CONNECT_TIMEOUT=600
export HCCL_EXEC_TIMEOUT=600
export HCCL_IF_BASE_PORT=64033
export HCCL_OP_EXPANSION_MODE=AIV
export CUDA_DEVICE_MAX_CONNECTIONS=1

# ── 缓存目录 ──
export RAY_TMPDIR="$SHAREDATA/.ray"
export HF_HOME="$WORKSPACE/.cache/huggingface"
export WANDB_DIR="$WORKSPACE/logs"
export TMPDIR="/tmp"
mkdir -p "$RAY_TMPDIR" "$HF_HOME"

# wandb offline（调试阶段不需要上传）
export WANDB_MODE=offline

# 确保 NNAL 在 LD_LIBRARY_PATH 里
if ! echo "${LD_LIBRARY_PATH:-}" | grep -q "nnal"; then
    export LD_LIBRARY_PATH="/usr/local/Ascend/nnal/atb/latest/atb/cxx_abi_1/lib:/usr/local/Ascend/nnal/atb/latest/atb/lib:${LD_LIBRARY_PATH:-}"
fi

# ── 检测 NPU 数量 ──
N_GPUS=""
if command -v npu-smi >/dev/null 2>&1; then
    N_GPUS=$(npu-smi info 2>/dev/null | grep -c "Ascend910" || echo "0")
fi
if [ -z "$N_GPUS" ] || [ "$N_GPUS" -eq 0 ] 2>/dev/null; then
    N_GPUS=$(ls -d /dev/davinci[0-9]* 2>/dev/null | wc -l || echo "0")
fi
if [ -z "$N_GPUS" ] || [ "$N_GPUS" -eq 0 ] 2>/dev/null; then
    if [ -n "${ASCEND_RT_VISIBLE_DEVICES:-}" ]; then
        N_GPUS=$(echo "$ASCEND_RT_VISIBLE_DEVICES" | tr ',' '\n' | wc -l)
    fi
fi
if [ -z "$N_GPUS" ] || [ "$N_GPUS" -eq 0 ] 2>/dev/null; then
    N_GPUS=16
    echo "WARNING: Cannot detect NPU count, defaulting to $N_GPUS"
fi

echo "=========================================="
echo "  30B-A3B Math RL Debug"
echo "  NPUs:   $N_GPUS"
echo "  Model:  $MODEL_PATH"
echo "  Ckpt:   $CKPT_PATH"
echo "=========================================="

# ── 环境验证 ──
echo "Verifying environment..."
$PYTHON -c "
import torch; print(f'  torch {torch.__version__}')
import torch_npu; print(f'  torch_npu {torch_npu.__version__}')
import vllm; print(f'  vllm {vllm.__version__}')
import verl.trainer; print('  verl.trainer OK')
import ray; print(f'  ray {ray.__version__}')
print('  Environment OK')
"

# ── 验证模型存在 ──
if [ ! -d "$MODEL_PATH" ]; then
    echo "ERROR: Model not found at $MODEL_PATH"
    exit 1
fi
echo "Model size: $(du -sh "$MODEL_PATH" | cut -f1)"

# ── 数据路径 ──
MATH_DATA_DIR="$WORKSPACE/data/math"
EVAL_DATA="$WORKSPACE/data/eval/math_val.parquet"
REWARD_SCRIPT="$WORKSPACE/verl/verl/utils/reward_score/new_math_reward.py"

if [ ! -f "$MATH_DATA_DIR/train.parquet" ]; then
    echo "ERROR: Training data not found at $MATH_DATA_DIR/train.parquet"
    exit 1
fi

# ============================================================================
# 超参说明（30B-A3B MoE 模型）
#
# MoE 特点：总参 30B，激活参数 3B，64 experts，top-8 routing
# 内存特点：权重大（57GB），但前向/反向计算量接近 3B 模型
#
# TP=4：MoE 推理需要更大 TP 来分摊 expert 权重
# FSDP param_offload + optimizer_offload：30B 权重训练需要 offload
# gpu_memory_utilization=0.6：MoE expert 权重多，给 KV cache 留余量
# micro_batch_size=2：保守起步，避免 OOM
# rollout_n=4：先少采样，跑通后再加到 8
# train_batch_size=128：16 卡可以支撑
# ============================================================================

# ── 可调参数（方便调试时快速修改）──
INFER_TP=4              # 推理 tensor parallel（MoE 需要 4）
BATCH=128               # 全局 batch size
MINI_BATCH=128          # PPO mini batch
MICRO_BS=2              # 每卡 micro batch（保守）
GPU_MEM=0.6             # vllm GPU 内存占比（MoE 留余量）
ROLLOUT_N=4             # 每个 prompt 采样数（先少后多）
MAX_PROMPT=512          # 最大 prompt 长度
MAX_RESP=1024           # 最大 response 长度
MAX_MODEL_LEN=2048      # vllm max_model_len
LR=1e-6                 # 学习率
TOTAL_EPOCHS=1          # 调试只跑 1 epoch
SAVE_FREQ=999           # 调试不保存 checkpoint
TEST_FREQ=999           # 调试不跑 eval

EXP="math_rl_30b_debug_$(date +%m%d_%H%M)"
LOGFILE="$LOG_DIR/${EXP}.log"

echo "=========================================="
echo "  Hyperparameters:"
echo "    INFER_TP=$INFER_TP  BATCH=$BATCH  MINI_BATCH=$MINI_BATCH"
echo "    MICRO_BS=$MICRO_BS  GPU_MEM=$GPU_MEM  ROLLOUT_N=$ROLLOUT_N"
echo "    MAX_PROMPT=$MAX_PROMPT  MAX_RESP=$MAX_RESP  MAX_MODEL_LEN=$MAX_MODEL_LEN"
echo "    N_GPUS=$N_GPUS  param_offload=True  optimizer_offload=True"
echo "  Log: $LOGFILE"
echo "=========================================="

# ── 清理残留 Ray ──
echo "Stopping any existing Ray instances..."
ray stop --force 2>/dev/null || true
sleep 2

# ── 启动训练 ──
echo "$(date '+%F %T') Starting 30B-A3B Math RL training..."

$PYTHON -m verl.trainer.main_ppo \
    algorithm.adv_estimator=grpo \
    data.train_files="$MATH_DATA_DIR/train.parquet" \
    data.val_files="$EVAL_DATA" \
    data.train_batch_size=$BATCH \
    data.max_prompt_length=$MAX_PROMPT \
    data.max_response_length=$MAX_RESP \
    data.filter_overlong_prompts=True \
    data.truncation='error' \
    custom_reward_function.path="$REWARD_SCRIPT" \
    custom_reward_function.name=compute_score \
    actor_rollout_ref.model.path=$MODEL_PATH \
    actor_rollout_ref.actor.optim.lr=$LR \
    actor_rollout_ref.actor.optim.lr_warmup_steps=10 \
    actor_rollout_ref.model.use_remove_padding=False \
    actor_rollout_ref.actor.ppo_mini_batch_size=$MINI_BATCH \
    actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=$MICRO_BS \
    actor_rollout_ref.actor.use_kl_loss=True \
    actor_rollout_ref.actor.entropy_coeff=0 \
    actor_rollout_ref.actor.kl_loss_coef=0.001 \
    actor_rollout_ref.actor.kl_loss_type=low_var_kl \
    actor_rollout_ref.model.enable_gradient_checkpointing=True \
    actor_rollout_ref.actor.fsdp_config.param_offload=True \
    actor_rollout_ref.actor.fsdp_config.optimizer_offload=True \
    actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=$MICRO_BS \
    actor_rollout_ref.rollout.tensor_model_parallel_size=$INFER_TP \
    actor_rollout_ref.rollout.name=vllm \
    actor_rollout_ref.rollout.gpu_memory_utilization=$GPU_MEM \
    actor_rollout_ref.rollout.n=$ROLLOUT_N \
    actor_rollout_ref.rollout.enable_chunked_prefill=False \
    actor_rollout_ref.rollout.max_model_len=$MAX_MODEL_LEN \
    actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=$MICRO_BS \
    actor_rollout_ref.ref.fsdp_config.param_offload=True \
    algorithm.use_kl_in_reward=False \
    trainer.critic_warmup=0 \
    trainer.logger='["console"]' \
    trainer.project_name="verl_math_rl" \
    trainer.experiment_name=$EXP \
    trainer.default_local_dir=$CKPT_PATH \
    trainer.val_before_train=False \
    trainer.n_gpus_per_node=$N_GPUS \
    trainer.nnodes=1 \
    trainer.save_freq=$SAVE_FREQ \
    trainer.test_freq=$TEST_FREQ \
    trainer.total_epochs=$TOTAL_EPOCHS \
    trainer.device=npu 2>&1 | tee "$LOGFILE"

echo "$(date '+%F %T') Done. Log: $LOGFILE"
