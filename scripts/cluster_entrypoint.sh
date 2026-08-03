#!/bin/bash
# ============================================================================
# verl RL 训练集群入口脚本
#
# 支持三类任务：Math / Code / Agent
# 所有依赖已预装在 /sharedata 上，集群节点直接复用
#
# 必需环境变量：
#   RECIPE       - 要跑的 recipe:
#                  math_rl        - Math RL (无沙盒依赖)
#                  code_rl        - Code RL (需要 SandboxFusion)
#                  code_toolcall  - Code + Tool Call (需要 SandboxFusion)
#                  agent_retool   - Agent RL retool (需要 SandboxFusion)
#
# 可选环境变量：
#   MODEL_SIZE      - 模型大小: 0.6b / 4b / 8b / 30b (默认 4b)
#   CKPT_PATH       - checkpoint 保存路径 (默认自动生成)
#   SKIP_INSTALL     - 设为 1 跳过环境检查（默认 1，环境已预装）
#   SANDBOX_PORT     - SandboxFusion 端口 (默认 8080)
#   NO_SANDBOX       - 设为 1 跳过 SandboxFusion 启动（用 mock reward）
#
# 用法：
#   export RECIPE=math_rl MODEL_SIZE=4b
#   bash /path/to/KTAscendRL/scripts/cluster_entrypoint.sh
# ============================================================================
set -euo pipefail
trap 'cleanup; echo "[FAILED] line $LINENO (exit $?)" >&2' ERR

# ── 基础路径 ──
SHAREDATA="/path/to/workspace"
CONDA_BASE="$SHAREDATA/miniforge3"
WORKSPACE="$SHAREDATA/workspace/KTAscendRL"
MODELS_DIR="$SHAREDATA/models"
LOG_DIR="${LOG_DIR:-$WORKSPACE/logs}"
DATA_DIR="$WORKSPACE/data"
CKPT_BASE="$WORKSPACE/checkpoints"
SANDBOX_SRC="$WORKSPACE/SandboxFusion"

mkdir -p "$LOG_DIR" "$DATA_DIR" "$CKPT_BASE"

# 日志（如果从 submit 脚本调用，由 submit 脚本的 tee 管日志；直接运行时自己写日志）
LOGFILE="$LOG_DIR/${RECIPE}_$(date +%Y%m%d_%H%M%S).log"
if [ -t 1 ]; then
    # 直接在终端运行，自己 tee
    exec > >(tee -a "$LOGFILE") 2>&1
else
    # 被 submit 脚本调用（stdout 已被 pipe），只写文件不重复 tee
    exec >> "$LOGFILE" 2>&1
fi
echo "=========================================="
echo "$(date '+%F %T') Cluster Entrypoint Start"
echo "  Log: $LOGFILE"
echo "  Host: $(hostname)"
echo "=========================================="

# ── 参数 ──
RECIPE="${RECIPE:-math_rl}"
MODEL_SIZE="${MODEL_SIZE:-4b}"
SKIP_INSTALL="${SKIP_INSTALL:-1}"
SANDBOX_PORT="${SANDBOX_PORT:-8080}"
NO_SANDBOX="${NO_SANDBOX:-0}"
SANDBOX_PID=""

# 自动检测可用 NPU 数量（die 数，不是物理卡数）
N_GPUS=""
# 方法1: 数 npu-smi 输出的 Chip 行数（每行一个 die）
if command -v npu-smi >/dev/null 2>&1; then
    N_GPUS=$(npu-smi info 2>/dev/null | grep -c "Ascend910" || echo "0")
fi
# 方法2: 数设备文件
if [ -z "$N_GPUS" ] || [ "$N_GPUS" -eq 0 ] 2>/dev/null; then
    N_GPUS=$(ls -d /dev/davinci[0-9]* 2>/dev/null | wc -l || echo "0")
fi
# 方法3: ASCEND_RT_VISIBLE_DEVICES
if [ -z "$N_GPUS" ] || [ "$N_GPUS" -eq 0 ] 2>/dev/null; then
    if [ -n "${ASCEND_RT_VISIBLE_DEVICES:-}" ]; then
        N_GPUS=$(echo "$ASCEND_RT_VISIBLE_DEVICES" | tr ',' '\n' | wc -l)
    fi
fi
if [ -z "$N_GPUS" ] || [ "$N_GPUS" -eq 0 ] 2>/dev/null; then
    N_GPUS=4
    echo "WARNING: Cannot detect NPU count, defaulting to $N_GPUS"
fi

echo "=========================================="
echo "  RECIPE:      $RECIPE"
echo "  MODEL_SIZE:  $MODEL_SIZE"
echo "  N_GPUS:      $N_GPUS (auto-detected)"
echo "  WORKSPACE:   $WORKSPACE"
echo "=========================================="

# ── cleanup 函数：训练结束或失败时清理后台进程 ──
cleanup() {
    if [ -n "$SANDBOX_PID" ] && kill -0 "$SANDBOX_PID" 2>/dev/null; then
        echo "$(date '+%T') Stopping SandboxFusion (PID $SANDBOX_PID)..."
        kill "$SANDBOX_PID" 2>/dev/null || true
    fi
}
trap cleanup EXIT

# ── CANN ──
set +eu  # CANN set_env.sh 可能引用未定义变量
source /usr/local/Ascend/ascend-toolkit/set_env.sh 2>/dev/null || \
    source /usr/local/Ascend/ascend-toolkit/latest/bin/setenv.bash 2>/dev/null || true
source /usr/local/Ascend/nnal/atb/set_env.sh 2>/dev/null || true
source /usr/local/Ascend/nnal/asdsip/set_env.sh 2>/dev/null || true
set -eu

# 确保 Ray worker 子进程能继承 CANN 库路径
# Ray runtime_env 不会自动传递 LD_LIBRARY_PATH，需要显式 export
export LD_LIBRARY_PATH="${LD_LIBRARY_PATH:-}"
echo "LD_LIBRARY_PATH: ${LD_LIBRARY_PATH:0:200}..."
set -eu

# ============================================================================
# 环境准备（预装模式，只做 PATH 设置和验证）
# ============================================================================
ENV_NAME="verl-rl-train"
CONDA_ENV="$CONDA_BASE/envs/$ENV_NAME"
PYTHON="$CONDA_ENV/bin/python"
export PATH="$CONDA_ENV/bin:$CONDA_BASE/bin:$PATH"

echo "$(date '+%T') [STAGE] Verifying environment..."
# 诊断：检查 NNAL ATB 兼容性
echo "NNAL ATB so md5: $(md5sum /usr/local/Ascend/nnal/atb/latest/atb/cxx_abi_1/lib/libtbe_adapter.so 2>&1)"
echo "torch_npu ATB so md5: $(md5sum /path/to/workspace/miniforge3/envs/verl-rl-train/lib/python3.11/site-packages/torch_npu/lib/libop_plugin_atb.so 2>&1)"
$PYTHON -c "
from torch_npu.op_plugin.atb._atb_ops import _register_atb_extensions
_register_atb_extensions()
print('  ATB extensions: OK')
" 2>&1 || echo "  ATB extensions: FAILED (will try without ATB)"
$PYTHON -c "
import torch; print(f'  torch {torch.__version__}')
import torch_npu; print(f'  torch_npu {torch_npu.__version__}')
import vllm; print(f'  vllm {vllm.__version__}')
import verl.trainer; print('  verl.trainer OK')
import ray; print(f'  ray {ray.__version__}')
print('  Environment OK')
"

# ============================================================================
# NPU 环境变量
# ============================================================================
export VLLM_ATTENTION_BACKEND=XFORMERS
export VLLM_ASCEND_ENABLE_NZ=0
export HYDRA_FULL_ERROR=1
export RAY_DEDUP_LOGS=0
export PYTHONUNBUFFERED=1
export ASCEND_LAUNCH_BLOCKING=0
export ASCEND_GLOBAL_EVENT_ENABLE=0
export ASCEND_SLOG_PRINT_TO_STDOUT=0
export ASCEND_GLOBAL_LOG_LEVEL=3
export HCCL_CONNECT_TIMEOUT=1200
export HCCL_EXEC_TIMEOUT=1200

# 确保 Ray worker 子进程能找到 NNAL/ATB 库
echo "LD_LIBRARY_PATH (first 300 chars): ${LD_LIBRARY_PATH:0:300}"
if ! echo "${LD_LIBRARY_PATH:-}" | grep -q "nnal"; then
    echo "WARNING: NNAL not in LD_LIBRARY_PATH, adding manually"
    export LD_LIBRARY_PATH="/usr/local/Ascend/nnal/atb/latest/atb/cxx_abi_1/lib:/usr/local/Ascend/nnal/atb/latest/atb/lib:${LD_LIBRARY_PATH:-}"
fi
# Preload libmki.so — 不用 LD_PRELOAD（会破坏 Ray actor），用 Python ctypes 在 _atb_ops.py 里加载
# export LD_PRELOAD 已移除
export HCCL_IF_BASE_PORT=64033
export HCCL_OP_EXPANSION_MODE=AIV
export CUDA_DEVICE_MAX_CONNECTIONS=1

# 自动检测可用端口作为 master port
MASTER_PORT=$($PYTHON -c "
import socket
for port in range(29500, 30500):
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        s.bind(('', port))
        s.close()
        print(port)
        break
    except OSError:
        continue
" 2>/dev/null || echo 29500)
export MASTER_PORT
echo "MASTER_PORT: $MASTER_PORT (auto-detected free port)"

# ── 缓存目录重定向到 /sharedata（避免撑爆 ~/ 的 50GB）──
export RAY_TMPDIR="/path/to/workspace/.ray"
mkdir -p "$RAY_TMPDIR"
export RAY_OBJECT_STORE_MEMORY=$((50 * 1024 * 1024 * 1024))  # 50GB, 避免 Ray 默认占 30% 系统内存
export RAY_DISK_USAGE_THRESHOLD=0.99  # /sharedata 是 387TB 共享盘，95% 阈值太保守
export HF_HOME="$WORKSPACE/.cache/huggingface"
export WANDB_DIR="$WORKSPACE/logs"
export TMPDIR="/tmp"
mkdir -p "$RAY_TMPDIR" "$HF_HOME"

# ── wandb ──
export WANDB_API_KEY="${WANDB_API_KEY:-}"
if [ -n "$WANDB_API_KEY" ]; then
    export WANDB_MODE=online
    # wandb 需要代理访问外网，但不能影响本地 rollout/sandbox 通信
    # 设置代理 + NO_PROXY 排除本地地址
    PROXY_URL="http://proxy.example.com:1080"
    export http_proxy="$PROXY_URL"
    export https_proxy="$PROXY_URL"
    export HTTP_PROXY="$PROXY_URL"
    export HTTPS_PROXY="$PROXY_URL"
    export no_proxy="localhost,127.0.0.1,0.0.0.0,$(hostname),192.168.0.0/16,10.0.0.0/8"
    export NO_PROXY="$no_proxy"
    echo "wandb: online mode (proxy: $PROXY_URL, no_proxy: $no_proxy)"
else
    export WANDB_MODE=offline
    echo "wandb: offline mode (WANDB_API_KEY not set)"
fi

# ── 模型路径 ──
case $MODEL_SIZE in
    0.6b) DEFAULT_MODEL_PATH="$MODELS_DIR/Qwen3-0.6B" ;;
    4b)   DEFAULT_MODEL_PATH="$MODELS_DIR/Qwen3-4B-Instruct-2507" ;;
    8b)   DEFAULT_MODEL_PATH="$MODELS_DIR/Qwen3-8B" ;;
    30b)  DEFAULT_MODEL_PATH="$MODELS_DIR/Qwen3-30B-A3B-Instruct-2507" ;;
    *)    echo "Unknown MODEL_SIZE: $MODEL_SIZE"; exit 1 ;;
esac
MODEL_PATH="${MODEL_PATH:-$DEFAULT_MODEL_PATH}"

if [ ! -d "$MODEL_PATH" ]; then
    echo "ERROR: Model not found at $MODEL_PATH"
    exit 1
fi

CKPT_PATH="${CKPT_PATH:-$CKPT_BASE/${RECIPE}_${MODEL_SIZE}_$(date +%m%d_%H%M)}"
mkdir -p "$CKPT_PATH"

echo "=========================================="
echo "  Model:  $MODEL_PATH"
echo "  Ckpt:   $CKPT_PATH"
echo "=========================================="

# ============================================================================
# SandboxFusion 启动函数（Code / Agent 任务需要）
# ============================================================================
start_sandbox() {
    if [ "$NO_SANDBOX" = "1" ]; then
        echo "$(date '+%T') SandboxFusion skipped (NO_SANDBOX=1), using mock reward"
        return 0
    fi

    local SANDBOX_CONDA="$CONDA_BASE/envs/sandbox"
    local SANDBOX_RUNTIME_CONDA="$CONDA_BASE/envs/sandbox-runtime"
    local SANDBOX_PYTHON="$SANDBOX_CONDA/bin/python"

    if [ ! -d "$SANDBOX_SRC" ]; then
        echo "ERROR: SandboxFusion source not found at $SANDBOX_SRC"
        exit 1
    fi
    if [ ! -f "$SANDBOX_PYTHON" ]; then
        echo "ERROR: sandbox conda env not found at $SANDBOX_CONDA"
        exit 1
    fi

    # sandbox-runtime 的 Python 路径需要让 SandboxFusion 知道
    export SANDBOX_RUNTIME_PYTHON="$SANDBOX_RUNTIME_CONDA/bin/python"

    # 杀掉占用端口的旧进程
    fuser -k ${SANDBOX_PORT}/tcp 2>/dev/null || true
    sleep 1

    echo "$(date '+%T') [STAGE] Starting SandboxFusion on port $SANDBOX_PORT..."
    (
        cd "$SANDBOX_SRC"
        $SANDBOX_PYTHON -m uvicorn sandbox.server.server:app \
            --host 0.0.0.0 --port "$SANDBOX_PORT" \
            2>&1 | tee "$LOG_DIR/sandbox_$(date +%Y%m%d_%H%M%S).log"
    ) &
    SANDBOX_PID=$!
    echo "  SandboxFusion PID: $SANDBOX_PID"

    # 等待服务就绪（最多 120 秒）
    echo "  Waiting for SandboxFusion to be ready..."
    for i in $(seq 1 60); do
        if curl -s -o /dev/null -w "%{http_code}" "http://0.0.0.0:$SANDBOX_PORT/" 2>/dev/null | grep -q "200\|404\|405\|422"; then
            echo "  SandboxFusion ready (attempt $i)"
            return 0
        fi
        sleep 2
    done

    echo "WARNING: SandboxFusion may not be ready after 120s, continuing anyway..."
}

SANDBOX_URL="http://0.0.0.0:${SANDBOX_PORT}/common_evaluate_batch"

# ============================================================================
# 评测辅助函数：训练前/后自动跑 benchmark
# ============================================================================
run_eval() {
    local TASK=$1
    local LABEL=$2
    echo "$(date '+%T') [STAGE] Running eval: $TASK ($LABEL)"
    _EVAL_EMBEDDED=1 EVAL_TASK="$TASK" MODEL_PATH="$MODEL_PATH" EVAL_LABEL="$LABEL" \
        bash "$WORKSPACE/scripts/run_eval.sh" || \
        echo "WARNING: eval $TASK ($LABEL) failed, continuing..."
}

# ============================================================================
# Recipe 分发
# ============================================================================
case $RECIPE in

# ────────────────────────────────────────────────────────────────
# Math RL: 数学推理 RL（无沙盒依赖）
# ────────────────────────────────────────────────────────────────
math_rl)
    RECIPE_DIR="$WORKSPACE/cann-recipes-train/llm_rl/qwen2_5/verl_npu_demo"

    # 数据准备：用 verl 内置的 math_dataset.py
    MATH_DATA_DIR="$DATA_DIR/math"
    if [ ! -f "$MATH_DATA_DIR/train.parquet" ]; then
        echo "$(date '+%T') [STAGE] Preparing Math dataset..."
        mkdir -p "$MATH_DATA_DIR"
        # verl 源码里有 math_dataset.py
        VERL_SRC="$WORKSPACE/verl"
        MATH_SCRIPT="$VERL_SRC/examples/data_preprocess/math_dataset.py"
        if [ -f "$MATH_SCRIPT" ]; then
            $PYTHON "$MATH_SCRIPT" --local_dir "$MATH_DATA_DIR"
        else
            echo "ERROR: math_dataset.py not found at $MATH_SCRIPT"
            echo "Please prepare train.parquet and test.parquet in $MATH_DATA_DIR"
            exit 1
        fi
    fi

    # 复制 reward 函数到 verl 目录
    REWARD_DST="$WORKSPACE/verl/verl/utils/reward_score/new_math_reward.py"
    if [ ! -f "$REWARD_DST" ]; then
        mkdir -p "$(dirname $REWARD_DST)"
        cp "$RECIPE_DIR/new_math_reward.py" "$REWARD_DST"
    fi

    # 超参（参考 run_qwen2_5_1_5b.sh，适配可变卡数和模型）
    case $MODEL_SIZE in
        0.6b) INFER_TP=1; BATCH=256; MINI_BATCH=256; MICRO_BS=8; PARAM_OFFLOAD=False; OPT_OFFLOAD=False; GPU_MEM=0.8; ROLLOUT_N=8 ;;
        4b)   INFER_TP=2; BATCH=256; MINI_BATCH=256; MICRO_BS=4; PARAM_OFFLOAD=False; OPT_OFFLOAD=False; GPU_MEM=0.5; ROLLOUT_N=4 ;;
        8b)   INFER_TP=2; BATCH=128; MINI_BATCH=128; MICRO_BS=2; PARAM_OFFLOAD=False; OPT_OFFLOAD=False; GPU_MEM=0.8; ROLLOUT_N=8 ;;
        30b)  INFER_TP=4; BATCH=128; MINI_BATCH=128; MICRO_BS=2; PARAM_OFFLOAD=True;  OPT_OFFLOAD=True;  GPU_MEM=0.6; ROLLOUT_N=4 ;;
        *)    INFER_TP=2; BATCH=128; MINI_BATCH=128; MICRO_BS=2; PARAM_OFFLOAD=False; OPT_OFFLOAD=False; GPU_MEM=0.8; ROLLOUT_N=8 ;;
    esac
    MAX_PROMPT=512; MAX_RESP=1024

    # steps/epoch: 7500/BATCH. 每 epoch 测 4 次，每 epoch 存 1 次
    STEPS_PER_EPOCH=$(( 7500 / BATCH ))
    TEST_FREQ=$(( STEPS_PER_EPOCH / 4 ))
    SAVE_FREQ=$STEPS_PER_EPOCH
    [ "$TEST_FREQ" -lt 1 ] && TEST_FREQ=1

    EXP="math_rl_${MODEL_SIZE}_$(date +%m%d_%H%M)"

    echo "$(date '+%T') [STAGE] Starting Math RL: $EXP"

    $PYTHON -m verl.trainer.main_ppo \
        algorithm.adv_estimator=grpo \
        data.train_files="$MATH_DATA_DIR/train.parquet" \
        data.val_files="$DATA_DIR/eval/math_val.parquet" \
        data.train_batch_size=$BATCH \
        data.max_prompt_length=$MAX_PROMPT \
        data.max_response_length=$MAX_RESP \
        data.filter_overlong_prompts=True \
        data.truncation='error' \
        custom_reward_function.path="$REWARD_DST" \
        custom_reward_function.name=compute_score \
        actor_rollout_ref.model.path=$MODEL_PATH \
        actor_rollout_ref.actor.optim.lr=1e-6 \
        actor_rollout_ref.actor.optim.lr_warmup_steps=10 \
        actor_rollout_ref.model.use_remove_padding=False \
        actor_rollout_ref.actor.ppo_mini_batch_size=$MINI_BATCH \
        actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=$MICRO_BS \
        actor_rollout_ref.actor.use_kl_loss=True \
        actor_rollout_ref.actor.entropy_coeff=0 \
        actor_rollout_ref.actor.kl_loss_coef=0.001 \
        actor_rollout_ref.actor.kl_loss_type=low_var_kl \
        actor_rollout_ref.model.enable_gradient_checkpointing=True \
        actor_rollout_ref.actor.fsdp_config.param_offload=$PARAM_OFFLOAD \
        actor_rollout_ref.actor.fsdp_config.optimizer_offload=$OPT_OFFLOAD \
        actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=$MICRO_BS \
        actor_rollout_ref.rollout.tensor_model_parallel_size=$INFER_TP \
        actor_rollout_ref.rollout.name=vllm \
        actor_rollout_ref.rollout.gpu_memory_utilization=$GPU_MEM \
        actor_rollout_ref.rollout.n=$ROLLOUT_N \
        actor_rollout_ref.rollout.enable_chunked_prefill=False \
        actor_rollout_ref.rollout.max_model_len=2048 \
        actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=$MICRO_BS \
        actor_rollout_ref.ref.fsdp_config.param_offload=True \
        algorithm.use_kl_in_reward=False \
        trainer.critic_warmup=0 \
        trainer.logger='["console","tensorboard","wandb"]' \
        trainer.project_name="verl_math_rl" \
        trainer.experiment_name=$EXP \
        trainer.default_local_dir=$CKPT_PATH \
        trainer.val_before_train=True \
        trainer.n_gpus_per_node=$N_GPUS \
        trainer.nnodes=1 \
        trainer.save_freq=$SAVE_FREQ \
        trainer.test_freq=$TEST_FREQ \
        trainer.total_epochs=10 \
        trainer.device=npu
    ;;

# ────────────────────────────────────────────────────────────────
# Code RL: 单轮代码生成 RL (SandboxFusion)
# ────────────────────────────────────────────────────────────────
code_rl)
    RECIPE_DIR="$WORKSPACE/cann-recipes-train/agent_rl/qwen2_code_rl"

    # 启动 SandboxFusion
    start_sandbox

    # 数据
    if [ ! -f "$DATA_DIR/code_rl/train.parquet" ]; then
        echo "$(date '+%T') [STAGE] Building Code RL dataset..."
        mkdir -p "$DATA_DIR/code_rl"
        $PYTHON "$WORKSPACE/scripts/build_dataset_local.py" || \
            $PYTHON "$RECIPE_DIR/build_dataset.py"
        mv -f train.parquet validation.parquet validation.jsonl "$DATA_DIR/code_rl/" 2>/dev/null || true
    fi

    # 超参
    case $MODEL_SIZE in
        4b)  INFER_TP=1; GPU_MEM=0.5; GS=4; PARAM_OFFLOAD=False; OPT_OFFLOAD=False ;;
        30b) INFER_TP=4; GPU_MEM=0.5; GS=4; PARAM_OFFLOAD=True;  OPT_OFFLOAD=True ;;
        *)   INFER_TP=1; GPU_MEM=0.5; GS=4; PARAM_OFFLOAD=False; OPT_OFFLOAD=False ;;
    esac
    case $MODEL_SIZE in
        4b)  BATCH=16; MINI_BATCH=16 ;;
        30b) BATCH=64; MINI_BATCH=32 ;;
        *)   BATCH=16; MINI_BATCH=16 ;;
    esac
    MAX_PROMPT=2048; MAX_RESP=8192; TEMP=0.9
    MAX_TOK=$(( MAX_RESP + MAX_PROMPT ))
    EXP="code_rl_${MODEL_SIZE}_$(date +%m%d_%H%M)"

    echo "$(date '+%T') [STAGE] Starting Code RL: $EXP"

    $PYTHON -m verl.trainer.main_ppo \
        algorithm.adv_estimator=grpo \
        reward_model.reward_manager=naive \
        data.train_files="$DATA_DIR/code_rl/train.parquet" \
        data.val_files="$DATA_DIR/code_rl/validation.parquet" \
        data.train_batch_size=$BATCH \
        data.max_prompt_length=$MAX_PROMPT \
        data.max_response_length=$MAX_RESP \
        data.filter_overlong_prompts=True \
        data.truncation='error' \
        custom_reward_function.path="$WORKSPACE/scripts/code_rl_reward.py" \
        custom_reward_function.name=compute_score \
        +custom_reward_function.reward_kwargs.sandbox_url="http://0.0.0.0:${SANDBOX_PORT}/run_code" \
        actor_rollout_ref.model.path=$MODEL_PATH \
        +actor_rollout_ref.model.override_config.attn_implementation=sdpa \
        actor_rollout_ref.actor.optim.lr=1e-6 \
        actor_rollout_ref.model.use_remove_padding=True \
        actor_rollout_ref.actor.use_dynamic_bsz=True \
        actor_rollout_ref.actor.ppo_mini_batch_size=$MINI_BATCH \
        actor_rollout_ref.actor.ppo_max_token_len_per_gpu=$MAX_TOK \
        actor_rollout_ref.actor.use_kl_loss=True \
        actor_rollout_ref.actor.kl_loss_coef=0.001 \
        actor_rollout_ref.actor.kl_loss_type=low_var_kl \
        actor_rollout_ref.actor.clip_ratio=0.2 \
        actor_rollout_ref.actor.clip_ratio_high=0.28 \
        actor_rollout_ref.model.enable_gradient_checkpointing=True \
        actor_rollout_ref.actor.fsdp_config.param_offload=$PARAM_OFFLOAD \
        actor_rollout_ref.actor.fsdp_config.optimizer_offload=$OPT_OFFLOAD \
        actor_rollout_ref.actor.ulysses_sequence_parallel_size=1 \
        actor_rollout_ref.actor.use_torch_compile=False \
        actor_rollout_ref.ref.use_torch_compile=False \
        actor_rollout_ref.rollout.mode=async \
        actor_rollout_ref.rollout.max_num_batched_tokens=$MAX_TOK \
        actor_rollout_ref.rollout.tensor_model_parallel_size=$INFER_TP \
        actor_rollout_ref.rollout.name=vllm \
        actor_rollout_ref.rollout.gpu_memory_utilization=$GPU_MEM \
        actor_rollout_ref.rollout.n=$GS \
        actor_rollout_ref.rollout.max_model_len=$MAX_TOK \
        actor_rollout_ref.rollout.temperature=$TEMP \
        actor_rollout_ref.rollout.enable_chunked_prefill=False \
        actor_rollout_ref.ref.fsdp_config.param_offload=$PARAM_OFFLOAD \
        actor_rollout_ref.nccl_timeout=1800 \
        trainer.critic_warmup=0 \
        trainer.logger='["console","tensorboard","wandb"]' \
        trainer.project_name="verl_code_rl" \
        trainer.experiment_name=$EXP \
        trainer.default_local_dir=$CKPT_PATH \
        trainer.val_before_train=True \
        trainer.n_gpus_per_node=$N_GPUS \
        trainer.nnodes=1 \
        trainer.save_freq=50 \
        trainer.test_freq=50 \
        trainer.total_epochs=15 \
        trainer.device=npu
    ;;

# ────────────────────────────────────────────────────────────────
# Code RL + 多轮 Tool Call (SFT → RL)
# ────────────────────────────────────────────────────────────────
code_toolcall)
    RECIPE_DIR="$WORKSPACE/cann-recipes-train/agent_rl/qwen3_code_toolcall"
    TOOL_CFG="$RECIPE_DIR/tool_config/scalebox_tool_config.yaml"

    # 启动 SandboxFusion
    start_sandbox

    # 数据
    mkdir -p "$DATA_DIR/code_toolcall"
    if [ ! -f "$DATA_DIR/code_toolcall/toolcall_sft.parquet" ]; then
        echo "$(date '+%T') [STAGE] Building SFT data..."
        $PYTHON "$RECIPE_DIR/filter_sft_data.py"
        mv -f toolcall_sft.parquet "$DATA_DIR/code_toolcall/"
    fi
    if [ ! -f "$DATA_DIR/code_toolcall/train.parquet" ]; then
        echo "$(date '+%T') [STAGE] Building RL data..."
        $PYTHON "$RECIPE_DIR/build_dataset.py"
        mv -f train.parquet validation.parquet "$DATA_DIR/code_toolcall/" 2>/dev/null || true
    fi

    # ── SFT 阶段 ──
    SFT_CKPT_FILE="$DATA_DIR/code_toolcall/sft_ckpt_path.txt"
    if [ ! -f "$SFT_CKPT_FILE" ]; then
        echo "$(date '+%T') [STAGE] Stage 1: SFT"
        SFT_SAVE="$CKPT_PATH/sft"
        torchrun --nnodes=1 --nproc_per_node=8 \
            -m verl.trainer.fsdp_sft_trainer \
            data.train_files="$DATA_DIR/code_toolcall/toolcall_sft.parquet" \
            data.val_files="$DATA_DIR/code_toolcall/toolcall_sft.parquet" \
            data.max_length=16384 \
            data.train_batch_size=32 \
            data.multiturn.enable=true \
            data.multiturn.messages_key=messages \
            data.multiturn.tools_key=tools \
            data.micro_batch_size_per_gpu=8 \
            model.partial_pretrain=$MODEL_PATH \
            model.strategy=fsdp \
            trainer.default_local_dir=$SFT_SAVE \
            trainer.project_name="code_toolcall_sft" \
            trainer.experiment_name="sft_$(date +%m%d_%H%M)" \
            trainer.logger='["console","tensorboard","wandb"]' \
            trainer.total_epochs=20 \
            trainer.save_freq=50 \
            trainer.device=npu \
            ulysses_sequence_parallel_size=4 \
            use_remove_padding=true

        SFT_CKPT=$(find "$SFT_SAVE" -name "huggingface" -type d 2>/dev/null | sort | tail -1)
        echo "$SFT_CKPT" > "$SFT_CKPT_FILE"
        ray stop --force 2>/dev/null || true
        sleep 2
    fi

    # ── RL 阶段 ──
    RL_MODEL=$(cat "$SFT_CKPT_FILE" 2>/dev/null || echo "$MODEL_PATH")
    echo "$(date '+%T') [STAGE] Stage 2: RL (model: $RL_MODEL)"

    MAX_PROMPT=2048; MAX_RESP=16384; BATCH=128; MINI_BATCH=32; GS=8; TURNS=16
    MAX_TOK=$(( MAX_RESP + MAX_PROMPT ))

    $PYTHON -m verl.trainer.main_ppo \
        algorithm.adv_estimator=grpo \
        reward_model.reward_manager=naive \
        data.train_files="$DATA_DIR/code_toolcall/train.parquet" \
        data.val_files="$DATA_DIR/code_toolcall/validation.parquet" \
        data.train_batch_size=$BATCH \
        data.max_prompt_length=$MAX_PROMPT \
        data.max_response_length=$MAX_RESP \
        data.filter_overlong_prompts=True \
        data.truncation='error' \
        data.return_raw_chat=True \
        data.tool_config_path=$TOOL_CFG \
        custom_reward_function.path="$RECIPE_DIR/scalebox.py" \
        custom_reward_function.name=compute_score \
        +custom_reward_function.reward_kwargs.sandbox_fusion_url="$SANDBOX_URL" \
        actor_rollout_ref.model.path=$RL_MODEL \
        actor_rollout_ref.actor.optim.lr=1e-6 \
        actor_rollout_ref.model.use_remove_padding=True \
        actor_rollout_ref.actor.use_dynamic_bsz=True \
        actor_rollout_ref.actor.ppo_mini_batch_size=$MINI_BATCH \
        actor_rollout_ref.actor.ppo_max_token_len_per_gpu=$MAX_TOK \
        actor_rollout_ref.actor.use_kl_loss=True \
        actor_rollout_ref.actor.kl_loss_coef=0.001 \
        actor_rollout_ref.actor.kl_loss_type=low_var_kl \
        actor_rollout_ref.actor.clip_ratio=0.2 \
        actor_rollout_ref.actor.clip_ratio_high=0.28 \
        actor_rollout_ref.model.enable_gradient_checkpointing=True \
        actor_rollout_ref.actor.fsdp_config.param_offload=True \
        actor_rollout_ref.actor.fsdp_config.optimizer_offload=True \
        actor_rollout_ref.actor.use_torch_compile=False \
        actor_rollout_ref.ref.use_torch_compile=False \
        actor_rollout_ref.rollout.mode=async \
        actor_rollout_ref.rollout.max_num_batched_tokens=$MAX_TOK \
        actor_rollout_ref.rollout.tensor_model_parallel_size=1 \
        actor_rollout_ref.rollout.name=vllm \
        actor_rollout_ref.rollout.gpu_memory_utilization=0.7 \
        actor_rollout_ref.rollout.agent.num_workers=8 \
        actor_rollout_ref.rollout.agent.default_agent_loop=tool_agent \
        actor_rollout_ref.rollout.multi_turn.enable=True \
        actor_rollout_ref.rollout.multi_turn.max_user_turns=$TURNS \
        actor_rollout_ref.rollout.multi_turn.max_assistant_turns=$TURNS \
        actor_rollout_ref.rollout.multi_turn.tool_config_path=$TOOL_CFG \
        actor_rollout_ref.rollout.multi_turn.format=hermes \
        actor_rollout_ref.rollout.n=$GS \
        actor_rollout_ref.rollout.max_model_len=$MAX_TOK \
        actor_rollout_ref.rollout.temperature=0.9 \
        actor_rollout_ref.ref.fsdp_config.param_offload=True \
        trainer.critic_warmup=0 \
        trainer.logger='["console","tensorboard","wandb"]' \
        trainer.project_name="code_toolcall_rl" \
        trainer.experiment_name="rl_$(date +%m%d_%H%M)" \
        trainer.default_local_dir="$CKPT_PATH/rl" \
        trainer.val_before_train=True \
        trainer.n_gpus_per_node=8 \
        trainer.nnodes=1 \
        trainer.save_freq=20 \
        trainer.test_freq=20 \
        trainer.total_epochs=5 \
        trainer.device=npu
    ;;

# ────────────────────────────────────────────────────────────────
# Agent RL: retool (Math Agent, SandboxFusion)
# ────────────────────────────────────────────────────────────────
agent_retool)
    RECIPE_DIR="$WORKSPACE/cann-recipes-train/agent_rl/qwen3_tool_agent"
    export VLLM_USE_V1=1

    # 启动 SandboxFusion
    start_sandbox

    # retool 需要特定 verl commit (95470480) 的 recipe 代码
    RETOOL_SRC="$WORKSPACE/verl-retool"
    if [ ! -d "$RETOOL_SRC" ]; then
        echo "ERROR: verl-retool source not found at $RETOOL_SRC"
        echo "Please clone and prepare it first."
        exit 1
    fi

    # 数据
    mkdir -p "$DATA_DIR/agent_retool/dataset"
    EXP="agent_retool_${MODEL_SIZE}_$(date +%m%d_%H%M)"

    echo "$(date '+%T') [STAGE] Starting Agent RL (retool): $EXP"

    # 使用原始训练脚本的参数，但覆盖路径
    export HDFS_ROOT="$DATA_DIR/agent_retool"
    export DATA_ROOT="$DATA_DIR/agent_retool"

    cd "$RETOOL_SRC/recipe/retool"
    $PYTHON -m verl.trainer.main_ppo \
        algorithm.adv_estimator=grpo \
        algorithm.use_kl_in_reward=False \
        algorithm.kl_ctrl.kl_coef=0.0 \
        data.train_files="['$DATA_DIR/agent_retool/dataset/BytedTsinghua-SIA/DAPO-Math-17k']" \
        data.val_files="['$DATA_DIR/agent_retool/dataset/yentinglin/aime_2025']" \
        data.return_raw_chat=True \
        data.train_batch_size=64 \
        data.max_prompt_length=2048 \
        data.max_response_length=16384 \
        data.filter_overlong_prompts=True \
        data.truncation='error' \
        data.custom_cls.path=retool.py \
        data.custom_cls.name=CustomRLHFDataset \
        custom_reward_function.path=retool.py \
        custom_reward_function.name=compute_score \
        actor_rollout_ref.model.path=$MODEL_PATH \
        actor_rollout_ref.model.use_remove_padding=True \
        actor_rollout_ref.model.enable_gradient_checkpointing=True \
        actor_rollout_ref.actor.use_torch_compile=False \
        actor_rollout_ref.actor.use_kl_loss=False \
        actor_rollout_ref.actor.kl_loss_coef=0.0 \
        actor_rollout_ref.actor.clip_ratio_low=0.2 \
        actor_rollout_ref.actor.clip_ratio_high=0.28 \
        actor_rollout_ref.actor.clip_ratio_c=10.0 \
        actor_rollout_ref.actor.optim.lr=1e-6 \
        actor_rollout_ref.actor.use_dynamic_bsz=True \
        actor_rollout_ref.actor.ppo_mini_batch_size=16 \
        actor_rollout_ref.actor.ppo_max_token_len_per_gpu=18432 \
        actor_rollout_ref.actor.ulysses_sequence_parallel_size=4 \
        actor_rollout_ref.actor.fsdp_config.param_offload=True \
        actor_rollout_ref.actor.fsdp_config.optimizer_offload=True \
        actor_rollout_ref.ref.log_prob_max_token_len_per_gpu=73728 \
        actor_rollout_ref.rollout.name=vllm \
        actor_rollout_ref.rollout.mode=async \
        actor_rollout_ref.rollout.tensor_model_parallel_size=4 \
        actor_rollout_ref.rollout.multi_turn.enable=True \
        actor_rollout_ref.rollout.multi_turn.max_user_turns=16 \
        actor_rollout_ref.rollout.multi_turn.max_assistant_turns=16 \
        actor_rollout_ref.rollout.multi_turn.tool_config_path=sandbox_fusion_tool_config.yaml \
        actor_rollout_ref.rollout.multi_turn.format=hermes \
        actor_rollout_ref.rollout.agent.num_workers=16 \
        actor_rollout_ref.rollout.gpu_memory_utilization=0.8 \
        actor_rollout_ref.rollout.n=16 \
        actor_rollout_ref.rollout.val_kwargs.top_p=0.8 \
        actor_rollout_ref.rollout.val_kwargs.top_k=20 \
        actor_rollout_ref.rollout.val_kwargs.temperature=0.7 \
        actor_rollout_ref.rollout.val_kwargs.n=30 \
        trainer.logger='["console","tensorboard","wandb"]' \
        trainer.project_name="retool" \
        trainer.experiment_name=$EXP \
        trainer.n_gpus_per_node=$N_GPUS \
        trainer.val_before_train=True \
        trainer.log_val_generations=10 \
        trainer.nnodes=1 \
        trainer.save_freq=10 \
        trainer.default_local_dir=$CKPT_PATH \
        trainer.test_freq=10 \
        trainer.total_epochs=1 \
        trainer.device=npu
    ;;

*)
    echo "Unknown RECIPE: $RECIPE"
    echo "Available: math_rl, code_rl, code_toolcall, agent_retool"
    exit 1
    ;;
esac

echo "$(date '+%T') [STAGE] Done. Checkpoints: $CKPT_PATH"
