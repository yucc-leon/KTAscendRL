#!/bin/bash
# ============================================================================
# 公共变量和函数
# ============================================================================

# ── 路径 ──
CONDA_BASE="/path/to/workspace/miniforge3"
SHAREDATA="/path/to/workspace"
MODELS_DIR="$SHAREDATA/models"
WORKSPACE_DIR="$SHAREDATA/workspace/KTAscendRL"
VERL_ENV_NAME="verl-rl-train"
VERL_ENV="$CONDA_BASE/envs/$VERL_ENV_NAME"
VERL_PYTHON="$VERL_ENV/bin/python"
VERL_PIP="$VERL_ENV/bin/pip"

# verl 源码（workspace 根目录已有）
VERL_SRC="$WORKSPACE_DIR/verl"

# 数据和 checkpoint 输出（项目目录下）
DATA_DIR="$WORKSPACE_DIR/data"
CKPT_DIR="$WORKSPACE_DIR/checkpoints"
LOG_DIR="$WORKSPACE_DIR/logs"

# ── 模型路径 ──
QWEN3_4B="$MODELS_DIR/Qwen3-4B-Instruct-2507"
QWEN3_8B="$MODELS_DIR/Qwen3-8B"
QWEN3_30B="$MODELS_DIR/Qwen3-30B-A3B-Instruct-2507"
QWEN3_06B="$MODELS_DIR/Qwen3-0.6B"

# ── CANN 环境 ──
setup_cann() {
    if [ -d "/usr/local/Ascend/ascend-toolkit" ]; then
        export ASCEND_HOME_PATH=/usr/local/Ascend/ascend-toolkit
        source /usr/local/Ascend/ascend-toolkit/set_env.sh 2>/dev/null || \
        source /usr/local/Ascend/ascend-toolkit/latest/bin/setenv.bash 2>/dev/null || true
        source /usr/local/Ascend/nnal/atb/set_env.sh 2>/dev/null || true
    fi
}

# ── NPU 环境变量 ──
setup_npu_env() {
    export VLLM_ATTENTION_BACKEND=XFORMERS
    export VLLM_ASCEND_ENABLE_NZ=0
    export HYDRA_FULL_ERROR=1
    export RAY_DEDUP_LOGS=1
    export ASCEND_LAUNCH_BLOCKING=0
    export ASCEND_GLOBAL_EVENT_ENABLE=0
    export ASCEND_SLOG_PRINT_TO_STDOUT=0
    export ASCEND_GLOBAL_LOG_LEVEL=3
    export HCCL_CONNECT_TIMEOUT=360
    export HCCL_EXEC_TIMEOUT=360
    export HCCL_IF_BASE_PORT=64033
    export HCCL_OP_EXPANSION_MODE=AIV
    export CUDA_DEVICE_MAX_CONNECTIONS=1
    export PYTHONUNBUFFERED=1
}

# ── 激活 conda 环境 ──
activate_verl_env() {
    export PATH="$VERL_ENV/bin:$CONDA_BASE/bin:$PATH"
    echo "Using Python: $VERL_PYTHON"
    $VERL_PYTHON --version
}

# ── 清理残留进程 ──
cleanup_processes() {
    echo "Cleaning up leftover processes..."
    ray stop --force 2>/dev/null || true
    pkill -9 -f "ray::IDLE" 2>/dev/null || true
    sleep 2
}

# ── 日志 ──
log_info() {
    echo "[$(date '+%Y-%m-%d %H:%M:%S')] INFO: $*"
}

log_error() {
    echo "[$(date '+%Y-%m-%d %H:%M:%S')] ERROR: $*" >&2
}
