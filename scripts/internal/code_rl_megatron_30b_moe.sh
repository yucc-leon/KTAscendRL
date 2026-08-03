#!/bin/bash
# ============================================================================
# Code RL 30B-A3B MoE Megatron backend（绕过 FSDP hybrid engine 的 NPU bug）
#
# 用法:
#   MODEL_SIZE=30b bash scripts/submit_code_rl_megatron.sh
#   MODEL_SIZE=30b NNODES=2 N_GPUS_PER_NODE=16 RAY_ADDRESS=auto bash scripts/submit_code_rl_megatron.sh
#   MODEL_SIZE=30b CHECK_ONLY=1 bash scripts/submit_code_rl_megatron.sh
#   MODEL_SIZE=30b DRY_RUN=1 NNODES=2 N_GPUS_PER_NODE=16 RAY_ADDRESS=auto bash scripts/submit_code_rl_megatron.sh
# 需要: verl-megatron conda 环境
# ============================================================================
set -euo pipefail
cd /path/to/KTAscendRL

# ── CANN ──
set +eu
source /usr/local/Ascend/ascend-toolkit/set_env.sh 2>/dev/null || true
source /usr/local/Ascend/nnal/atb/set_env.sh 2>/dev/null || true
source /usr/local/Ascend/nnal/asdsip/set_env.sh 2>/dev/null || true
set -eu

# ── 环境 ──
CONDA_BASE="/path/to/workspace/miniforge3"
ENV_NAME="verl-megatron"
PYTHON="$CONDA_BASE/envs/$ENV_NAME/bin/python"
export PATH="$CONDA_BASE/envs/$ENV_NAME/bin:$CONDA_BASE/bin:$PATH"
export PYTHONPATH="/path/to/KTAscendRL/verl:/path/to/KTAscendRL/third_party_megatron/Megatron-LM:${PYTHONPATH:-}"
export PYTHONNOUSERSITE=1
RAY_RUNTIME_PYTHONPATH="$PYTHONPATH"

# ── NPU 环境变量 ──
export VLLM_ATTENTION_BACKEND=FLASH_ATTN
export VLLM_USE_V1=1
export VLLM_ASCEND_ENABLE_NZ=0
export HYDRA_FULL_ERROR=1
export RAY_DEDUP_LOGS=0
export PYTHONUNBUFFERED=1
export ASCEND_LAUNCH_BLOCKING=0
export ASCEND_GLOBAL_EVENT_ENABLE=0
export ASCEND_SLOG_PRINT_TO_STDOUT=0
export ASCEND_GLOBAL_LOG_LEVEL=3
export HCCL_CONNECT_TIMEOUT=3600
export HCCL_EXEC_TIMEOUT=3600
export HCCL_IF_BASE_PORT=64033
export HCCL_OP_EXPANSION_MODE=AIV
export CUDA_DEVICE_MAX_CONNECTIONS=1
export TASK_QUEUE_ENABLE=1
export OMP_NUM_THREADS=1

# ── 缓存 ──
export RAY_TMPDIR="/path/to/workspace/.ray"
export HF_HOME="/path/to/KTAscendRL/.cache/huggingface"
export TORCH_EXTENSIONS_DIR="${TORCH_EXTENSIONS_DIR:-/path/to/KTAscendRL/.cache/torch_extensions}"
export WANDB_DIR="/path/to/KTAscendRL/logs"
mkdir -p "$RAY_TMPDIR" "$HF_HOME" "$TORCH_EXTENSIONS_DIR"

# ── wandb ──
export WANDB_API_KEY="${WANDB_API_KEY:-}"
if [ -z "$WANDB_API_KEY" ] && [ -n "${WANDB_API_KEY_FILE:-}" ] && [ -r "$WANDB_API_KEY_FILE" ]; then
    WANDB_API_KEY="$(tr -d '[:space:]' < "$WANDB_API_KEY_FILE")"
    export WANDB_API_KEY
fi
if [ -z "$WANDB_API_KEY" ] && [ -r "$HOME/.netrc" ]; then
    WANDB_API_KEY="$("$PYTHON" - <<'PY'
import netrc

try:
    auth = netrc.netrc().authenticators("api.wandb.ai")
except Exception:
    auth = None
print(auth[2] if auth and len(auth) >= 3 and auth[2] else "")
PY
)"
    export WANDB_API_KEY
fi
PROXY_URL="http://proxy.example.com:1080"
export http_proxy="$PROXY_URL" https_proxy="$PROXY_URL" HTTP_PROXY="$PROXY_URL" HTTPS_PROXY="$PROXY_URL"
export no_proxy="localhost,127.0.0.1,0.0.0.0,$(hostname),192.168.0.0/16,10.0.0.0/8"
export NO_PROXY="$no_proxy"

# ── 路径 ──
WORKSPACE="/path/to/KTAscendRL"
MODEL_PATH="${MODEL_PATH:-/path/to/workspace/models/Qwen3-30B-A3B-Instruct-2507}"
REWARD_SCRIPT="$WORKSPACE/scripts/code_rl_reward.py"
DATA_DIR="$WORKSPACE/data"
LOG_DIR="$WORKSPACE/logs"
SANDBOX_SRC="$WORKSPACE/SandboxFusion"

detect_npus() {
    local detected=""
    if command -v npu-smi >/dev/null 2>&1; then
        detected=$(npu-smi info 2>/dev/null | grep -c "Ascend910" || true)
    fi
    if [ -z "$detected" ] || [ "$detected" -eq 0 ] 2>/dev/null; then
        detected=$(ls /dev/davinci[0-9]* 2>/dev/null | wc -l)
    fi
    [ -z "$detected" ] || [ "$detected" -eq 0 ] 2>/dev/null && detected=16
    echo "$detected"
}

build_visible_devices() {
    local n="$1"
    "$PYTHON" - "$n" <<'PY'
import sys

n = int(sys.argv[1])
print(",".join(str(i) for i in range(n)))
PY
}

# ── 分布式/调试参数 ──
NNODES="${NNODES:-1}"
N_GPUS="${N_GPUS_PER_NODE:-$(detect_npus)}"
RAY_ADDRESS="${RAY_ADDRESS:-}"
DRY_RUN="${DRY_RUN:-0}"
CHECK_ONLY="${CHECK_ONLY:-0}"
SKIP_PREFLIGHT="${SKIP_PREFLIGHT:-0}"
SANDBOX_PORT="${SANDBOX_PORT:-8080}"
SANDBOX_URL="${SANDBOX_URL:-http://127.0.0.1:${SANDBOX_PORT}/run_code}"
START_SANDBOX="${START_SANDBOX:-1}"
TRAIN_BATCH_SIZE="${TRAIN_BATCH_SIZE:-64}"
PPO_MINI_BATCH_SIZE="${PPO_MINI_BATCH_SIZE:-64}"
ROLLOUT_N="${ROLLOUT_N:-4}"
ROLLOUT_GPU_MEMORY_UTILIZATION="${ROLLOUT_GPU_MEMORY_UTILIZATION:-0.5}"
ROLLOUT_MAX_NUM_BATCHED_TOKENS="${ROLLOUT_MAX_NUM_BATCHED_TOKENS:-10240}"
ROLLOUT_MAX_MODEL_LEN="${ROLLOUT_MAX_MODEL_LEN:-10240}"
ROLLOUT_ENFORCE_EAGER="${ROLLOUT_ENFORCE_EAGER:-False}"
ACTOR_PPO_MAX_TOKEN_LEN_PER_GPU="${ACTOR_PPO_MAX_TOKEN_LEN_PER_GPU:-9216}"
SAVE_FREQ="${SAVE_FREQ:-50}"
TEST_FREQ="${TEST_FREQ:-50}"
# Log N val-generation samples to wandb per test step (0 = off)
LOG_VAL_GENERATIONS="${LOG_VAL_GENERATIONS:-20}"
# Save training rollout parquets here (empty = off)
ROLLOUT_DATA_DIR="${ROLLOUT_DATA_DIR:-}"
KL_LOSS_COEF="${KL_LOSS_COEF:-0.001}"
CLIP_RATIO_HIGH="${CLIP_RATIO_HIGH:-0.28}"
CLIP_RATIO_LOW="${CLIP_RATIO_LOW:-0.2}"
TRAIN_TEMPERATURE="${TRAIN_TEMPERATURE:-0.9}"
TOTAL_EPOCHS="${TOTAL_EPOCHS:-3}"
TOTAL_TRAINING_STEPS="${TOTAL_TRAINING_STEPS:-}"
VAL_BEFORE_TRAIN="${VAL_BEFORE_TRAIN:-True}"
SKIP_FINAL_VALIDATION="${SKIP_FINAL_VALIDATION:-0}"
if [ -z "${TRAINER_LOGGER:-}" ]; then
    if [ -n "${WANDB_API_KEY:-}" ]; then
        TRAINER_LOGGER='["console","tensorboard","wandb"]'
    else
        TRAINER_LOGGER='["console","tensorboard"]'
        export WANDB_MODE="${WANDB_MODE:-disabled}"
    fi
fi
export TRAINER_LOGGER
TOTAL_GPUS=$(( NNODES * N_GPUS ))

adjust_total_epochs_for_explicit_steps() {
    [ -n "$TOTAL_TRAINING_STEPS" ] || return 0

    if ! [[ "$TOTAL_TRAINING_STEPS" =~ ^[0-9]+$ ]] || [ "$TOTAL_TRAINING_STEPS" -le 0 ]; then
        echo "ERROR: TOTAL_TRAINING_STEPS must be a positive integer, got: $TOTAL_TRAINING_STEPS"
        exit 1
    fi
    if ! [[ "$TRAIN_BATCH_SIZE" =~ ^[0-9]+$ ]] || [ "$TRAIN_BATCH_SIZE" -le 0 ]; then
        echo "ERROR: TRAIN_BATCH_SIZE must be a positive integer, got: $TRAIN_BATCH_SIZE"
        exit 1
    fi

    local train_file="$DATA_DIR/code_rl/train.parquet"
    local train_samples
    train_samples="$("$PYTHON" - <<PY
import pyarrow.parquet as pq
print(pq.ParquetFile("$train_file").metadata.num_rows)
PY
)"
    if ! [[ "$train_samples" =~ ^[0-9]+$ ]] || [ "$train_samples" -le 0 ]; then
        echo "ERROR: cannot infer positive train sample count from $train_file, got: $train_samples"
        exit 1
    fi

    local steps_per_epoch=$(( train_samples / TRAIN_BATCH_SIZE ))
    [ "$steps_per_epoch" -lt 1 ] && steps_per_epoch=1
    local required_epochs=$(( (TOTAL_TRAINING_STEPS + steps_per_epoch - 1) / steps_per_epoch ))
    if ! [[ "$TOTAL_EPOCHS" =~ ^[0-9]+$ ]] || [ "$TOTAL_EPOCHS" -lt "$required_epochs" ]; then
        echo "Adjusting TOTAL_EPOCHS from ${TOTAL_EPOCHS:-unset} to $required_epochs so TOTAL_TRAINING_STEPS=$TOTAL_TRAINING_STEPS can be reached (steps_per_epoch~$steps_per_epoch)."
        TOTAL_EPOCHS="$required_epochs"
    else
        echo "TOTAL_EPOCHS=$TOTAL_EPOCHS covers TOTAL_TRAINING_STEPS=$TOTAL_TRAINING_STEPS (steps_per_epoch~$steps_per_epoch)."
    fi
}

adjust_total_epochs_for_explicit_steps

export RAY_EXPERIMENTAL_NOSET_ASCEND_RT_VISIBLE_DEVICES="${RAY_EXPERIMENTAL_NOSET_ASCEND_RT_VISIBLE_DEVICES:-1}"
export ASCEND_RT_VISIBLE_DEVICES="${ASCEND_RT_VISIBLE_DEVICES:-$(build_visible_devices "$N_GPUS")}"
export HCCL_HOST_SOCKET_PORT_RANGE="${HCCL_HOST_SOCKET_PORT_RANGE:-60000-60050}"
export HCCL_NPU_SOCKET_PORT_RANGE="${HCCL_NPU_SOCKET_PORT_RANGE:-61000-61050}"
export DISABLE_L2_CACHE="${DISABLE_L2_CACHE:-1}"

SANDBOX_HOST="$("$PYTHON" - <<PY
from urllib.parse import urlparse
print(urlparse("$SANDBOX_URL").hostname or "")
PY
)"
if [ -n "$SANDBOX_HOST" ]; then
    export no_proxy="${no_proxy:-},$SANDBOX_HOST"
    export NO_PROXY="${NO_PROXY:-},$SANDBOX_HOST"
fi

# ── Megatron 并行配置 ──
TRAIN_TP="${TRAIN_TP:-1}"
TRAIN_PP="${TRAIN_PP:-2}"
TRAIN_CP="${TRAIN_CP:-2}"
INFER_TP="${INFER_TP:-4}"

# MoE expert parallel
TRAIN_EP="${TRAIN_EP:-8}"
TRAIN_ETP="${TRAIN_ETP:-1}"
ACTOR_PARAM_OFFLOAD="${ACTOR_PARAM_OFFLOAD:-True}"
ACTOR_GRAD_OFFLOAD="${ACTOR_GRAD_OFFLOAD:-True}"
ACTOR_OPTIMIZER_OFFLOAD="${ACTOR_OPTIMIZER_OFFLOAD:-False}"
REF_PARAM_OFFLOAD="${REF_PARAM_OFFLOAD:-True}"
MEGATRON_SEQUENCE_PARALLEL="${MEGATRON_SEQUENCE_PARALLEL:-True}"
USE_DIST_CHECKPOINTING="${USE_DIST_CHECKPOINTING:-False}"
MCORE_WEIGHT_PATH="${MCORE_WEIGHT_PATH:-}"

EXP="${EXP_NAME:-code_rl_30b_megatron_$(date +%m%d_%H%M)}"
CKPT_PATH="${CKPT_PATH:-$WORKSPACE/checkpoints/$EXP}"
LOGFILE="$LOG_DIR/${EXP}.log"
SANDBOX_LOG="$LOG_DIR/sandbox_${EXP}_$(hostname).log"
mkdir -p "$CKPT_PATH" "$LOG_DIR"

exec > >(stdbuf -oL tee -a "$LOGFILE") 2> >(stdbuf -oL tee -a "$LOGFILE" >&2)

log_section() {
    echo ""
    echo "========== $* =========="
}

dump_debug_state() {
    local rc="${1:-$?}"
    echo ""
    echo "[DEBUG] failure rc=$rc at $(date '+%F %T')"
    echo "[DEBUG] host=$(hostname) pwd=$(pwd)"
    echo "[DEBUG] last command: ${BASH_COMMAND:-unknown}"
    echo "[DEBUG] Ray status:"
    ray status 2>&1 || true
    echo "[DEBUG] NPU status:"
    npu-smi info 2>&1 | head -120 || true
    echo "[DEBUG] Disk status:"
    df -h "$WORKSPACE" /path/to/workspace /tmp 2>&1 || true
    if [ -f "$SANDBOX_LOG" ]; then
        echo "[DEBUG] Sandbox log tail: $SANDBOX_LOG"
        tail -80 "$SANDBOX_LOG" || true
    fi
}

on_error() {
    local rc=$?
    trap - ERR
    dump_debug_state "$rc"
    exit "$rc"
}

SANDBOX_PID=""
cleanup() {
    local rc=$?
    if [ -n "$SANDBOX_PID" ] && kill -0 "$SANDBOX_PID" 2>/dev/null; then
        echo "$(date '+%F %T') Stopping SandboxFusion (PID=$SANDBOX_PID)"
        kill "$SANDBOX_PID" 2>/dev/null || true
    fi
    exit "$rc"
}
trap on_error ERR
trap cleanup EXIT

echo "=========================================="
echo "  Code RL 30B-A3B — Megatron Backend"
echo "  Host:            $(hostname)"
echo "  Nodes:           $NNODES"
echo "  NPUs/node:       $N_GPUS"
echo "  Total NPUs:      $TOTAL_GPUS"
echo "  Ray address:     ${RAY_ADDRESS:-local ray.init}"
echo "  Model:           $MODEL_PATH"
echo "  Data:            $DATA_DIR/code_rl"
echo "  Sandbox URL:     $SANDBOX_URL"
echo "  Checkpoint:      $CKPT_PATH"
echo "  Log:             $LOGFILE"
echo "  ASCEND visible:  $ASCEND_RT_VISIBLE_DEVICES"
echo "  Parallelism:     train TP/PP/CP/EP/ETP=$TRAIN_TP/$TRAIN_PP/$TRAIN_CP/$TRAIN_EP/$TRAIN_ETP, infer TP=$INFER_TP"
echo "  Offload:         actor param/grad/optim=$ACTOR_PARAM_OFFLOAD/$ACTOR_GRAD_OFFLOAD/$ACTOR_OPTIMIZER_OFFLOAD, ref param=$REF_PARAM_OFFLOAD"
echo "=========================================="

validate_paths() {
    local missing=0
    for p in \
        "$PYTHON" \
        "$MODEL_PATH" \
        "$DATA_DIR/code_rl/train.parquet" \
        "$DATA_DIR/code_rl/validation.parquet" \
        "$REWARD_SCRIPT" \
        "$WORKSPACE/verl/verl/trainer/config/ppo_megatron_trainer.yaml" \
        "$WORKSPACE/third_party_megatron/Megatron-LM"; do
        if [ -e "$p" ]; then
            echo "OK path: $p"
        else
            echo "MISSING path: $p"
            missing=1
        fi
    done
    [ "$missing" -eq 0 ]
}

preflight() {
    [ "$SKIP_PREFLIGHT" = "1" ] && return 0
    log_section "Preflight"
    validate_paths
    echo "Python: $($PYTHON --version 2>&1)"
    if [ -n "${WANDB_API_KEY:-}" ]; then
        echo "OK WANDB_API_KEY is set for driver env"
    else
        echo "WARNING: WANDB_API_KEY is empty in driver env"
    fi
    "$PYTHON" - <<'PY'
import importlib
import os

mods = ["torch", "torch_npu", "vllm", "vllm_ascend", "megatron.core", "mindspeed", "verl.trainer.main_ppo"]
for name in mods:
    try:
        mod = __import__(name, fromlist=["__version__"])
        print(f"OK import {name} {getattr(mod, '__version__', '')} {getattr(mod, '__file__', '')}")
    except Exception as exc:
        print(f"FAIL import {name}: {type(exc).__name__}: {exc}")
        raise
verl = importlib.import_module("verl")
import_utils = importlib.import_module("verl.utils.import_utils")
print("OK verl path", verl.__file__)
print("OK import_utils path", import_utils.__file__)
if "third_party_megatron/verl" in (verl.__file__ or "") or "third_party_megatron/verl" in (import_utils.__file__ or ""):
    raise RuntimeError("Wrong verl source selected: third_party_megatron/verl. Use KTAscendRL/verl only.")
if not hasattr(import_utils, "load_extern_object"):
    raise RuntimeError("verl.utils.import_utils.load_extern_object is missing; wrong verl version/path.")
print("OK load_extern_object present")
print("PYTHONPATH", os.environ.get("PYTHONPATH", ""))
import ray
print(f"OK import ray {ray.__version__}")
PY
    "$PYTHON" - <<PY
from transformers import AutoConfig, AutoTokenizer
model = "$MODEL_PATH"
cfg = AutoConfig.from_pretrained(model, trust_remote_code=True)
tok = AutoTokenizer.from_pretrained(model, trust_remote_code=True)
print("OK model config", cfg.model_type, "layers", getattr(cfg, "num_hidden_layers", None), "experts", getattr(cfg, "num_experts", None))
print("OK tokenizer", tok.__class__.__name__, "eos", tok.eos_token_id, "pad", tok.pad_token_id)
PY
    npu-smi info 2>&1 | head -100 || true
    df -h "$WORKSPACE" /path/to/workspace /tmp
    if [ "$NNODES" -gt 1 ] && [ -z "$RAY_ADDRESS" ]; then
        echo "ERROR: NNODES=$NNODES but RAY_ADDRESS is empty. Start/join a Ray cluster and pass RAY_ADDRESS=auto or RAY_ADDRESS=<head:port>."
        return 1
    fi
    if [ "$NNODES" -gt 1 ] && [[ "$SANDBOX_URL" == *"127.0.0.1"* || "$SANDBOX_URL" == *"localhost"* || "$SANDBOX_URL" == *"0.0.0.0"* ]]; then
        echo "WARNING: multi-node run with local Sandbox URL: $SANDBOX_URL"
        echo "WARNING: make sure every node has SandboxFusion on the same port, or set SANDBOX_URL to a reachable head-node service."
    fi
    if [[ "$SANDBOX_URL" =~ ^https?://: ]]; then
        echo "ERROR: SANDBOX_URL has an empty host: $SANDBOX_URL"
        echo "ERROR: Did you forget to set HEAD_IP before using SANDBOX_URL=http://\${HEAD_IP}:${SANDBOX_PORT}/run_code ?"
        return 1
    fi
}

start_sandbox() {
    [ "$START_SANDBOX" = "1" ] || {
        echo "Skipping local SandboxFusion startup because START_SANDBOX=$START_SANDBOX"
        return 0
    }

    log_section "SandboxFusion"
    local sandbox_conda="$CONDA_BASE/envs/sandbox"
    local sandbox_python="$sandbox_conda/bin/python"
    if [ ! -x "$sandbox_python" ] || [ ! -d "$SANDBOX_SRC" ]; then
        echo "ERROR: SandboxFusion env/source not found: $sandbox_python / $SANDBOX_SRC"
        return 1
    fi

    local ping_url="http://127.0.0.1:${SANDBOX_PORT}/v1/ping"
    local local_url="http://127.0.0.1:${SANDBOX_PORT}/run_code"

    if curl -s "$ping_url" 2>/dev/null | grep -q pong; then
        echo "Reusing existing SandboxFusion on $ping_url"
        SANDBOX_PID=""
    else
        if command -v ss >/dev/null 2>&1 && ss -ltnp 2>/dev/null | grep -q ":${SANDBOX_PORT} "; then
            echo "ERROR: port $SANDBOX_PORT is already in use but is not a healthy SandboxFusion service."
            ss -ltnp 2>/dev/null | grep ":${SANDBOX_PORT} " || true
            echo "Run this on the node to inspect/kill it:"
            echo "  fuser -v ${SANDBOX_PORT}/tcp"
            echo "  fuser -k ${SANDBOX_PORT}/tcp"
            return 1
        fi

        echo "Starting SandboxFusion on $(hostname):$SANDBOX_PORT"
        (cd "$SANDBOX_SRC" && "$sandbox_python" -m uvicorn sandbox.server.server:app \
            --host 0.0.0.0 --port $SANDBOX_PORT --log-level warning) \
            > "$SANDBOX_LOG" 2>&1 &
        SANDBOX_PID=$!
        for i in $(seq 1 30); do
            if curl -s "$ping_url" 2>/dev/null | grep -q pong; then
                echo "SandboxFusion ping OK (PID=$SANDBOX_PID)"
                break
            fi
            sleep 2
            if [ "$i" -eq 30 ]; then
                echo "ERROR: SandboxFusion did not become ready. Log: $SANDBOX_LOG"
                tail -120 "$SANDBOX_LOG" || true
                return 1
            fi
        done
    fi

    local local_result
    echo "Testing local SandboxFusion endpoint: $local_url"
    local_result=$(curl -fsS -X POST "$local_url" \
        -H "Content-Type: application/json" \
        -d '{"code":"print(1+1)","language":"python","run_timeout":10,"compile_timeout":10}' 2>&1) || {
        echo "ERROR: local SandboxFusion run_code test failed"
        echo "$local_result"
        tail -120 "$SANDBOX_LOG" || true
        return 1
    }
    echo "SandboxFusion local run_code test: $local_result"
    echo "$local_result" | grep -q '"status":"Success"' || {
        echo "ERROR: local SandboxFusion returned non-success"
        return 1
    }

    local test_result
    echo "Testing configured Sandbox URL: $SANDBOX_URL"
    test_result=$(curl -fsS -X POST "$SANDBOX_URL" \
        -H "Content-Type: application/json" \
        -d '{"code":"print(1+1)","language":"python","run_timeout":10,"compile_timeout":10}' 2>&1) || {
        echo "ERROR: configured Sandbox URL is not reachable or returned an error: $SANDBOX_URL"
        echo "$test_result"
        return 1
    }
    echo "SandboxFusion configured URL test: $test_result"
    echo "$test_result" | grep -q '"status":"Success"' || {
        echo "ERROR: configured Sandbox URL returned non-success"
        return 1
    }
}

prepare_ray() {
    log_section "Ray"
    if [ -n "$RAY_ADDRESS" ]; then
        echo "Using existing Ray cluster: RAY_ADDRESS=$RAY_ADDRESS"
        ray status --address="$RAY_ADDRESS" 2>&1 || true
    else
        echo "Single-node mode: stopping leftover local Ray before ray.init"
        ray stop --force 2>/dev/null || true
        sleep 2
    fi
}

build_command() {
    CMD=(
        "$PYTHON" -m verl.trainer.main_ppo
        --config-name=ppo_megatron_trainer.yaml
        algorithm.adv_estimator=grpo
        "data.train_files=$DATA_DIR/code_rl/train.parquet"
        "data.val_files=$DATA_DIR/code_rl/validation.parquet"
        "data.train_batch_size=$TRAIN_BATCH_SIZE"
        data.max_prompt_length=2048
        data.max_response_length=8192
        data.filter_overlong_prompts=True
        data.truncation=error
        "custom_reward_function.path=$REWARD_SCRIPT"
        custom_reward_function.name=compute_score
        "+custom_reward_function.reward_kwargs.sandbox_url=$SANDBOX_URL"
        "actor_rollout_ref.model.path=$MODEL_PATH"
        actor_rollout_ref.actor.optim.lr=1e-6
        actor_rollout_ref.actor.use_kl_loss=True
        actor_rollout_ref.actor.kl_loss_coef=$KL_LOSS_COEF
        actor_rollout_ref.actor.kl_loss_type=low_var_kl
        actor_rollout_ref.actor.clip_ratio_low=$CLIP_RATIO_LOW
        actor_rollout_ref.actor.clip_ratio_high=$CLIP_RATIO_HIGH
        actor_rollout_ref.actor.use_dynamic_bsz=True
        "actor_rollout_ref.actor.ppo_mini_batch_size=$PPO_MINI_BATCH_SIZE"
        actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=1
        "actor_rollout_ref.actor.ppo_max_token_len_per_gpu=$ACTOR_PPO_MAX_TOKEN_LEN_PER_GPU"
        "actor_rollout_ref.actor.megatron.sequence_parallel=$MEGATRON_SEQUENCE_PARALLEL"
        "actor_rollout_ref.actor.megatron.tensor_model_parallel_size=$TRAIN_TP"
        "actor_rollout_ref.actor.megatron.pipeline_model_parallel_size=$TRAIN_PP"
        "actor_rollout_ref.actor.megatron.context_parallel_size=$TRAIN_CP"
        "actor_rollout_ref.actor.megatron.expert_model_parallel_size=$TRAIN_EP"
        "actor_rollout_ref.actor.megatron.expert_tensor_parallel_size=$TRAIN_ETP"
        "actor_rollout_ref.actor.megatron.param_offload=$ACTOR_PARAM_OFFLOAD"
        "actor_rollout_ref.actor.megatron.grad_offload=$ACTOR_GRAD_OFFLOAD"
        "actor_rollout_ref.actor.megatron.optimizer_offload=$ACTOR_OPTIMIZER_OFFLOAD"
        actor_rollout_ref.actor.load_weight=True
        "actor_rollout_ref.actor.megatron.use_dist_checkpointing=$USE_DIST_CHECKPOINTING"
        actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=1
        "actor_rollout_ref.ref.megatron.tensor_model_parallel_size=$TRAIN_TP"
        "actor_rollout_ref.ref.megatron.pipeline_model_parallel_size=$TRAIN_PP"
        "actor_rollout_ref.ref.megatron.param_offload=$REF_PARAM_OFFLOAD"
        "actor_rollout_ref.ref.megatron.context_parallel_size=$TRAIN_CP"
        "actor_rollout_ref.ref.megatron.expert_model_parallel_size=$TRAIN_EP"
        "actor_rollout_ref.ref.megatron.expert_tensor_parallel_size=$TRAIN_ETP"
        actor_rollout_ref.ref.load_weight=True
        "actor_rollout_ref.ref.megatron.use_dist_checkpointing=$USE_DIST_CHECKPOINTING"
        actor_rollout_ref.rollout.name=vllm
        actor_rollout_ref.rollout.mode=async
        "actor_rollout_ref.rollout.tensor_model_parallel_size=$INFER_TP"
        "actor_rollout_ref.rollout.gpu_memory_utilization=$ROLLOUT_GPU_MEMORY_UTILIZATION"
        actor_rollout_ref.rollout.enable_chunked_prefill=True
        actor_rollout_ref.rollout.free_cache_engine=True
        "actor_rollout_ref.rollout.max_num_batched_tokens=$ROLLOUT_MAX_NUM_BATCHED_TOKENS"
        "actor_rollout_ref.rollout.max_model_len=$ROLLOUT_MAX_MODEL_LEN"
        "actor_rollout_ref.rollout.n=$ROLLOUT_N"
        "actor_rollout_ref.rollout.enforce_eager=$ROLLOUT_ENFORCE_EAGER"
        actor_rollout_ref.rollout.temperature=$TRAIN_TEMPERATURE
        +actor_rollout_ref.actor.megatron.override_transformer_config.position_embedding_type=rope
        +actor_rollout_ref.actor.megatron.override_transformer_config.swap_optimizer=False
        +actor_rollout_ref.actor.megatron.override_transformer_config.use_flash_attn=True
        +actor_rollout_ref.actor.megatron.override_transformer_config.use_fused_rotary_pos_emb=True
        +actor_rollout_ref.actor.megatron.override_transformer_config.use_fused_swiglu=True
        +actor_rollout_ref.actor.megatron.override_transformer_config.recompute_granularity=full
        +actor_rollout_ref.actor.megatron.override_transformer_config.recompute_method=uniform
        +actor_rollout_ref.actor.megatron.override_transformer_config.recompute_num_layers=1
        +actor_rollout_ref.actor.megatron.override_transformer_config.moe_token_dispatcher_type=alltoall
        +actor_rollout_ref.actor.megatron.override_transformer_config.moe_permute_fusion=True
        +actor_rollout_ref.actor.megatron.override_transformer_config.moe_alltoall_overlap_comm=False
        +actor_rollout_ref.actor.megatron.override_transformer_config.moe_grouped_gemm=True
        +actor_rollout_ref.actor.megatron.override_transformer_config.moe_zero_memory=disable
        +actor_rollout_ref.actor.megatron.override_transformer_config.gemm_gradient_accumulation_fusion=True
        "+actor_rollout_ref.actor.megatron.override_transformer_config.context_parallel_size=$TRAIN_CP"
        trainer.critic_warmup=0
        "trainer.logger=$TRAINER_LOGGER"
        trainer.project_name=verl_code_rl_megatron
        "trainer.experiment_name=$EXP"
        "trainer.default_local_dir=$CKPT_PATH"
        "trainer.val_before_train=$VAL_BEFORE_TRAIN"
        "trainer.n_gpus_per_node=$N_GPUS"
        "trainer.nnodes=$NNODES"
        "trainer.save_freq=$SAVE_FREQ"
        "trainer.test_freq=$TEST_FREQ"
        "trainer.skip_final_validation=$SKIP_FINAL_VALIDATION"
        "trainer.total_epochs=$TOTAL_EPOCHS"
        "trainer.log_val_generations=$LOG_VAL_GENERATIONS"
        trainer.device=npu
    )
    if [ -n "$TOTAL_TRAINING_STEPS" ]; then
        CMD+=("trainer.total_training_steps=$TOTAL_TRAINING_STEPS")
    fi
    if [ -n "$RAY_ADDRESS" ]; then
        CMD+=("+ray_kwargs.ray_init.address=$RAY_ADDRESS")
    fi
    _rollout_dir="${ROLLOUT_DATA_DIR:-$CKPT_PATH/rollout_logs}"
    if [ -n "$_rollout_dir" ]; then
        mkdir -p "$_rollout_dir"
        CMD+=("trainer.rollout_data_dir=$_rollout_dir")
    fi
    if [ "$USE_DIST_CHECKPOINTING" = "True" ] || [ "$USE_DIST_CHECKPOINTING" = "true" ]; then
        if [ -z "$MCORE_WEIGHT_PATH" ]; then
            echo "ERROR: USE_DIST_CHECKPOINTING=$USE_DIST_CHECKPOINTING requires MCORE_WEIGHT_PATH"
            return 1
        fi
        CMD+=(
            "actor_rollout_ref.actor.megatron.dist_checkpointing_path=$MCORE_WEIGHT_PATH"
            "actor_rollout_ref.ref.megatron.dist_checkpointing_path=$MCORE_WEIGHT_PATH"
        )
    fi
    CMD+=(
        "+ray_kwargs.ray_init.runtime_env.env_vars.PYTHONPATH='$RAY_RUNTIME_PYTHONPATH'"
        "+ray_kwargs.ray_init.runtime_env.env_vars.PYTHONNOUSERSITE='$PYTHONNOUSERSITE'"
        "+ray_kwargs.ray_init.runtime_env.env_vars.PATH='$PATH'"
        "+ray_kwargs.ray_init.runtime_env.env_vars.LD_LIBRARY_PATH='${LD_LIBRARY_PATH:-}'"
        "+ray_kwargs.ray_init.runtime_env.env_vars.WANDB_DIR='${WANDB_DIR:-}'"
        "+ray_kwargs.ray_init.runtime_env.env_vars.WANDB_MODE='${WANDB_MODE:-online}'"
        "+ray_kwargs.ray_init.runtime_env.env_vars.VLLM_ATTENTION_BACKEND='${VLLM_ATTENTION_BACKEND:-}'"
        "+ray_kwargs.ray_init.runtime_env.env_vars.VLLM_USE_V1='${VLLM_USE_V1:-}'"
        "+ray_kwargs.ray_init.runtime_env.env_vars.VLLM_ASCEND_ENABLE_NZ='${VLLM_ASCEND_ENABLE_NZ:-}'"
        "+ray_kwargs.ray_init.runtime_env.env_vars.VLLM_ALLOW_RUNTIME_LORA_UPDATING='${VLLM_ALLOW_RUNTIME_LORA_UPDATING:-true}'"
        "+ray_kwargs.ray_init.runtime_env.env_vars.VLLM_DISABLE_COMPILE_CACHE='${VLLM_DISABLE_COMPILE_CACHE:-1}'"
        "+ray_kwargs.ray_init.runtime_env.env_vars.VLLM_LOGGING_LEVEL='${VLLM_LOGGING_LEVEL:-WARN}'"
        "+ray_kwargs.ray_init.runtime_env.env_vars.ASCEND_LAUNCH_BLOCKING='${ASCEND_LAUNCH_BLOCKING:-}'"
        "+ray_kwargs.ray_init.runtime_env.env_vars.ASCEND_GLOBAL_EVENT_ENABLE='${ASCEND_GLOBAL_EVENT_ENABLE:-}'"
        "+ray_kwargs.ray_init.runtime_env.env_vars.ASCEND_SLOG_PRINT_TO_STDOUT='${ASCEND_SLOG_PRINT_TO_STDOUT:-}'"
        "+ray_kwargs.ray_init.runtime_env.env_vars.ASCEND_GLOBAL_LOG_LEVEL='${ASCEND_GLOBAL_LOG_LEVEL:-}'"
        "+ray_kwargs.ray_init.runtime_env.env_vars.RAY_EXPERIMENTAL_NOSET_ASCEND_RT_VISIBLE_DEVICES='${RAY_EXPERIMENTAL_NOSET_ASCEND_RT_VISIBLE_DEVICES:-}'"
        "+ray_kwargs.ray_init.runtime_env.env_vars.ASCEND_RT_VISIBLE_DEVICES='${ASCEND_RT_VISIBLE_DEVICES:-}'"
        "+ray_kwargs.ray_init.runtime_env.env_vars.HCCL_CONNECT_TIMEOUT='${HCCL_CONNECT_TIMEOUT:-}'"
        "+ray_kwargs.ray_init.runtime_env.env_vars.HCCL_EXEC_TIMEOUT='${HCCL_EXEC_TIMEOUT:-}'"
        "+ray_kwargs.ray_init.runtime_env.env_vars.HCCL_IF_BASE_PORT='${HCCL_IF_BASE_PORT:-}'"
        "+ray_kwargs.ray_init.runtime_env.env_vars.HCCL_HOST_SOCKET_PORT_RANGE='${HCCL_HOST_SOCKET_PORT_RANGE:-}'"
        "+ray_kwargs.ray_init.runtime_env.env_vars.HCCL_NPU_SOCKET_PORT_RANGE='${HCCL_NPU_SOCKET_PORT_RANGE:-}'"
        "+ray_kwargs.ray_init.runtime_env.env_vars.HCCL_OP_EXPANSION_MODE='${HCCL_OP_EXPANSION_MODE:-}'"
        "+ray_kwargs.ray_init.runtime_env.env_vars.DISABLE_L2_CACHE='${DISABLE_L2_CACHE:-}'"
        "+ray_kwargs.ray_init.runtime_env.env_vars.TASK_QUEUE_ENABLE='${TASK_QUEUE_ENABLE:-}'"
        "+ray_kwargs.ray_init.runtime_env.env_vars.OMP_NUM_THREADS='${OMP_NUM_THREADS:-}'"
        "+ray_kwargs.ray_init.runtime_env.env_vars.CUDA_DEVICE_MAX_CONNECTIONS='${CUDA_DEVICE_MAX_CONNECTIONS:-}'"
        "+ray_kwargs.ray_init.runtime_env.env_vars.RAY_DEDUP_LOGS='${RAY_DEDUP_LOGS:-}'"
    )
}

preflight
if [ "$CHECK_ONLY" = "1" ]; then
    echo "CHECK_ONLY=1, environment preflight passed; exiting before Sandbox/Ray/training."
    exit 0
fi
start_sandbox
prepare_ray
build_command

log_section "Training Command"
for arg in "${CMD[@]}"; do
    printf '%q ' "$arg"
done
echo

if [ "$DRY_RUN" = "1" ]; then
    echo "DRY_RUN=1, exiting before training."
    exit 0
fi

log_section "Training"
"${CMD[@]}"

if [ "${RUN_LCB_AFTER_TRAIN:-0}" = "1" ]; then
    log_section "Post-train LCB"
    CKPT_PATH="$CKPT_PATH" \
    EXP_NAME="$EXP" \
    LOG_DIR="$LOG_DIR" \
        bash "$WORKSPACE/scripts/run_lcb_after_coderl_train.sh"
fi
