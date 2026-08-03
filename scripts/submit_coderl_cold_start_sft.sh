#!/bin/bash
# Deprecated diagnostic only: FSDP CodeRL protocol cold-start SFT for Qwen3-8B-Base.
#
# Official CodeRL training in this repo must use the Megatron/MindSpeed backend
# through scripts/submit_code_rl_megatron.sh. This script is kept only to
# reproduce the 2026-06-03 FSDP cold-start diagnostic.
set -euo pipefail

WORKSPACE="${WORKSPACE:-/path/to/KTAscendRL}"
cd "$WORKSPACE"

if [ "${CHECK_ONLY:-0}" != "1" ] && [ "${ALLOW_FSDP_DIAGNOSTIC:-0}" != "1" ]; then
    echo "ERROR: this is a deprecated FSDP diagnostic script, not a formal CodeRL training entry."
    echo "Use Megatron/MindSpeed: MODEL_SIZE=8b CHECK_ONLY=1 bash scripts/submit_code_rl_megatron.sh"
    echo "To reproduce the diagnostic only: ALLOW_FSDP_DIAGNOSTIC=1 CLUSTER_RUN=1 bash $0"
    exit 2
fi

if [ "${CHECK_ONLY:-0}" != "1" ] && [ "${CLUSTER_RUN:-0}" != "1" ] && [ "${ALLOW_LOCAL_SFT:-0}" != "1" ]; then
    echo "ERROR: refusing to start SFT without CLUSTER_RUN=1."
    echo "Check only: CHECK_ONLY=1 bash scripts/submit_coderl_cold_start_sft.sh"
    echo "Platform:   CLUSTER_RUN=1 bash scripts/submit_coderl_cold_start_sft.sh"
    exit 2
fi

set +eu
source /usr/local/Ascend/ascend-toolkit/set_env.sh 2>/dev/null || true
source /usr/local/Ascend/nnal/atb/set_env.sh 2>/dev/null || true
source /usr/local/Ascend/nnal/asdsip/set_env.sh 2>/dev/null || true
set -eu

CONDA_BASE="${CONDA_BASE:-/path/to/workspace/miniforge3}"
ENV_NAME="${ENV_NAME:-verl-megatron}"
PYTHON="$CONDA_BASE/envs/$ENV_NAME/bin/python"
export PATH="$CONDA_BASE/envs/$ENV_NAME/bin:$CONDA_BASE/bin:$PATH"
export PYTHONPATH="$WORKSPACE/verl:$WORKSPACE/third_party_megatron/Megatron-LM:${PYTHONPATH:-}"
export PYTHONNOUSERSITE=1
export HYDRA_FULL_ERROR=1
export RAY_DEDUP_LOGS=0
export PYTHONUNBUFFERED=1
export ASCEND_GLOBAL_LOG_LEVEL=3
export ASCEND_SLOG_PRINT_TO_STDOUT=0
export HCCL_CONNECT_TIMEOUT=3600
export HCCL_EXEC_TIMEOUT=3600
export OMP_NUM_THREADS=1
export WANDB_DIR="$WORKSPACE/logs"

MODEL_PATH="${MODEL_PATH:-/path/to/workspace/models/Qwen3-8B-Base}"
DATA_DIR="${DATA_DIR:-$WORKSPACE/data/coderl_cold_start_sft}"
EXP_NAME="${EXP_NAME:-coderl-8b-base-coldstart-sft-$(date +%m%d_%H%M)}"
SAVE_DIR="${SAVE_DIR:-$WORKSPACE/checkpoints/$EXP_NAME}"
LOG_DIR="${LOG_DIR:-$WORKSPACE/logs}"
LOGFILE="$LOG_DIR/${EXP_NAME}.log"
N_GPUS_PER_NODE="${N_GPUS_PER_NODE:-8}"
TRAIN_BATCH_SIZE="${TRAIN_BATCH_SIZE:-64}"
MICRO_BATCH_SIZE_PER_GPU="${MICRO_BATCH_SIZE_PER_GPU:-1}"
MAX_LENGTH="${MAX_LENGTH:-8192}"
TOTAL_EPOCHS="${TOTAL_EPOCHS:-1}"
SAVE_FREQ="${SAVE_FREQ:-after_each_epoch}"
TEST_FREQ="${TEST_FREQ:--1}"
LR="${LR:-2e-6}"
ULYSSES_SP="${ULYSSES_SP:-2}"
TRAIN_MAX_SAMPLES="${TRAIN_MAX_SAMPLES:--1}"
VAL_MAX_SAMPLES="${VAL_MAX_SAMPLES:--1}"

if [ -z "${TRAINER_LOGGER:-}" ]; then
    if [ -n "${WANDB_API_KEY:-}" ]; then
        TRAINER_LOGGER='["console","tensorboard","wandb"]'
    else
        TRAINER_LOGGER='["console","tensorboard"]'
        export WANDB_MODE="${WANDB_MODE:-disabled}"
    fi
fi

mkdir -p "$SAVE_DIR" "$LOG_DIR"

echo "=========================================="
echo "  CodeRL cold-start SFT"
echo "  Model: $MODEL_PATH"
echo "  Data:  $DATA_DIR"
echo "  Save:  $SAVE_DIR"
echo "  Log:   $LOGFILE"
echo "=========================================="

for p in "$PYTHON" "$MODEL_PATH" "$DATA_DIR/train.parquet" "$DATA_DIR/validation.parquet"; do
    if [ -e "$p" ]; then
        echo "OK path: $p"
    else
        echo "MISSING path: $p"
        exit 1
    fi
done

if [ "$CHECK_ONLY" = "1" ]; then
    echo "CHECK_ONLY complete."
    exit 0
fi

torchrun --standalone --nnodes=1 --nproc_per_node="$N_GPUS_PER_NODE" \
    -m verl.trainer.sft_trainer \
    data.train_files="$DATA_DIR/train.parquet" \
    data.val_files="$DATA_DIR/validation.parquet" \
    data.messages_key=messages \
    data.enable_thinking_key=enable_thinking \
    data.train_batch_size="$TRAIN_BATCH_SIZE" \
    data.micro_batch_size_per_gpu="$MICRO_BATCH_SIZE_PER_GPU" \
    data.max_length="$MAX_LENGTH" \
    data.max_token_len_per_gpu="$MAX_LENGTH" \
    data.truncation=right \
    data.train_max_samples="$TRAIN_MAX_SAMPLES" \
    data.val_max_samples="$VAL_MAX_SAMPLES" \
    data.ignore_input_ids_mismatch=True \
    data.num_workers=4 \
    optim.lr="$LR" \
    engine=fsdp \
    engine.ulysses_sequence_parallel_size="$ULYSSES_SP" \
    engine.param_offload=true \
    engine.optimizer_offload=true \
    engine.use_torch_compile=false \
    model.path="$MODEL_PATH" \
    model.trust_remote_code=true \
    model.use_remove_padding=true \
    model.enable_gradient_checkpointing=true \
    trainer.default_local_dir="$SAVE_DIR" \
    trainer.project_name=coderl_cold_start_sft \
    trainer.experiment_name="$EXP_NAME" \
    trainer.logger="$TRAINER_LOGGER" \
    trainer.total_epochs="$TOTAL_EPOCHS" \
    trainer.save_freq="$SAVE_FREQ" \
    trainer.test_freq="$TEST_FREQ" \
    trainer.device=npu \
    trainer.n_gpus_per_node="$N_GPUS_PER_NODE" \
    2>&1 | tee "$LOGFILE"
