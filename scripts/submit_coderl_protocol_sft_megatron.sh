#!/bin/bash
# CodeRL protocol cold-start SFT on the Megatron/MindSpeed backend.
#
# This is the formal cold-start lane for CodeRL protocol tuning. Do not use the
# deprecated FSDP SFT wrappers for formal runs.
set -euo pipefail

WORKSPACE="${WORKSPACE:-/path/to/KTAscendRL}"
cd "$WORKSPACE"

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
export PYTHONUNBUFFERED=1
export RAY_DEDUP_LOGS=0
export ASCEND_GLOBAL_LOG_LEVEL=3
export ASCEND_SLOG_PRINT_TO_STDOUT=0
export HCCL_CONNECT_TIMEOUT="${HCCL_CONNECT_TIMEOUT:-3600}"
export HCCL_EXEC_TIMEOUT="${HCCL_EXEC_TIMEOUT:-3600}"
export HCCL_IF_BASE_PORT="${HCCL_IF_BASE_PORT:-64033}"
export HCCL_OP_EXPANSION_MODE="${HCCL_OP_EXPANSION_MODE:-AIV}"
export DISABLE_L2_CACHE="${DISABLE_L2_CACHE:-1}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export WANDB_DIR="$WORKSPACE/logs"

HOST="$(hostname)"
NNODES="${NNODES:-1}"
N_GPUS_PER_NODE="${N_GPUS_PER_NODE:-8}"
MASTER_PORT="${MASTER_PORT:-29500}"
RDZV_TIMEOUT="${RDZV_TIMEOUT:-900}"

cluster_name() {
    local h="$1"
    h="$(echo "$h" | sed -E 's/-(master|worker)-[0-9]+$//')"
    echo "$h"
}

derive_master_addr() {
    if [ -n "${MASTER_ADDR:-}" ]; then
        echo "$MASTER_ADDR"
    elif [ "$NNODES" = "1" ]; then
        echo "127.0.0.1"
    elif [[ "$HOST" == *"-master-"* ]]; then
        echo "$HOST"
    elif [[ "$HOST" == *"-worker-"* ]]; then
        echo "$HOST" | sed -E 's/-worker-[0-9]+$/-master-0/'
    else
        echo "$(cluster_name "$HOST")-master-0"
    fi
}

derive_node_rank() {
    if [ -n "${NODE_RANK:-}" ]; then
        echo "$NODE_RANK"
    elif [[ "$HOST" == *"-master-"* ]]; then
        echo 0
    elif [[ "$HOST" =~ -worker-([0-9]+)$ ]]; then
        echo $((BASH_REMATCH[1] + 1))
    else
        echo 0
    fi
}

wait_for_master() {
    local host="$1"
    local port="$2"
    local timeout="$3"
    python - "$host" "$port" "$timeout" <<'PY'
import socket
import sys
import time

host = sys.argv[1]
port = int(sys.argv[2])
deadline = time.time() + int(sys.argv[3])
last = None
while time.time() < deadline:
    try:
        with socket.create_connection((host, port), timeout=5):
            print(f"OK: {host}:{port} reachable")
            sys.exit(0)
    except Exception as exc:
        last = exc
        time.sleep(5)
print(f"ERROR: timed out waiting for {host}:{port}: {last}", file=sys.stderr)
sys.exit(1)
PY
}

first_ip() {
    hostname -I | awk '{print $1}'
}

log_npu_allocation() {
    echo "---------- NPU allocation probe ----------"
    echo "ASCEND_RT_VISIBLE_DEVICES=${ASCEND_RT_VISIBLE_DEVICES:-<unset>}"
    echo "NPU_VISIBLE_DEVICES=${NPU_VISIBLE_DEVICES:-<unset>}"
    echo "requested nproc_per_node=$N_GPUS_PER_NODE"
    if command -v npu-smi >/dev/null 2>&1; then
        npu-smi info || true
    else
        echo "npu-smi not found"
    fi
    if compgen -G "/dev/davinci[0-9]*" >/dev/null; then
        echo -n "davinci device files: "
        ls /dev/davinci[0-9]* 2>/dev/null | wc -l
    else
        echo "davinci device files: 0"
    fi
    echo "------------------------------------------"
}

resolve_host() {
    local host="$1"
    python - "$host" <<'PY'
import socket
import sys

host = sys.argv[1]
try:
    infos = socket.getaddrinfo(host, None, socket.AF_INET, socket.SOCK_STREAM)
    print(infos[0][4][0])
except Exception as exc:
    print(f"UNRESOLVED:{host}:{exc}")
PY
}

MODEL_PATH="${MODEL_PATH:-/path/to/workspace/models/Qwen3-8B-Base}"
DATA_DIR="${DATA_DIR:-$WORKSPACE/data/coderl_cold_start_sft_api_think_qwen35_n100_v3_clean}"
EXP_NAME="${EXP_NAME:-coderl-8b-base-protocol-sft-megatron-$(date +%m%d_%H%M)}"
SAVE_DIR="${SAVE_DIR:-$WORKSPACE/checkpoints/$EXP_NAME}"
LOG_DIR="${LOG_DIR:-$WORKSPACE/logs}"
LOGFILE="$LOG_DIR/${EXP_NAME}_${HOST}.log"
MASTER_ADDR="$(derive_master_addr)"
NODE_RANK="$(derive_node_rank)"
MASTER_IP="$(resolve_host "$MASTER_ADDR")"
LOCAL_IP="$(first_ip)"


TRAIN_BATCH_SIZE="${TRAIN_BATCH_SIZE:-16}"
MICRO_BATCH_SIZE_PER_GPU="${MICRO_BATCH_SIZE_PER_GPU:-1}"
MAX_LENGTH="${MAX_LENGTH:-8192}"
TOTAL_EPOCHS="${TOTAL_EPOCHS:-1}"
TOTAL_TRAINING_STEPS="${TOTAL_TRAINING_STEPS:-}"
SAVE_FREQ="${SAVE_FREQ:-after_each_epoch}"
TEST_FREQ="${TEST_FREQ:--1}"
LR="${LR:-2e-6}"
MIN_LR="${MIN_LR:-2e-7}"
LR_WARMUP_STEPS="${LR_WARMUP_STEPS:-1}"
TRAIN_MAX_SAMPLES="${TRAIN_MAX_SAMPLES:--1}"
VAL_MAX_SAMPLES="${VAL_MAX_SAMPLES:--1}"
RESUME_MODE="${RESUME_MODE:-auto}"

TRAIN_TP="${TRAIN_TP:-2}"
TRAIN_PP="${TRAIN_PP:-1}"
TRAIN_CP="${TRAIN_CP:-1}"
TRAIN_VPP="${TRAIN_VPP:-null}"
USE_REMOVE_PADDING="${USE_REMOVE_PADDING:-true}"
PAD_MODE="${PAD_MODE:-no_padding}"
# Qwen3 chat templates can insert an empty <think></think> block when
# enable_thinking=False. The CodeRL SFT target should match the default
# generation prompt unless an experiment explicitly opts into the column.
DATA_ENABLE_THINKING_KEY="${DATA_ENABLE_THINKING_KEY:-__disabled_enable_thinking__}"
IGNORE_INPUT_IDS_MISMATCH="${IGNORE_INPUT_IDS_MISMATCH:-True}"
DATA_LOSS_MASK_STYLE="${DATA_LOSS_MASK_STYLE:-qwen_megatron}"
DATA_MASK_PROMPT="${DATA_MASK_PROMPT:-True}"
DATA_MASK_CHATML_ROLE="${DATA_MASK_CHATML_ROLE:-True}"
DATA_APPEND_EOD="${DATA_APPEND_EOD:-True}"

if [ -z "${TRAINER_LOGGER:-}" ]; then
    if [ -n "${WANDB_API_KEY:-}" ]; then
        TRAINER_LOGGER='["console","tensorboard","wandb"]'
    else
        TRAINER_LOGGER='["console","tensorboard"]'
        export WANDB_MODE="${WANDB_MODE:-disabled}"
    fi
fi

TOTAL_STEPS_ARG=()
if [ -n "$TOTAL_TRAINING_STEPS" ]; then
    TOTAL_STEPS_ARG=("trainer.total_training_steps=$TOTAL_TRAINING_STEPS")
fi

mkdir -p "$SAVE_DIR" "$LOG_DIR"

echo "=========================================="
echo "  CodeRL protocol SFT - Megatron/MindSpeed"
echo "  model:       $MODEL_PATH"
echo "  data:        $DATA_DIR"
echo "  save:        $SAVE_DIR"
echo "  host:        $HOST"
echo "  nnodes:      $NNODES"
echo "  node_rank:   $NODE_RANK"
echo "  npus/node:   $N_GPUS_PER_NODE"
echo "  master:      $MASTER_ADDR:$MASTER_PORT"
echo "  master_ip:   $MASTER_IP"
echo "  local_ip:    $LOCAL_IP"
echo "  TP/PP/CP:    $TRAIN_TP/$TRAIN_PP/$TRAIN_CP"
echo "  thinking key:$DATA_ENABLE_THINKING_KEY"
echo "  ignore tmpl: $IGNORE_INPUT_IDS_MISMATCH"
echo "  mask style:  $DATA_LOSS_MASK_STYLE"
echo "  mask prompt: $DATA_MASK_PROMPT"
echo "  mask role:   $DATA_MASK_CHATML_ROLE"
echo "  append eod:  $DATA_APPEND_EOD"
echo "=========================================="
log_npu_allocation

for p in "$PYTHON" "$MODEL_PATH" "$DATA_DIR/train.parquet" "$DATA_DIR/validation.parquet"; do
    if [ -e "$p" ]; then
        echo "OK path: $p"
    else
        echo "MISSING path: $p"
        exit 1
    fi
done

if [ "${CHECK_ONLY:-0}" = "1" ]; then
    echo "CHECK_ONLY complete."
    exit 0
fi

if [ "${CLUSTER_RUN:-0}" != "1" ] && [ "${ALLOW_LOCAL_MEGATRON_SFT:-0}" != "1" ]; then
    echo "ERROR: refusing to start Megatron SFT without CLUSTER_RUN=1."
    echo "Check only: CHECK_ONLY=1 bash scripts/submit_coderl_protocol_sft_megatron.sh"
    echo "Platform:   CLUSTER_RUN=1 bash scripts/submit_coderl_protocol_sft_megatron.sh"
    exit 2
fi

exec > >(stdbuf -oL tee -a "$LOGFILE") 2> >(stdbuf -oL tee -a "$LOGFILE" >&2)
log_npu_allocation

if [ "$NODE_RANK" != "0" ]; then
    wait_for_master "$MASTER_ADDR" "$MASTER_PORT" "$RDZV_TIMEOUT"
fi

torchrun \
    --nnodes="$NNODES" \
    --node_rank="$NODE_RANK" \
    --nproc_per_node="$N_GPUS_PER_NODE" \
    --master_addr="$MASTER_ADDR" \
    --master_port="$MASTER_PORT" \
    -m verl.trainer.sft_trainer \
    data.train_files="$DATA_DIR/train.parquet" \
    data.val_files="$DATA_DIR/validation.parquet" \
    data.messages_key=messages \
    data.enable_thinking_key="$DATA_ENABLE_THINKING_KEY" \
    data.train_batch_size="$TRAIN_BATCH_SIZE" \
    data.micro_batch_size_per_gpu="$MICRO_BATCH_SIZE_PER_GPU" \
    data.max_length="$MAX_LENGTH" \
    data.max_token_len_per_gpu="$MAX_LENGTH" \
    data.pad_mode="$PAD_MODE" \
    data.truncation=right \
    data.train_max_samples="$TRAIN_MAX_SAMPLES" \
    data.val_max_samples="$VAL_MAX_SAMPLES" \
    data.ignore_input_ids_mismatch="$IGNORE_INPUT_IDS_MISMATCH" \
    +data.loss_mask_style="$DATA_LOSS_MASK_STYLE" \
    +data.mask_prompt="$DATA_MASK_PROMPT" \
    +data.mask_chatml_role="$DATA_MASK_CHATML_ROLE" \
    +data.append_eod="$DATA_APPEND_EOD" \
    data.num_workers=4 \
    optim=megatron \
    optim.lr="$LR" \
    optim.min_lr="$MIN_LR" \
    optim.lr_warmup_steps="$LR_WARMUP_STEPS" \
    optim.weight_decay=0.1 \
    optim.betas="[0.9,0.95]" \
    optim.clip_grad=1.0 \
    optim.lr_decay_style=cosine \
    engine=megatron \
    engine.tensor_model_parallel_size="$TRAIN_TP" \
    engine.pipeline_model_parallel_size="$TRAIN_PP" \
    engine.virtual_pipeline_model_parallel_size="$TRAIN_VPP" \
    engine.context_parallel_size="$TRAIN_CP" \
    engine.use_mbridge=true \
    engine.vanilla_mbridge=true \
    engine.use_dist_checkpointing=false \
    engine.dtype=bfloat16 \
    engine.override_transformer_config.recompute_method=uniform \
    engine.override_transformer_config.recompute_granularity=full \
    engine.override_transformer_config.recompute_num_layers=1 \
    model.path="$MODEL_PATH" \
    model.trust_remote_code=true \
    model.use_remove_padding="$USE_REMOVE_PADDING" \
    model.enable_gradient_checkpointing=true \
    checkpoint.save_contents="[model,optimizer,extra]" \
    trainer.default_local_dir="$SAVE_DIR" \
    trainer.project_name=coderl_protocol_sft_megatron \
    trainer.experiment_name="$EXP_NAME" \
    trainer.logger="$TRAINER_LOGGER" \
    trainer.total_epochs="$TOTAL_EPOCHS" \
    "${TOTAL_STEPS_ARG[@]}" \
    trainer.save_freq="$SAVE_FREQ" \
    trainer.test_freq="$TEST_FREQ" \
    trainer.device=npu \
    trainer.nnodes="$NNODES" \
    trainer.n_gpus_per_node="$N_GPUS_PER_NODE" \
    trainer.resume_mode="$RESUME_MODE"
