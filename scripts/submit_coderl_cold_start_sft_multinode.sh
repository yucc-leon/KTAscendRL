#!/bin/bash
# Deprecated diagnostic only: multi-node FSDP CodeRL protocol cold-start SFT.
#
# Run this same script on every pod in a 2-node platform task. It derives the
# master hostname from the platform master/worker pod name pattern and launches
# torchrun on all nodes.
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
    echo "To reproduce the diagnostic only: ALLOW_FSDP_DIAGNOSTIC=1 bash $0"
    exit 2
fi

set +eu
source /usr/local/Ascend/ascend-toolkit/set_env.sh 2>/dev/null || true
source /usr/local/Ascend/nnal/atb/set_env.sh 2>/dev/null || true
source /usr/local/Ascend/nnal/asdsip/set_env.sh 2>/dev/null || true
set -eu

CONDA_BASE="${CONDA_BASE:-/path/to/workspace/miniforge3}"
ENV_NAME="${ENV_NAME:-verl-megatron}"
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
export HCCL_HOST_SOCKET_PORT_RANGE="${HCCL_HOST_SOCKET_PORT_RANGE:-60000-60050}"
export HCCL_NPU_SOCKET_PORT_RANGE="${HCCL_NPU_SOCKET_PORT_RANGE:-61000-61050}"
export HCCL_IF_BASE_PORT="${HCCL_IF_BASE_PORT:-64033}"
export HCCL_OP_EXPANSION_MODE="${HCCL_OP_EXPANSION_MODE:-AIV}"
export DISABLE_L2_CACHE="${DISABLE_L2_CACHE:-1}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export WANDB_DIR="$WORKSPACE/logs"

HOST="$(hostname)"
NNODES="${NNODES:-2}"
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

build_visible_devices() {
    local n="$1"
    python - "$n" <<'PY'
import sys

n = int(sys.argv[1])
print(",".join(str(i) for i in range(n)))
PY
}

first_ip() {
    hostname -I | awk '{print $1}'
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

MODEL_PATH="${MODEL_PATH:-/path/to/workspace/models/Qwen3-8B-Base}"
DATA_DIR="${DATA_DIR:-$WORKSPACE/data/coderl_cold_start_sft_answer_only}"
EXP_NAME="${EXP_NAME:-coderl-8b-base-coldstart-sft-mn-$(date +%m%d_%H%M)}"
SAVE_DIR="${SAVE_DIR:-$WORKSPACE/checkpoints/$EXP_NAME}"
LOG_DIR="${LOG_DIR:-$WORKSPACE/logs}"
MASTER_ADDR="$(derive_master_addr)"
NODE_RANK="$(derive_node_rank)"
MASTER_IP="$(resolve_host "$MASTER_ADDR")"
LOCAL_IP="$(first_ip)"
LOGFILE="$LOG_DIR/${EXP_NAME}_${HOST}.log"

export ASCEND_RT_VISIBLE_DEVICES="${ASCEND_RT_VISIBLE_DEVICES:-$(build_visible_devices "$N_GPUS_PER_NODE")}"

TRAIN_BATCH_SIZE="${TRAIN_BATCH_SIZE:-64}"
MICRO_BATCH_SIZE_PER_GPU="${MICRO_BATCH_SIZE_PER_GPU:-1}"
MAX_LENGTH="${MAX_LENGTH:-8192}"
TOTAL_EPOCHS="${TOTAL_EPOCHS:-1}"
TOTAL_TRAINING_STEPS="${TOTAL_TRAINING_STEPS:-}"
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
exec > >(stdbuf -oL tee -a "$LOGFILE") 2> >(stdbuf -oL tee -a "$LOGFILE" >&2)

echo "=========================================="
echo "  CodeRL cold-start SFT multi-node"
echo "  host:        $HOST"
echo "  node_rank:   $NODE_RANK"
echo "  nnodes:      $NNODES"
echo "  npus/node:   $N_GPUS_PER_NODE"
echo "  master:      $MASTER_ADDR:$MASTER_PORT"
echo "  master_ip:   $MASTER_IP"
echo "  local_ip:    $LOCAL_IP"
echo "  devices:     $ASCEND_RT_VISIBLE_DEVICES"
echo "  model:       $MODEL_PATH"
echo "  data:        $DATA_DIR"
echo "  save:        $SAVE_DIR"
echo "=========================================="

for p in "$CONDA_BASE/envs/$ENV_NAME/bin/python" "$MODEL_PATH" "$DATA_DIR/train.parquet" "$DATA_DIR/validation.parquet"; do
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

if [ "$NODE_RANK" != "0" ]; then
    wait_for_master "$MASTER_ADDR" "$MASTER_PORT" "$RDZV_TIMEOUT"
fi

TOTAL_STEPS_ARG=()
if [ -n "$TOTAL_TRAINING_STEPS" ]; then
    TOTAL_STEPS_ARG=("trainer.total_training_steps=$TOTAL_TRAINING_STEPS")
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
    "${TOTAL_STEPS_ARG[@]}" \
    trainer.save_freq="$SAVE_FREQ" \
    trainer.test_freq="$TEST_FREQ" \
    trainer.device=npu \
    trainer.nnodes="$NNODES" \
    trainer.n_gpus_per_node="$N_GPUS_PER_NODE"
