#!/usr/bin/env bash
# Continued-SFT PROBE on Qwen3-8B from POPE step60, on verified teaching traces
# (L1 gold-strict + L3 consensus variants). Tests the core hypothesis: does SFT
# INSTALL solving circuits (the 54% capability gap) -> v6 lift? Reuses ms-swift
# env/parallel from megatron_ascend_sft/common.sh; `sft` (not rlhf dpo).
set -euo pipefail
MS_DIR=/path/to/workspace/workspace/megatron_ascend_sft/scripts/ms_swift
SCRIPT_DIR="${MS_DIR}"   # common.sh derives REPO_ROOT from SCRIPT_DIR
KT=/path/to/KTAscendRL
# CRITICAL: set MODEL/DATA defaults BEFORE sourcing common.sh (its ${VAR:-} wins otherwise).
: "${MODEL_PATH:=${KT}/checkpoints/cr8b-rl-pope-step200-0618/global_step_60/actor/huggingface}"
: "${TRAIN_DATA:=${KT}/data/pope/sft_teach_dataset.jsonl}"
export MODEL_PATH TRAIN_DATA
# shellcheck disable=SC1091
source "${MS_DIR}/common.sh"
ensure_runtime
activate_ascend_env
ASCEND_RT_VISIBLE_DEVICES="${ASCEND_RT_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}"
NPROC_PER_NODE="${NPROC_PER_NODE:-8}"
MASTER_PORT="${MASTER_PORT:-29622}"
OUTPUT_DIR="${OUTPUT_DIR:-${KT}/output/sft/qwen3_8b_teach_probe}"
TUNER_TYPE="${TUNER_TYPE:-full}"          # full = real circuit-installation test (traces are short, fits)
MAX_LENGTH="${MAX_LENGTH:-8192}"          # traces ~2-4k tok; 8192 generous, keeps full SFT feasible
LEARNING_RATE="${LEARNING_RATE:-1e-5}"
NUM_TRAIN_EPOCHS="${NUM_TRAIN_EPOCHS:-3}" # small data (~2823) -> a few epochs
PER_DEVICE_TRAIN_BATCH_SIZE="${PER_DEVICE_TRAIN_BATCH_SIZE:-1}"
GRADIENT_ACCUMULATION_STEPS="${GRADIENT_ACCUMULATION_STEPS:-8}"
SAVE_STEPS="${SAVE_STEPS:-40}"
LOGGING_STEPS="${LOGGING_STEPS:-5}"
WARMUP_RATIO="${WARMUP_RATIO:-0.05}"
DEEPSPEED="${DEEPSPEED:-zero3}"
REPORT_TO="${REPORT_TO:-none}"
LORA_RANK="${LORA_RANK:-32}"; LORA_ALPHA="${LORA_ALPHA:-64}"

export ASCEND_RT_VISIBLE_DEVICES NPROC_PER_NODE MASTER_PORT
mkdir -p "${OUTPUT_DIR}"
print_runtime_summary 2>/dev/null || true

cmd=(
    sft
    --model "${MODEL_PATH}"
    --model_type "${MODEL_TYPE:-qwen3}"
    --template "${TEMPLATE:-qwen3}"
    --dataset "${TRAIN_DATA}"
    --tuner_type "${TUNER_TYPE}"
    --torch_dtype bfloat16
    --ddp_backend hccl
    --num_train_epochs "${NUM_TRAIN_EPOCHS}"
    --per_device_train_batch_size "${PER_DEVICE_TRAIN_BATCH_SIZE}"
    --learning_rate "${LEARNING_RATE}"
    --gradient_accumulation_steps "${GRADIENT_ACCUMULATION_STEPS}"
    --save_strategy steps
    --save_steps "${SAVE_STEPS}"
    --logging_steps "${LOGGING_STEPS}"
    --max_length "${MAX_LENGTH}"
    --truncation_strategy "${TRUNC:-delete}"
    --gradient_checkpointing true
    --warmup_ratio "${WARMUP_RATIO}"
    --dataset_num_proc 4
    --dataloader_num_workers 2
    --report_to "${REPORT_TO}"
    --save_only_model true
    --output_dir "${OUTPUT_DIR}"
)
[[ "${TUNER_TYPE}" == "lora" ]] && cmd+=(--lora_rank "${LORA_RANK}" --lora_alpha "${LORA_ALPHA}")
[[ -n "${DEEPSPEED}" && "${DEEPSPEED}" != "none" ]] && cmd+=(--deepspeed "${DEEPSPEED}")
[[ "${SP_SIZE:-1}" != "1" ]] && cmd+=(--sequence_parallel_size "${SP_SIZE}")
[[ "${MAX_STEPS:--1}" != "-1" ]] && cmd+=(--max_steps "${MAX_STEPS}")
echo "[CFG] SFT MODEL=${MODEL_PATH} DATA=${TRAIN_DATA} TUNER=${TUNER_TYPE} EPOCHS=${NUM_TRAIN_EPOCHS} MAXLEN=${MAX_LENGTH}"
set -x
swift_cli "${cmd[@]}" "$@"
