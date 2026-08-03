#!/usr/bin/env bash
# Delta-learning DPO on Qwen3-8B (from step200 RL ckpt) to treat overthinking:
# pairs = (short+correct ≻ long+wrong) so the model implicitly learns to converge, not overthink-truncate.
# Reuses ms-swift env/parallel from megatron_ascend_sft/common.sh; swaps `sft` -> `rlhf --rlhf_type dpo`.
set -euo pipefail
MS_DIR=/path/to/workspace/workspace/megatron_ascend_sft/scripts/ms_swift
SCRIPT_DIR="${MS_DIR}"   # common.sh derives REPO_ROOT from SCRIPT_DIR
# CRITICAL: set MODEL/DATA defaults BEFORE sourcing common.sh. common.sh sets its own ${VAR:-...}
# defaults (base Qwen3-8B + SFT train.jsonl); if we set ours AFTER source, common's win and the run
# silently uses the WRONG model + wrong data (=> 'inputs.rejected is None', 9744 SFT examples).
KT=/path/to/KTAscendRL
: "${MODEL_PATH:=${KT}/models/rl_recovery_step200}"
: "${TRAIN_DATA:=${KT}/data/delta_dpo/pairs.jsonl}"
export MODEL_PATH TRAIN_DATA
# shellcheck disable=SC1091
source "${MS_DIR}/common.sh"
ensure_runtime
activate_ascend_env
ASCEND_RT_VISIBLE_DEVICES="${ASCEND_RT_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}"
NPROC_PER_NODE="${NPROC_PER_NODE:-8}"
MASTER_PORT="${MASTER_PORT:-29620}"
OUTPUT_DIR="${OUTPUT_DIR:-${KT}/output/dpo/qwen3_8b_delta}"   # KT is writable by the pod
TUNER_TYPE="${TUNER_TYPE:-lora}"        # pilot: LoRA = 省显存 + 长序列友好; 有效再 full
MAX_LENGTH="${MAX_LENGTH:-18432}"       # 必须容纳长 rejected(~13.6k token);太小截断 rejected 会毁 delta 信号
BETA="${BETA:-0.1}"
LEARNING_RATE="${LEARNING_RATE:-5e-6}"
NUM_TRAIN_EPOCHS="${NUM_TRAIN_EPOCHS:-1}"
PER_DEVICE_TRAIN_BATCH_SIZE="${PER_DEVICE_TRAIN_BATCH_SIZE:-1}"
GRADIENT_ACCUMULATION_STEPS="${GRADIENT_ACCUMULATION_STEPS:-8}"
SAVE_STEPS="${SAVE_STEPS:-20}"
LOGGING_STEPS="${LOGGING_STEPS:-2}"
WARMUP_RATIO="${WARMUP_RATIO:-0.03}"
DEEPSPEED="${DEEPSPEED:-zero3}"
REPORT_TO="${REPORT_TO:-none}"
LORA_RANK="${LORA_RANK:-32}"
LORA_ALPHA="${LORA_ALPHA:-64}"

export ASCEND_RT_VISIBLE_DEVICES NPROC_PER_NODE MASTER_PORT
mkdir -p "${OUTPUT_DIR}"
print_runtime_summary 2>/dev/null || true

cmd=(
    rlhf
    --rlhf_type dpo
    --beta "${BETA}"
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
if [[ "${TUNER_TYPE}" == "lora" ]]; then
    cmd+=(--lora_rank "${LORA_RANK}" --lora_alpha "${LORA_ALPHA}")
fi
if [[ -n "${DEEPSPEED}" && "${DEEPSPEED}" != "none" ]]; then
    cmd+=(--deepspeed "${DEEPSPEED}")
fi
if [[ "${MAX_STEPS:--1}" != "-1" ]]; then
    cmd+=(--max_steps "${MAX_STEPS}")
fi
# full DPO @ long seq OOMs under plain zero3 (full optim fp32 + ref model + 18432 activation);
# open sequence-parallel (切序列, best for long-seq OOM) or tensor-parallel as needed.
if [[ "${SP_SIZE:-1}" != "1" ]]; then
    cmd+=(--sequence_parallel_size "${SP_SIZE}")
fi
if [[ "${TP_SIZE:-1}" != "1" ]]; then
    cmd+=(--tensor_parallel_size "${TP_SIZE}")
fi
echo "[CFG] MODEL=${MODEL_PATH} TYPE=${MODEL_TYPE:-qwen3} DATA=${TRAIN_DATA} MAXLEN=${MAX_LENGTH} TUNER=${TUNER_TYPE} MAXSTEPS=${MAX_STEPS:--1}"
set -x
swift_cli "${cmd[@]}" "$@"
