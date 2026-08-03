#!/bin/bash
# ============================================================================
# Code RL dense-model Megatron backend（绕过 FSDP hybrid engine 的 NPU bug）
#
# 用法: 通过 scripts/submit_code_rl_megatron.sh 调用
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
export WANDB_DIR="/path/to/KTAscendRL/logs"
mkdir -p "$RAY_TMPDIR" "$HF_HOME"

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
if [ -z "${TRAINER_LOGGER:-}" ]; then
    if [ -n "$WANDB_API_KEY" ]; then
        TRAINER_LOGGER='["console","tensorboard","wandb"]'
    else
        TRAINER_LOGGER='["console","tensorboard"]'
        export WANDB_MODE="${WANDB_MODE:-disabled}"
    fi
fi
export TRAINER_LOGGER
PROXY_URL="http://proxy.example.com:1080"
export http_proxy="$PROXY_URL" https_proxy="$PROXY_URL" HTTP_PROXY="$PROXY_URL" HTTPS_PROXY="$PROXY_URL"
export no_proxy="localhost,127.0.0.1,0.0.0.0,$(hostname),192.168.0.0/16,10.0.0.0/8"
export NO_PROXY="$no_proxy"

# ── 路径 ──
WORKSPACE="/path/to/KTAscendRL"
DATA_DIR="$WORKSPACE/data"
MODEL_LABEL="${MODEL_LABEL:-4b}"
MODEL_PATH="${MODEL_PATH:-/path/to/workspace/models/Qwen3-4B-Instruct-2507}"
REWARD_SCRIPT="${REWARD_SCRIPT:-$WORKSPACE/scripts/code_rl_reward.py}"
CODE_RL_DATA_DIR="${CODE_RL_DATA_DIR:-$DATA_DIR/code_rl}"
LOG_DIR="$WORKSPACE/logs"
SANDBOX_SRC="$WORKSPACE/SandboxFusion"
SANDBOX_PORT="${SANDBOX_PORT:-8080}"
SANDBOX_URL="${SANDBOX_URL:-http://127.0.0.1:${SANDBOX_PORT}/run_code}"

detect_npus() {
    local detected=""
    if command -v npu-smi >/dev/null 2>&1; then
        detected=$(npu-smi info 2>/dev/null | grep -c "Ascend910" || true)
    fi
    if [ -z "$detected" ] || [ "$detected" -eq 0 ] 2>/dev/null; then
        detected=$(ls /dev/davinci[0-9]* 2>/dev/null | wc -l)
    fi
    [ -z "$detected" ] || [ "$detected" -eq 0 ] 2>/dev/null && detected=8
    echo "$detected"
}

N_GPUS="${N_GPUS_PER_NODE:-$(detect_npus)}"

# ── Megatron 并行配置 ──
# 4B dense 模型：TP=1, PP=1, CP=1 (训练), TP=1 (推理)
# 不需要 PP/CP/EP，4B 模型够小
TRAIN_TP="${TRAIN_TP:-2}"
TRAIN_PP="${TRAIN_PP:-1}"
TRAIN_CP="${TRAIN_CP:-1}"
INFER_TP="${INFER_TP:-1}"

EXP="${EXP_NAME:-code_rl_${MODEL_LABEL}_megatron_$(date +%m%d_%H%M)}"
CKPT_PATH="$WORKSPACE/checkpoints/$EXP"
LOGFILE="$LOG_DIR/${EXP}.log"
LOG_VAL_GENERATIONS="${LOG_VAL_GENERATIONS:-20}"
ROLLOUT_DATA_DIR="${ROLLOUT_DATA_DIR:-$CKPT_PATH/rollout_logs}"
TRAIN_BATCH_SIZE="${TRAIN_BATCH_SIZE:-16}"
PPO_MINI_BATCH_SIZE="${PPO_MINI_BATCH_SIZE:-16}"
ROLLOUT_N="${ROLLOUT_N:-4}"
TRAIN_MAX_SAMPLES="${TRAIN_MAX_SAMPLES:-}"
VAL_MAX_SAMPLES="${VAL_MAX_SAMPLES:-}"
ROLLOUT_GPU_MEMORY_UTILIZATION="${ROLLOUT_GPU_MEMORY_UTILIZATION:-0.5}"
ROLLOUT_MAX_NUM_BATCHED_TOKENS="${ROLLOUT_MAX_NUM_BATCHED_TOKENS:-10240}"
ROLLOUT_MAX_MODEL_LEN="${ROLLOUT_MAX_MODEL_LEN:-10240}"
ROLLOUT_MAX_NUM_SEQS="${ROLLOUT_MAX_NUM_SEQS:-1024}"
ROLLOUT_TEMPERATURE="${ROLLOUT_TEMPERATURE:-0.9}"
ROLLOUT_TOP_P="${ROLLOUT_TOP_P:-1.0}"
ACTOR_PPO_MAX_TOKEN_LEN_PER_GPU="${ACTOR_PPO_MAX_TOKEN_LEN_PER_GPU:-10240}"
ACTOR_LR="${ACTOR_LR:-1e-6}"
MAX_PROMPT_LENGTH="${MAX_PROMPT_LENGTH:-2048}"
MAX_RESPONSE_LENGTH="${MAX_RESPONSE_LENGTH:-8192}"
REWARD_TIMEOUT="${REWARD_TIMEOUT:-10}"
REWARD_MAX_CASES="${REWARD_MAX_CASES:-20}"
REWARD_PARALLEL="${REWARD_PARALLEL:-4}"
ACTOR_PARAM_OFFLOAD="${ACTOR_PARAM_OFFLOAD:-False}"
ACTOR_GRAD_OFFLOAD="${ACTOR_GRAD_OFFLOAD:-False}"
ACTOR_OPTIMIZER_OFFLOAD="${ACTOR_OPTIMIZER_OFFLOAD:-False}"
REF_PARAM_OFFLOAD="${REF_PARAM_OFFLOAD:-False}"
SAVE_FREQ="${SAVE_FREQ:-2}"
TEST_FREQ="${TEST_FREQ:-50}"
TOTAL_EPOCHS="${TOTAL_EPOCHS:-3}"
TOTAL_TRAINING_STEPS="${TOTAL_TRAINING_STEPS:-}"
VAL_BEFORE_TRAIN="${VAL_BEFORE_TRAIN:-True}"
SKIP_FINAL_VALIDATION="${SKIP_FINAL_VALIDATION:-0}"
CHECK_ONLY="${CHECK_ONLY:-0}"
DRY_RUN="${DRY_RUN:-0}"
CODE_R1_PROMPT="${CODE_R1_PROMPT:-0}"
DATASET_ARGS=()
if [ "$CODE_R1_PROMPT" = "1" ]; then
    DATASET_ARGS+=("data.custom_cls.path=$WORKSPACE/scripts/code_r1_prompt_dataset.py")
    DATASET_ARGS+=("data.custom_cls.name=CodeR1PromptDataset")
fi

# spec-decode (ngram/mtp) rollout args — ONLY added when MTP_ENABLE=True (keys aren't in the
# composed yaml, so use +; when off, add nothing so normal runs are unaffected).
MTP_ARGS=()
if [ "${MTP_ENABLE:-False}" = "True" ]; then
    MTP_ARGS+=("++actor_rollout_ref.rollout.mtp.enable=True")
    MTP_ARGS+=("++actor_rollout_ref.rollout.mtp.enable_rollout=True")
    MTP_ARGS+=("++actor_rollout_ref.rollout.mtp.method=${MTP_METHOD:-ngram}")
    MTP_ARGS+=("++actor_rollout_ref.rollout.mtp.num_speculative_tokens=${MTP_NUM_SPEC:-4}")
fi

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

    local train_samples="$TRAIN_MAX_SAMPLES"
    if [ -z "$train_samples" ]; then
        train_samples="$("$PYTHON" - <<PY
import pyarrow.parquet as pq
print(pq.ParquetFile("$CODE_RL_DATA_DIR/train.parquet").metadata.num_rows)
PY
)"
    fi
    if ! [[ "$train_samples" =~ ^[0-9]+$ ]] || [ "$train_samples" -le 0 ]; then
        echo "ERROR: cannot infer positive train sample count, got: $train_samples"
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
mkdir -p "$CKPT_PATH" "$LOG_DIR" "$ROLLOUT_DATA_DIR"

echo "=========================================="
echo "  Code RL ${MODEL_LABEL} — Megatron Backend"
echo "  NPUs:   $N_GPUS"
echo "  Model:  $MODEL_PATH"
echo "  Data:   $CODE_RL_DATA_DIR"
echo "  Log:    $LOGFILE"
echo "  Logger: $TRAINER_LOGGER"
echo "  Reward: $REWARD_SCRIPT"
echo "  Code-R1 prompt: $CODE_R1_PROMPT"
echo "  TP/PP/CP train: $TRAIN_TP/$TRAIN_PP/$TRAIN_CP"
echo "  TP rollout:     $INFER_TP"
echo "=========================================="

validate_paths() {
    for p in "$PYTHON" "$MODEL_PATH" "$CODE_RL_DATA_DIR/train.parquet" "$CODE_RL_DATA_DIR/validation.parquet" "$REWARD_SCRIPT"; do
        if [ -e "$p" ]; then
            echo "OK path: $p"
        else
            echo "MISSING path: $p"
            exit 1
        fi
    done
}

if [ "$CHECK_ONLY" = "1" ]; then
    validate_paths
    echo "CHECK_ONLY complete."
    exit 0
fi

if [ "$DRY_RUN" = "1" ]; then
    validate_paths
    echo "DRY_RUN=1 complete; exiting before Sandbox/Ray/training."
    exit 0
fi

# ── SandboxFusion ──
SANDBOX_PID=""
cleanup() {
    [ -n "$SANDBOX_PID" ] && kill "$SANDBOX_PID" 2>/dev/null || true
}
trap cleanup EXIT

SANDBOX_CONDA="$CONDA_BASE/envs/sandbox"
SANDBOX_PYTHON="$SANDBOX_CONDA/bin/python"
PING_URL="http://127.0.0.1:${SANDBOX_PORT}/v1/ping"

if [ ! -x "$SANDBOX_PYTHON" ] || [ ! -d "$SANDBOX_SRC" ]; then
    echo "ERROR: SandboxFusion env/source not found: $SANDBOX_PYTHON / $SANDBOX_SRC"
    exit 1
fi

if curl -s "$PING_URL" 2>/dev/null | grep -q pong; then
    echo "Reusing existing SandboxFusion on $PING_URL"
else
    if command -v ss >/dev/null 2>&1 && ss -ltnp 2>/dev/null | grep -q ":${SANDBOX_PORT} "; then
        echo "ERROR: port $SANDBOX_PORT is already in use but is not a healthy SandboxFusion service."
        ss -ltnp 2>/dev/null | grep ":${SANDBOX_PORT} " || true
        exit 1
    fi

    echo "Starting SandboxFusion..."
    (cd "$SANDBOX_SRC" && "$SANDBOX_PYTHON" -m uvicorn sandbox.server.server:app \
        --host 0.0.0.0 --port $SANDBOX_PORT --log-level warning) \
        > "$LOG_DIR/sandbox_${EXP}.log" 2>&1 &
    SANDBOX_PID=$!
    for i in $(seq 1 30); do
        if curl -s "$PING_URL" 2>/dev/null | grep -q pong; then
            echo "  SandboxFusion ready (PID=$SANDBOX_PID)"
            break
        fi
        sleep 2
        if [ "$i" -eq 30 ]; then
            echo "ERROR: SandboxFusion did not become ready. Log: $LOG_DIR/sandbox_${EXP}.log"
            tail -120 "$LOG_DIR/sandbox_${EXP}.log" || true
            exit 1
        fi
    done
fi

echo "Testing SandboxFusion endpoint: $SANDBOX_URL"
SANDBOX_TEST_RESULT=$(curl -fsS -X POST "$SANDBOX_URL" \
    -H "Content-Type: application/json" \
    -d '{"code":"print(1+1)","language":"python","run_timeout":10,"compile_timeout":10}' 2>&1) || {
    echo "ERROR: SandboxFusion run_code test failed"
    echo "$SANDBOX_TEST_RESULT"
    tail -120 "$LOG_DIR/sandbox_${EXP}.log" || true
    exit 1
}
echo "SandboxFusion run_code test: $SANDBOX_TEST_RESULT"
echo "$SANDBOX_TEST_RESULT" | grep -q '"status":"Success"' || {
    echo "ERROR: SandboxFusion returned non-success"
    exit 1
}

# ── Ray ──
ray stop --force 2>/dev/null || true
sleep 2

# ── 训练 ──
echo "Starting Code RL ${MODEL_LABEL} Megatron training..."

$PYTHON -m verl.trainer.main_ppo \
    --config-name='ppo_megatron_trainer.yaml' \
    algorithm.adv_estimator=grpo \
    data.train_files="$CODE_RL_DATA_DIR/train.parquet" \
    data.val_files="$CODE_RL_DATA_DIR/validation.parquet" \
    data.train_batch_size=$TRAIN_BATCH_SIZE \
    ${TRAIN_MAX_SAMPLES:+data.train_max_samples=$TRAIN_MAX_SAMPLES} \
    ${VAL_MAX_SAMPLES:+data.val_max_samples=$VAL_MAX_SAMPLES} \
    data.max_prompt_length=$MAX_PROMPT_LENGTH \
    data.max_response_length=$MAX_RESPONSE_LENGTH \
    data.filter_overlong_prompts=True \
    data.truncation='error' \
    "${DATASET_ARGS[@]}" \
    custom_reward_function.path="$REWARD_SCRIPT" \
    custom_reward_function.name=compute_score \
    +custom_reward_function.reward_kwargs.sandbox_url="$SANDBOX_URL" \
    +custom_reward_function.reward_kwargs.timeout=$REWARD_TIMEOUT \
    +custom_reward_function.reward_kwargs.max_cases=$REWARD_MAX_CASES \
    +custom_reward_function.reward_kwargs.parallel=$REWARD_PARALLEL \
    actor_rollout_ref.model.path=$MODEL_PATH \
    actor_rollout_ref.actor.optim.lr=$ACTOR_LR \
    actor_rollout_ref.actor.use_kl_loss=${USE_KL_LOSS:-True} \
    actor_rollout_ref.actor.kl_loss_coef=${KL_LOSS_COEF:-0.001} \
    actor_rollout_ref.actor.kl_loss_type=low_var_kl \
    actor_rollout_ref.actor.clip_ratio_low=0.2 \
    actor_rollout_ref.actor.clip_ratio_high=${CLIP_RATIO_HIGH:-0.28} \
    actor_rollout_ref.actor.use_dynamic_bsz=True \
    actor_rollout_ref.actor.ppo_mini_batch_size=$PPO_MINI_BATCH_SIZE \
    actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=1 \
    actor_rollout_ref.actor.ppo_max_token_len_per_gpu=$ACTOR_PPO_MAX_TOKEN_LEN_PER_GPU \
    actor_rollout_ref.actor.megatron.tensor_model_parallel_size=$TRAIN_TP \
    actor_rollout_ref.actor.megatron.pipeline_model_parallel_size=$TRAIN_PP \
    actor_rollout_ref.actor.megatron.context_parallel_size=$TRAIN_CP \
    actor_rollout_ref.actor.megatron.param_offload=$ACTOR_PARAM_OFFLOAD \
    actor_rollout_ref.actor.megatron.grad_offload=$ACTOR_GRAD_OFFLOAD \
    actor_rollout_ref.actor.megatron.optimizer_offload=$ACTOR_OPTIMIZER_OFFLOAD \
    actor_rollout_ref.actor.load_weight=True \
    actor_rollout_ref.actor.megatron.use_dist_checkpointing=False \
    actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=1 \
    actor_rollout_ref.ref.megatron.param_offload=$REF_PARAM_OFFLOAD \
    actor_rollout_ref.ref.megatron.context_parallel_size=$TRAIN_CP \
    actor_rollout_ref.ref.load_weight=True \
    actor_rollout_ref.ref.megatron.use_dist_checkpointing=False \
    actor_rollout_ref.rollout.name=vllm \
    actor_rollout_ref.rollout.mode=async \
    actor_rollout_ref.rollout.tensor_model_parallel_size=$INFER_TP \
    actor_rollout_ref.rollout.gpu_memory_utilization=$ROLLOUT_GPU_MEMORY_UTILIZATION \
    actor_rollout_ref.rollout.enable_chunked_prefill=True \
    actor_rollout_ref.rollout.enforce_eager=${ROLLOUT_ENFORCE_EAGER:-False} \
    actor_rollout_ref.rollout.free_cache_engine=True \
    actor_rollout_ref.rollout.max_num_batched_tokens=$ROLLOUT_MAX_NUM_BATCHED_TOKENS \
    actor_rollout_ref.rollout.max_model_len=$ROLLOUT_MAX_MODEL_LEN \
    actor_rollout_ref.rollout.max_num_seqs=$ROLLOUT_MAX_NUM_SEQS \
    actor_rollout_ref.rollout.n=$ROLLOUT_N \
    actor_rollout_ref.rollout.temperature=$ROLLOUT_TEMPERATURE \
    actor_rollout_ref.rollout.top_p=$ROLLOUT_TOP_P \
    ${MTP_ARGS[@]+"${MTP_ARGS[@]}"} \
    +actor_rollout_ref.actor.megatron.override_transformer_config.position_embedding_type='rope' \
    +actor_rollout_ref.actor.megatron.override_transformer_config.use_flash_attn=True \
    +actor_rollout_ref.actor.megatron.override_transformer_config.recompute_granularity='full' \
    +actor_rollout_ref.actor.megatron.override_transformer_config.recompute_method='uniform' \
    +actor_rollout_ref.actor.megatron.override_transformer_config.recompute_num_layers=1 \
    +actor_rollout_ref.actor.megatron.override_transformer_config.context_parallel_size=$TRAIN_CP \
    +actor_rollout_ref.actor.megatron.override_transformer_config.use_fused_rmsnorm=${FUSE_RMSNORM:-False} \
    +actor_rollout_ref.actor.megatron.override_transformer_config.use_fused_swiglu=${FUSE_SWIGLU:-False} \
    +actor_rollout_ref.actor.megatron.override_transformer_config.use_fused_rotary_pos_emb=${FUSE_ROPE:-False} \
    +actor_rollout_ref.actor.megatron.override_transformer_config.use_ascend_coc=${USE_COC:-False} \
    trainer.critic_warmup=0 \
    trainer.logger="$TRAINER_LOGGER" \
    trainer.project_name="verl_code_rl_megatron" \
    +trainer.wandb_proxy="${WANDB_PROXY:-}" \
    trainer.experiment_name=$EXP \
    trainer.default_local_dir=$CKPT_PATH \
    trainer.val_before_train=$VAL_BEFORE_TRAIN \
    trainer.n_gpus_per_node=$N_GPUS \
    trainer.nnodes=1 \
    trainer.save_freq=$SAVE_FREQ \
    trainer.max_actor_ckpt_to_keep=${MAX_ACTOR_CKPT_TO_KEEP:-5} \
    trainer.max_critic_ckpt_to_keep=${MAX_CRITIC_CKPT_TO_KEEP:-5} \
    trainer.test_freq=$TEST_FREQ \
    trainer.skip_final_validation=$SKIP_FINAL_VALIDATION \
    trainer.total_epochs=$TOTAL_EPOCHS \
    ${TOTAL_TRAINING_STEPS:+trainer.total_training_steps=$TOTAL_TRAINING_STEPS} \
    trainer.log_val_generations=$LOG_VAL_GENERATIONS \
    trainer.rollout_data_dir=$ROLLOUT_DATA_DIR \
    trainer.device=npu \
    2>&1 | tee "$LOGFILE"

if [ "${RUN_LCB_AFTER_TRAIN:-0}" = "1" ]; then
    echo "$(date '+%F %T') RUN_LCB_AFTER_TRAIN=1, launching LCB on latest checkpoint..." | tee -a "$LOGFILE"
    CKPT_PATH="$CKPT_PATH" \
    EXP_NAME="$EXP" \
    LOG_DIR="$LOG_DIR" \
        bash "$WORKSPACE/scripts/run_lcb_after_coderl_train.sh" 2>&1 | tee -a "$LOGFILE"
fi
