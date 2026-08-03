#!/bin/bash
# Generic Search-R1-like GRPO entrypoint for Deep Research training.
set -euo pipefail

WORKSPACE="${WORKSPACE:-/path/to/KTAscendRL}"
CONDA_BASE="${CONDA_BASE:-/path/to/workspace/miniforge3}"
PYTHON="${PYTHON:-$CONDA_BASE/envs/verl-rl-train/bin/python}"
MODEL_PATH="${MODEL_PATH:-/sharedata/sy/code/rl/model/Qwen3-30B-A3B-Base-sft-new-full-iter_0011000-hf}"
DATA_DIR="${DATA_DIR:-$WORKSPACE/data/deepresearch_search_train_parquet}"
TASKS_JSONL="${TASKS_JSONL:-$WORKSPACE/data/deepresearch_search_train/tasks.jsonl}"
DOCS_JSONL="${DOCS_JSONL:-$WORKSPACE/data/deepresearch_search_train/docs.jsonl}"
RUN_DIR="${RUN_DIR:-$WORKSPACE/outputs/deepresearch_search_grpo_$(date +%m%d_%H%M%S)}"
RETRIEVAL_SERVICE_URL="${RETRIEVAL_SERVICE_URL:-http://127.0.0.1:8000/retrieve}"
RETRIEVER_HOST="${RETRIEVER_HOST:-127.0.0.1}"
RETRIEVER_PORT="${RETRIEVER_PORT:-8000}"
START_RETRIEVER="${START_RETRIEVER:-0}"

case "$DATA_DIR" in
    /*) ;;
    *) DATA_DIR="$WORKSPACE/$DATA_DIR" ;;
esac
case "$TASKS_JSONL" in
    /*) ;;
    *) TASKS_JSONL="$WORKSPACE/$TASKS_JSONL" ;;
esac
case "$DOCS_JSONL" in
    /*) ;;
    *) DOCS_JSONL="$WORKSPACE/$DOCS_JSONL" ;;
esac
case "$RUN_DIR" in
    /*) ;;
    *) RUN_DIR="$WORKSPACE/$RUN_DIR" ;;
esac

TRAIN_BATCH_SIZE="${TRAIN_BATCH_SIZE:-8}"
VAL_BATCH_SIZE="${VAL_BATCH_SIZE:-8}"
MAX_PROMPT_LENGTH="${MAX_PROMPT_LENGTH:-3072}"
MAX_RESPONSE_LENGTH="${MAX_RESPONSE_LENGTH:-2048}"
ROLLOUT_N="${ROLLOUT_N:-4}"
MAX_ASSISTANT_TURNS="${MAX_ASSISTANT_TURNS:-4}"
MAX_USER_TURNS="${MAX_USER_TURNS:-$MAX_ASSISTANT_TURNS}"
AGENT_NUM_WORKERS="${AGENT_NUM_WORKERS:-8}"
ROLLOUT_BACKEND="${ROLLOUT_BACKEND:-vllm}"
TOOL_FORMAT="${TOOL_FORMAT:-hermes}"
N_GPUS="${N_GPUS:-8}"
TP_SIZE="${TP_SIZE:-2}"
NNODES="${NNODES:-1}"
TOTAL_TRAINING_STEPS="${TOTAL_TRAINING_STEPS:-}"
TOTAL_EPOCHS="${TOTAL_EPOCHS:-1}"
GPU_MEMORY_UTILIZATION="${GPU_MEMORY_UTILIZATION:-0.6}"
TEST_FREQ="${TEST_FREQ:-10}"
SAVE_FREQ="${SAVE_FREQ:-10}"
TRAIN_TEMPERATURE="${TRAIN_TEMPERATURE:-0.9}"
ACTOR_LR="${ACTOR_LR:-1e-6}"
KL_LOSS_COEF="${KL_LOSS_COEF:-0.001}"
PPO_MINI_BATCH_SIZE="${PPO_MINI_BATCH_SIZE:-$TRAIN_BATCH_SIZE}"
PPO_MICRO_BATCH_SIZE_PER_GPU="${PPO_MICRO_BATCH_SIZE_PER_GPU:-1}"
MAX_TOKEN_LEN="${MAX_TOKEN_LEN:-$((MAX_PROMPT_LENGTH + MAX_RESPONSE_LENGTH))}"
ACTOR_PARAM_OFFLOAD="${ACTOR_PARAM_OFFLOAD:-false}"
ACTOR_OPTIMIZER_OFFLOAD="${ACTOR_OPTIMIZER_OFFLOAD:-false}"
FSDP_MODEL_DTYPE="${FSDP_MODEL_DTYPE:-fp32}"
PROJECT_NAME="${PROJECT_NAME:-deepresearch_search_r1_like}"
EXPERIMENT_NAME="${EXPERIMENT_NAME:-deepresearch_search_grpo_$(date +%m%d_%H%M)}"
# Log N val-generation samples to wandb per test step (0 = off)
LOG_VAL_GENERATIONS="${LOG_VAL_GENERATIONS:-20}"
# Bound validation in pilot/remote runs. Empty means use the config default.
VAL_MAX_SAMPLES="${VAL_MAX_SAMPLES:-${SMOKE_VAL_MAX_SAMPLES:-}}"
# Save training rollout parquets here (empty string = off)
ROLLOUT_DATA_DIR="${ROLLOUT_DATA_DIR:-}"
TOOL_TOPK="${TOOL_TOPK:-5}"
TOOL_NUM_WORKERS="${TOOL_NUM_WORKERS:-32}"
TOOL_RATE_LIMIT="${TOOL_RATE_LIMIT:-32}"
TOOL_ENABLE_GLOBAL_RATE_LIMIT="${TOOL_ENABLE_GLOBAL_RATE_LIMIT:-false}"

# ---------- wandb -----------------------------------------------------------
# Never store the key in this file. Pass it via env var or ~/.netrc.
WANDB_API_KEY="${WANDB_API_KEY:-}"
if [ -z "$WANDB_API_KEY" ] && [ -n "${WANDB_API_KEY_FILE:-}" ] && [ -r "$WANDB_API_KEY_FILE" ]; then
    WANDB_API_KEY="$(tr -d '[:space:]' < "$WANDB_API_KEY_FILE")"
fi
if [ -z "$WANDB_API_KEY" ] && [ -r "$HOME/.netrc" ]; then
    WANDB_API_KEY="$(python3 - <<'PY'
import netrc, sys
try:
    n = netrc.netrc()
    auth = n.authenticators("api.wandb.ai")
    if auth: print(auth[2])
except Exception:
    pass
PY
)"
fi
if [ -n "$WANDB_API_KEY" ]; then
    export WANDB_API_KEY
    TRAINER_LOGGER='["console","wandb"]'
else
    TRAINER_LOGGER='["console"]'
fi
# ---------------------------------------------------------------------------
TOOL_TIMEOUT="${TOOL_TIMEOUT:-30}"
ROLLOUT_UPDATE_WEIGHTS_BUCKET_MEGABYTES="${ROLLOUT_UPDATE_WEIGHTS_BUCKET_MEGABYTES:-2048}"
ALLOW_SMOKE_DATA="${ALLOW_SMOKE_DATA:-0}"
PREBUILT_PARQUET="${PREBUILT_PARQUET:-0}"
ATB_CXX_ABI="${ATB_CXX_ABI:-1}"
SKIP_ATB_PREFLIGHT="${SKIP_ATB_PREFLIGHT:-0}"
RETRIEVER_PID=""

cleanup() {
    if [ -n "$RETRIEVER_PID" ] && kill -0 "$RETRIEVER_PID" 2>/dev/null; then
        kill "$RETRIEVER_PID" 2>/dev/null || true
    fi
}
trap cleanup EXIT

cd "$WORKSPACE"
mkdir -p "$DATA_DIR" "$RUN_DIR"
export PYTHONNOUSERSITE="${PYTHONNOUSERSITE:-1}"
export PATH="$CONDA_BASE/envs/verl-rl-train/bin:$CONDA_BASE/bin:$PATH"
export PYTHONPATH="$WORKSPACE/verl:${PYTHONPATH:-}"

setup_ascend_env() {
    set +u
    source /usr/local/Ascend/ascend-toolkit/set_env.sh 2>/dev/null || \
        source /usr/local/Ascend/ascend-toolkit/latest/bin/setenv.bash 2>/dev/null || true
    source /usr/local/Ascend/nnal/atb/set_env.sh 2>/dev/null || true
    source /usr/local/Ascend/nnal/asdsip/set_env.sh 2>/dev/null || true
    set -u

    local atb_root="/usr/local/Ascend/nnal/atb/latest/atb/cxx_abi_${ATB_CXX_ABI}"
    if [ ! -f "$atb_root/lib/libtbe_adapter.so" ]; then
        echo "ERROR: requested ATB_CXX_ABI=$ATB_CXX_ABI but libtbe_adapter.so is missing under $atb_root" >&2
        exit 2
    fi

    # vLLM/Ray workers inherit this value through verl's runtime_env. Put the
    # verified ABI first so submitted nodes do not fall back to cxx_abi_0.
    export LD_LIBRARY_PATH="$atb_root/lib:$atb_root/examples:$atb_root/tests/atbopstest:${LD_LIBRARY_PATH:-}"
    export LD_LIBRARY_PATH="/usr/local/Ascend/driver/lib64/common/:/usr/local/Ascend/driver/lib64/driver/:$LD_LIBRARY_PATH"
    export VLLM_ATTENTION_BACKEND="${VLLM_ATTENTION_BACKEND:-XFORMERS}"
    export VLLM_ASCEND_ENABLE_NZ="${VLLM_ASCEND_ENABLE_NZ:-0}"
    export HYDRA_FULL_ERROR="${HYDRA_FULL_ERROR:-1}"
    export RAY_DEDUP_LOGS="${RAY_DEDUP_LOGS:-0}"
    export PYTHONUNBUFFERED="${PYTHONUNBUFFERED:-1}"
    export ASCEND_LAUNCH_BLOCKING="${ASCEND_LAUNCH_BLOCKING:-0}"
    export ASCEND_GLOBAL_EVENT_ENABLE="${ASCEND_GLOBAL_EVENT_ENABLE:-0}"
    export ASCEND_SLOG_PRINT_TO_STDOUT="${ASCEND_SLOG_PRINT_TO_STDOUT:-0}"
    export ASCEND_GLOBAL_LOG_LEVEL="${ASCEND_GLOBAL_LOG_LEVEL:-3}"
    export HCCL_CONNECT_TIMEOUT="${HCCL_CONNECT_TIMEOUT:-1200}"
    export HCCL_EXEC_TIMEOUT="${HCCL_EXEC_TIMEOUT:-1200}"
    export HCCL_OP_EXPANSION_MODE="${HCCL_OP_EXPANSION_MODE:-AIV}"
    export CUDA_DEVICE_MAX_CONNECTIONS="${CUDA_DEVICE_MAX_CONNECTIONS:-1}"
    export TOKENIZERS_PARALLELISM="${TOKENIZERS_PARALLELISM:-true}"
    # Reduce NPU memory fragmentation; helps prevent one rank from OOM-ing
    # mid-forward and causing an ALLGATHER collective to hang (HCCL watchdog).
    export PYTORCH_NPU_ALLOC_CONF="${PYTORCH_NPU_ALLOC_CONF:-max_split_size_mb:512}"
}

setup_ascend_env

if [ "$SKIP_ATB_PREFLIGHT" != "1" ]; then
    "$PYTHON" - <<'PY'
from torch_npu.op_plugin.atb._atb_ops import _register_atb_extensions
_register_atb_extensions()
print("ATB extensions: OK")
PY
fi

if [ "$PREBUILT_PARQUET" = "1" ]; then
    if [ ! -f "$DATA_DIR/train.parquet" ] || [ ! -f "$DATA_DIR/test.parquet" ]; then
        echo "ERROR: PREBUILT_PARQUET=1 but train/test parquet files are missing." >&2
        echo "  DATA_DIR=$DATA_DIR" >&2
        exit 2
    fi
elif [ ! -f "$TASKS_JSONL" ] || [ ! -f "$DOCS_JSONL" ]; then
    if [ "$ALLOW_SMOKE_DATA" = "1" ]; then
        echo "WARNING: training data not found; falling back to local smoke data because ALLOW_SMOKE_DATA=1" >&2
        TASKS_JSONL="$WORKSPACE/data/local_search_smoke/tasks.jsonl"
        DOCS_JSONL="$WORKSPACE/data/local_search_smoke/docs.jsonl"
    else
        echo "ERROR: Deep Research train data is missing." >&2
        echo "  TASKS_JSONL=$TASKS_JSONL" >&2
        echo "  DOCS_JSONL=$DOCS_JSONL" >&2
        echo "Prepare real local-search tasks/docs first, or set ALLOW_SMOKE_DATA=1 for a wiring-only run." >&2
        exit 2
    fi
fi

if [ "$PREBUILT_PARQUET" != "1" ]; then
    "$PYTHON" scripts/build_deepresearch_search_dataset.py \
        --tasks "$TASKS_JSONL" \
        --output-dir "$DATA_DIR"
fi

case "$TOOL_ENABLE_GLOBAL_RATE_LIMIT" in
    true|false) ;;
    1) TOOL_ENABLE_GLOBAL_RATE_LIMIT=true ;;
    0) TOOL_ENABLE_GLOBAL_RATE_LIMIT=false ;;
    *)
        echo "ERROR: TOOL_ENABLE_GLOBAL_RATE_LIMIT must be true/false/1/0, got $TOOL_ENABLE_GLOBAL_RATE_LIMIT" >&2
        exit 2
        ;;
esac

TOOL_CONFIG="$RUN_DIR/search_tool_config.yaml"
cat > "$TOOL_CONFIG" <<EOF
tools:
  - class_name: verl.tools.search_tool.SearchTool
    config:
      retrieval_service_url: $RETRIEVAL_SERVICE_URL
      num_workers: $TOOL_NUM_WORKERS
      rate_limit: $TOOL_RATE_LIMIT
      enable_global_rate_limit: $TOOL_ENABLE_GLOBAL_RATE_LIMIT
      timeout: $TOOL_TIMEOUT
      topk: $TOOL_TOPK
      type: native
    tool_schema:
      type: function
      function:
        name: search
        description: Searches for relevant information based on fully-formed semantic queries.
        parameters:
          type: object
          properties:
            query_list:
              type: array
              items:
                type: string
              description: A list of fully-formed semantic queries.
          required:
            - query_list
EOF

if [ "${CHECK_ONLY:-0}" = "1" ]; then
    echo "CHECK_ONLY=1"
    echo "  MODEL_PATH=$MODEL_PATH"
    echo "  TASKS_JSONL=$TASKS_JSONL"
    echo "  DOCS_JSONL=$DOCS_JSONL"
    echo "  DATA_DIR=$DATA_DIR"
    echo "  PREBUILT_PARQUET=$PREBUILT_PARQUET"
    echo "  RUN_DIR=$RUN_DIR"
    echo "  TOOL_CONFIG=$TOOL_CONFIG"
    echo "  RETRIEVAL_SERVICE_URL=$RETRIEVAL_SERVICE_URL"
    echo "  N_GPUS=$N_GPUS TP_SIZE=$TP_SIZE NNODES=$NNODES"
    echo "  TRAIN_BATCH_SIZE=$TRAIN_BATCH_SIZE PPO_MINI_BATCH_SIZE=$PPO_MINI_BATCH_SIZE ROLLOUT_N=$ROLLOUT_N"
    echo "  MAX_PROMPT_LENGTH=$MAX_PROMPT_LENGTH MAX_RESPONSE_LENGTH=$MAX_RESPONSE_LENGTH MAX_TOKEN_LEN=$MAX_TOKEN_LEN"
    echo "  MAX_ASSISTANT_TURNS=$MAX_ASSISTANT_TURNS AGENT_NUM_WORKERS=$AGENT_NUM_WORKERS"
    echo "  ACTOR_PARAM_OFFLOAD=$ACTOR_PARAM_OFFLOAD ACTOR_OPTIMIZER_OFFLOAD=$ACTOR_OPTIMIZER_OFFLOAD"
    echo "  FSDP_MODEL_DTYPE=$FSDP_MODEL_DTYPE"
    echo "  TOOL_ENABLE_GLOBAL_RATE_LIMIT=$TOOL_ENABLE_GLOBAL_RATE_LIMIT TOOL_RATE_LIMIT=$TOOL_RATE_LIMIT"
    echo "  ROLLOUT_UPDATE_WEIGHTS_BUCKET_MEGABYTES=$ROLLOUT_UPDATE_WEIGHTS_BUCKET_MEGABYTES"
    echo "  TOTAL_TRAINING_STEPS=${TOTAL_TRAINING_STEPS:-<config default>}"
    echo "  SAVE_FREQ=$SAVE_FREQ TEST_FREQ=$TEST_FREQ VAL_MAX_SAMPLES=${VAL_MAX_SAMPLES:-<config default>}"
    echo "  ATB_CXX_ABI=$ATB_CXX_ABI"
    echo "  LD_LIBRARY_PATH=${LD_LIBRARY_PATH:0:500}"
    exit 0
fi

retrieval_service_ready() {
    local base_url
    base_url="${RETRIEVAL_SERVICE_URL%/retrieve}"

    if curl -sS --max-time 2 "${base_url}/health" >/dev/null; then
        return 0
    fi

    curl -sS --max-time 10 "$RETRIEVAL_SERVICE_URL" \
        -H 'Content-Type: application/json' \
        -d '{"queries":["ping"],"topk":1,"return_scores":true}' >/dev/null
}

if [ "$START_RETRIEVER" = "1" ]; then
    if [ "$PREBUILT_PARQUET" = "1" ] && [ ! -f "$DOCS_JSONL" ]; then
        echo "ERROR: START_RETRIEVER=1 requires DOCS_JSONL when using PREBUILT_PARQUET=1." >&2
        echo "For Search-R1, start a local BM25/e5 retriever separately and set START_RETRIEVER=0." >&2
        exit 2
    fi
    if curl -sS --max-time 2 "http://${RETRIEVER_HOST}:${RETRIEVER_PORT}/health" >/dev/null; then
        echo "Using existing retriever at http://${RETRIEVER_HOST}:${RETRIEVER_PORT}"
    else
        "$PYTHON" scripts/serve_local_search_retriever.py \
            --docs "$DOCS_JSONL" \
            --host "$RETRIEVER_HOST" \
            --port "$RETRIEVER_PORT" &
        RETRIEVER_PID=$!
    fi

    if [ -n "$RETRIEVER_PID" ]; then
        for _ in $(seq 1 30); do
            if curl -sS --max-time 2 "http://${RETRIEVER_HOST}:${RETRIEVER_PORT}/health" >/dev/null; then
                break
            fi
            sleep 1
        done
    fi
fi

if ! retrieval_service_ready; then
    echo "ERROR: retrieval service is not ready at $RETRIEVAL_SERVICE_URL" >&2
    echo "Start it with:" >&2
    if [ "$PREBUILT_PARQUET" = "1" ]; then
        echo "  bash scripts/launch_search_r1_retriever.sh" >&2
    else
        echo "  $PYTHON scripts/serve_local_search_retriever.py --docs $DOCS_JSONL --host $RETRIEVER_HOST --port $RETRIEVER_PORT" >&2
    fi
    exit 1
fi

CONFIG_PATH="$WORKSPACE/verl/examples/sglang_multiturn/config"
TRAIN_DATA="$DATA_DIR/train.parquet"
VAL_DATA="$DATA_DIR/test.parquet"

cd "$WORKSPACE/verl"
"$PYTHON" -m verl.trainer.main_ppo \
    --config-path="$CONFIG_PATH" \
    --config-name='search_multiturn_grpo' \
    algorithm.adv_estimator=grpo \
    reward_model.reward_manager=naive \
    data.train_files="$TRAIN_DATA" \
    data.val_files="$VAL_DATA" \
    data.train_batch_size="$TRAIN_BATCH_SIZE" \
    data.val_batch_size="$VAL_BATCH_SIZE" \
    data.max_prompt_length="$MAX_PROMPT_LENGTH" \
    data.max_response_length="$MAX_RESPONSE_LENGTH" \
    data.filter_overlong_prompts=True \
    data.truncation='error' \
    data.return_raw_chat=True \
    data.tool_config_path="$TOOL_CONFIG" \
    actor_rollout_ref.model.path="$MODEL_PATH" \
    actor_rollout_ref.actor.optim.lr="$ACTOR_LR" \
    actor_rollout_ref.model.use_remove_padding=True \
    actor_rollout_ref.actor.use_dynamic_bsz=True \
    actor_rollout_ref.actor.ppo_mini_batch_size="$PPO_MINI_BATCH_SIZE" \
    actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu="$PPO_MICRO_BATCH_SIZE_PER_GPU" \
    actor_rollout_ref.actor.ppo_max_token_len_per_gpu="$MAX_TOKEN_LEN" \
    actor_rollout_ref.actor.use_kl_loss=True \
    actor_rollout_ref.actor.kl_loss_coef="$KL_LOSS_COEF" \
    actor_rollout_ref.actor.kl_loss_type=low_var_kl \
    actor_rollout_ref.actor.entropy_coeff=0 \
    actor_rollout_ref.actor.fsdp_config.param_offload="$ACTOR_PARAM_OFFLOAD" \
    actor_rollout_ref.actor.fsdp_config.optimizer_offload="$ACTOR_OPTIMIZER_OFFLOAD" \
    actor_rollout_ref.actor.fsdp_config.model_dtype="$FSDP_MODEL_DTYPE" \
    actor_rollout_ref.model.enable_gradient_checkpointing=True \
    actor_rollout_ref.actor.use_torch_compile=False \
    actor_rollout_ref.ref.use_torch_compile=False \
    actor_rollout_ref.rollout.name="$ROLLOUT_BACKEND" \
    actor_rollout_ref.rollout.mode=async \
    actor_rollout_ref.rollout.max_model_len="$MAX_TOKEN_LEN" \
    actor_rollout_ref.rollout.max_num_batched_tokens="$MAX_TOKEN_LEN" \
    actor_rollout_ref.rollout.tensor_model_parallel_size="$TP_SIZE" \
    actor_rollout_ref.rollout.gpu_memory_utilization="$GPU_MEMORY_UTILIZATION" \
    actor_rollout_ref.rollout.n="$ROLLOUT_N" \
    actor_rollout_ref.rollout.temperature="$TRAIN_TEMPERATURE" \
    actor_rollout_ref.rollout.agent.num_workers="$AGENT_NUM_WORKERS" \
    actor_rollout_ref.rollout.checkpoint_engine.update_weights_bucket_megabytes="$ROLLOUT_UPDATE_WEIGHTS_BUCKET_MEGABYTES" \
    actor_rollout_ref.rollout.agent.default_agent_loop=tool_agent \
    actor_rollout_ref.rollout.multi_turn.enable=True \
    actor_rollout_ref.rollout.multi_turn.max_user_turns="$MAX_USER_TURNS" \
    actor_rollout_ref.rollout.multi_turn.max_assistant_turns="$MAX_ASSISTANT_TURNS" \
    actor_rollout_ref.rollout.multi_turn.tool_config_path="$TOOL_CONFIG" \
    actor_rollout_ref.rollout.multi_turn.format="$TOOL_FORMAT" \
    actor_rollout_ref.ref.fsdp_config.param_offload=True \
    actor_rollout_ref.ref.fsdp_config.model_dtype="$FSDP_MODEL_DTYPE" \
    algorithm.use_kl_in_reward=False \
    trainer.critic_warmup=0 \
    trainer.val_before_train=False \
    trainer.logger="$TRAINER_LOGGER" \
    trainer.project_name="$PROJECT_NAME" \
    trainer.experiment_name="$EXPERIMENT_NAME" \
    trainer.n_gpus_per_node="$N_GPUS" \
    trainer.nnodes="$NNODES" \
    trainer.save_freq="$SAVE_FREQ" \
    trainer.test_freq="$TEST_FREQ" \
    ${TOTAL_TRAINING_STEPS:+trainer.total_training_steps="$TOTAL_TRAINING_STEPS"} \
    trainer.total_epochs="$TOTAL_EPOCHS" \
    trainer.log_val_generations="$LOG_VAL_GENERATIONS" \
    ${VAL_MAX_SAMPLES:+data.val_max_samples="$VAL_MAX_SAMPLES"} \
    ${ROLLOUT_DATA_DIR:+trainer.rollout_data_dir="$ROLLOUT_DATA_DIR"} \
    trainer.device=npu \
    "$@"
