#!/bin/bash
# Minimal Search-R1-like GRPO smoke entrypoint for the local deep research task.
set -euo pipefail

WORKSPACE="${WORKSPACE:-/path/to/KTAscendRL}"
CONDA_BASE="${CONDA_BASE:-/path/to/workspace/miniforge3}"
PYTHON="${PYTHON:-$CONDA_BASE/envs/verl-rl-train/bin/python}"
MODEL_PATH="${MODEL_PATH:-/sharedata/sy/code/rl/model/Qwen3-30B-A3B-Base-sft-new-full-iter_0011000-hf}"
DATA_DIR="${DATA_DIR:-$WORKSPACE/data/deepresearch_local_search}"
TASKS_JSONL="${TASKS_JSONL:-$WORKSPACE/data/local_search_smoke/tasks.jsonl}"
DOCS_JSONL="${DOCS_JSONL:-$WORKSPACE/data/local_search_smoke/docs.jsonl}"
RUN_DIR="${RUN_DIR:-$WORKSPACE/outputs/deepresearch_search_smoke_$(date +%m%d_%H%M%S)}"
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
VAL_BATCH_SIZE="${VAL_BATCH_SIZE:-3}"
MAX_PROMPT_LENGTH="${MAX_PROMPT_LENGTH:-4096}"
MAX_RESPONSE_LENGTH="${MAX_RESPONSE_LENGTH:-3000}"
ROLLOUT_N="${ROLLOUT_N:-2}"
MAX_ASSISTANT_TURNS="${MAX_ASSISTANT_TURNS:-2}"
MAX_USER_TURNS="${MAX_USER_TURNS:-$MAX_ASSISTANT_TURNS}"
AGENT_NUM_WORKERS="${AGENT_NUM_WORKERS:-4}"
ROLLOUT_BACKEND="${ROLLOUT_BACKEND:-vllm}"
TOOL_FORMAT="${TOOL_FORMAT:-hermes}"
N_GPUS="${N_GPUS:-8}"
TP_SIZE="${TP_SIZE:-1}"
TOTAL_EPOCHS="${TOTAL_EPOCHS:-1}"
GPU_MEMORY_UTILIZATION="${GPU_MEMORY_UTILIZATION:-0.5}"
TEST_FREQ="${TEST_FREQ:-10}"
SAVE_FREQ="${SAVE_FREQ:-100}"
TRAIN_TEMPERATURE="${TRAIN_TEMPERATURE:-0.9}"
PPO_MINI_BATCH_SIZE="${PPO_MINI_BATCH_SIZE:-$TRAIN_BATCH_SIZE}"
PPO_MICRO_BATCH_SIZE_PER_GPU="${PPO_MICRO_BATCH_SIZE_PER_GPU:-1}"
MAX_TOKEN_LEN="${MAX_TOKEN_LEN:-$((MAX_PROMPT_LENGTH + MAX_RESPONSE_LENGTH))}"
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

"$PYTHON" scripts/build_deepresearch_search_dataset.py \
    --tasks "$TASKS_JSONL" \
    --output-dir "$DATA_DIR"

TOOL_CONFIG="$RUN_DIR/search_tool_config.yaml"
cat > "$TOOL_CONFIG" <<EOF
tools:
  - class_name: verl.tools.search_tool.SearchTool
    config:
      retrieval_service_url: $RETRIEVAL_SERVICE_URL
      num_workers: 16
      rate_limit: 16
      timeout: 30
      topk: 3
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
    echo "  DATA_DIR=$DATA_DIR"
    echo "  TOOL_CONFIG=$TOOL_CONFIG"
    echo "  RETRIEVAL_SERVICE_URL=$RETRIEVAL_SERVICE_URL"
    echo "  ROLLOUT_BACKEND=$ROLLOUT_BACKEND"
    echo "  TOOL_FORMAT=$TOOL_FORMAT"
    echo "To start the local retriever:"
    echo "  $PYTHON scripts/serve_local_search_retriever.py --docs $DOCS_JSONL --host $RETRIEVER_HOST --port $RETRIEVER_PORT"
    exit 0
fi

if [ "$START_RETRIEVER" = "1" ]; then
    "$PYTHON" scripts/serve_local_search_retriever.py \
        --docs "$DOCS_JSONL" \
        --host "$RETRIEVER_HOST" \
        --port "$RETRIEVER_PORT" &
    RETRIEVER_PID=$!
    for _ in $(seq 1 30); do
        if curl -sS --max-time 2 "http://${RETRIEVER_HOST}:${RETRIEVER_PORT}/health" >/dev/null; then
            break
        fi
        sleep 1
    done
fi

if ! curl -sS --max-time 5 "${RETRIEVAL_SERVICE_URL%/retrieve}/health" >/dev/null; then
    echo "ERROR: retrieval service is not ready at $RETRIEVAL_SERVICE_URL" >&2
    echo "Start it with:" >&2
    echo "  $PYTHON scripts/serve_local_search_retriever.py --docs $DOCS_JSONL --host $RETRIEVER_HOST --port $RETRIEVER_PORT" >&2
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
    actor_rollout_ref.actor.optim.lr=1e-6 \
    actor_rollout_ref.model.use_remove_padding=True \
    actor_rollout_ref.actor.use_dynamic_bsz=True \
    actor_rollout_ref.actor.ppo_mini_batch_size="$PPO_MINI_BATCH_SIZE" \
    actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu="$PPO_MICRO_BATCH_SIZE_PER_GPU" \
    actor_rollout_ref.actor.ppo_max_token_len_per_gpu="$MAX_TOKEN_LEN" \
    actor_rollout_ref.actor.use_kl_loss=True \
    actor_rollout_ref.actor.kl_loss_coef=0.001 \
    actor_rollout_ref.actor.kl_loss_type=low_var_kl \
    actor_rollout_ref.actor.entropy_coeff=0 \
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
    actor_rollout_ref.rollout.agent.default_agent_loop=tool_agent \
    actor_rollout_ref.rollout.multi_turn.enable=True \
    actor_rollout_ref.rollout.multi_turn.max_user_turns="$MAX_USER_TURNS" \
    actor_rollout_ref.rollout.multi_turn.max_assistant_turns="$MAX_ASSISTANT_TURNS" \
    actor_rollout_ref.rollout.multi_turn.tool_config_path="$TOOL_CONFIG" \
    actor_rollout_ref.rollout.multi_turn.format="$TOOL_FORMAT" \
    actor_rollout_ref.ref.fsdp_config.param_offload=True \
    algorithm.use_kl_in_reward=False \
    trainer.critic_warmup=0 \
    trainer.val_before_train=False \
    trainer.logger='["console"]' \
    trainer.project_name='deepresearch_search_r1_like' \
    trainer.experiment_name="${EXPERIMENT_NAME:-local-search-smoke}" \
    trainer.n_gpus_per_node="$N_GPUS" \
    trainer.nnodes="${NNODES:-1}" \
    trainer.save_freq="$SAVE_FREQ" \
    trainer.test_freq="$TEST_FREQ" \
    trainer.total_epochs="$TOTAL_EPOCHS" \
    trainer.device=npu \
    "$@"
