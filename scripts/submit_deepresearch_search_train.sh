#!/bin/bash
# Submit a non-smoke Deep Research Search-R1-like GRPO training run.
set -euo pipefail

WORKSPACE="${WORKSPACE:-/path/to/KTAscendRL}"
MODEL_SIZE="${MODEL_SIZE:-30b_sft}"
RUN_STAMP="$(date +%Y%m%d_%H%M%S)"

case "$MODEL_SIZE" in
    4b)
        export ASCEND_RT_VISIBLE_DEVICES="${ASCEND_RT_VISIBLE_DEVICES:-0,1}"
        export MODEL_PATH="${MODEL_PATH:-/path/to/workspace/models/Qwen3-4B-Instruct-2507}"
        export N_GPUS="${N_GPUS:-2}"
        export TP_SIZE="${TP_SIZE:-1}"
        export TRAIN_BATCH_SIZE="${TRAIN_BATCH_SIZE:-4}"
        export VAL_BATCH_SIZE="${VAL_BATCH_SIZE:-4}"
        export PPO_MINI_BATCH_SIZE="${PPO_MINI_BATCH_SIZE:-4}"
        export ROLLOUT_N="${ROLLOUT_N:-4}"
        export MAX_PROMPT_LENGTH="${MAX_PROMPT_LENGTH:-2048}"
        export MAX_RESPONSE_LENGTH="${MAX_RESPONSE_LENGTH:-1024}"
        export MAX_TOKEN_LEN="${MAX_TOKEN_LEN:-3072}"
        export MAX_ASSISTANT_TURNS="${MAX_ASSISTANT_TURNS:-4}"
        export MAX_USER_TURNS="${MAX_USER_TURNS:-4}"
        export AGENT_NUM_WORKERS="${AGENT_NUM_WORKERS:-4}"
        export GPU_MEMORY_UTILIZATION="${GPU_MEMORY_UTILIZATION:-0.5}"
        ;;
    8b)
        export ASCEND_RT_VISIBLE_DEVICES="${ASCEND_RT_VISIBLE_DEVICES:-0,1}"
        export MODEL_PATH="${MODEL_PATH:-/path/to/workspace/models/Qwen3-8B}"
        export N_GPUS="${N_GPUS:-2}"
        export TP_SIZE="${TP_SIZE:-2}"
        export TRAIN_BATCH_SIZE="${TRAIN_BATCH_SIZE:-1}"
        export VAL_BATCH_SIZE="${VAL_BATCH_SIZE:-1}"
        export PPO_MINI_BATCH_SIZE="${PPO_MINI_BATCH_SIZE:-1}"
        export ROLLOUT_N="${ROLLOUT_N:-2}"
        export MAX_PROMPT_LENGTH="${MAX_PROMPT_LENGTH:-2048}"
        export MAX_RESPONSE_LENGTH="${MAX_RESPONSE_LENGTH:-1024}"
        export MAX_TOKEN_LEN="${MAX_TOKEN_LEN:-3072}"
        export MAX_ASSISTANT_TURNS="${MAX_ASSISTANT_TURNS:-4}"
        export MAX_USER_TURNS="${MAX_USER_TURNS:-4}"
        export AGENT_NUM_WORKERS="${AGENT_NUM_WORKERS:-2}"
        export GPU_MEMORY_UTILIZATION="${GPU_MEMORY_UTILIZATION:-0.45}"
        export ROLLOUT_UPDATE_WEIGHTS_BUCKET_MEGABYTES="${ROLLOUT_UPDATE_WEIGHTS_BUCKET_MEGABYTES:-4096}"
        export ACTOR_PARAM_OFFLOAD="${ACTOR_PARAM_OFFLOAD:-true}"
        export ACTOR_OPTIMIZER_OFFLOAD="${ACTOR_OPTIMIZER_OFFLOAD:-true}"
        export FSDP_MODEL_DTYPE="${FSDP_MODEL_DTYPE:-bfloat16}"
        ;;
    30b_sft|30b|30b_instruct)
        if [ "${CHECK_ONLY:-0}" != "1" ] && [ "${ALLOW_LOCAL_30B:-0}" != "1" ] && [ "${CLUSTER_RUN:-0}" != "1" ]; then
            cat >&2 <<EOF
ERROR: refusing to start 30B DeepResearch training from this direct wrapper.

This wrapper is safe for CHECK_ONLY on the workspace machine, but the actual 30B
run should be launched on a submitted 8-card training node/task.

Use one of:
  CHECK_ONLY=1 bash scripts/submit_deepresearch_search_30b_sft_smoke.sh
  CLUSTER_RUN=1 bash scripts/run_deepresearch_search_r1_30b_sft_node.sh
  CLUSTER_RUN=1 bash scripts/run_deepresearch_search_r1_30b_instruct_node.sh

If you are already inside the intended 8-card training container and really want
to run directly, set ALLOW_LOCAL_30B=1 explicitly.
EOF
            exit 2
        fi
        export ASCEND_RT_VISIBLE_DEVICES="${ASCEND_RT_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}"
        if [ "$MODEL_SIZE" = "30b_instruct" ]; then
            export MODEL_PATH="${MODEL_PATH:-/path/to/workspace/models/Qwen3-30B-A3B-Instruct-2507}"
        else
            export MODEL_PATH="${MODEL_PATH:-/sharedata/sy/code/rl/model/Qwen3-30B-A3B-Base-sft-new-full-iter_0011000-hf}"
        fi
        export N_GPUS="${N_GPUS:-8}"
        export TP_SIZE="${TP_SIZE:-2}"
        export TRAIN_BATCH_SIZE="${TRAIN_BATCH_SIZE:-8}"
        export VAL_BATCH_SIZE="${VAL_BATCH_SIZE:-8}"
        export PPO_MINI_BATCH_SIZE="${PPO_MINI_BATCH_SIZE:-8}"
        export ROLLOUT_N="${ROLLOUT_N:-4}"
        export MAX_PROMPT_LENGTH="${MAX_PROMPT_LENGTH:-3072}"
        export MAX_RESPONSE_LENGTH="${MAX_RESPONSE_LENGTH:-2048}"
        export MAX_TOKEN_LEN="${MAX_TOKEN_LEN:-5120}"
        export MAX_ASSISTANT_TURNS="${MAX_ASSISTANT_TURNS:-4}"
        export MAX_USER_TURNS="${MAX_USER_TURNS:-4}"
        export AGENT_NUM_WORKERS="${AGENT_NUM_WORKERS:-8}"
        export GPU_MEMORY_UTILIZATION="${GPU_MEMORY_UTILIZATION:-0.6}"
        ;;
    *)
        echo "ERROR: unknown MODEL_SIZE=$MODEL_SIZE; expected 4b, 8b, 30b_sft, or 30b_instruct" >&2
        exit 2
        ;;
esac

export START_RETRIEVER="${START_RETRIEVER:-1}"
export TASKS_JSONL="${TASKS_JSONL:-$WORKSPACE/data/deepresearch_search_train/tasks.jsonl}"
export DOCS_JSONL="${DOCS_JSONL:-$WORKSPACE/data/deepresearch_search_train/docs.jsonl}"
export DATA_DIR="${DATA_DIR:-$WORKSPACE/data/deepresearch_search_train_parquet_${MODEL_SIZE}}"
export TOTAL_EPOCHS="${TOTAL_EPOCHS:-1}"
export SAVE_FREQ="${SAVE_FREQ:-10}"
export TEST_FREQ="${TEST_FREQ:-10}"
export TRAIN_TEMPERATURE="${TRAIN_TEMPERATURE:-0.9}"
export TOOL_TOPK="${TOOL_TOPK:-5}"
export TOOL_NUM_WORKERS="${TOOL_NUM_WORKERS:-32}"
export TOOL_RATE_LIMIT="${TOOL_RATE_LIMIT:-32}"
export EXPERIMENT_NAME="${EXPERIMENT_NAME:-deepresearch_search_${MODEL_SIZE}_train_$(date +%m%d_%H%M)}"
export RUN_DIR="${RUN_DIR:-$WORKSPACE/outputs/$EXPERIMENT_NAME}"

mkdir -p "$WORKSPACE/logs"
LOG_FILE="${LOG_FILE:-$WORKSPACE/logs/deepresearch_search_${MODEL_SIZE}_train_${RUN_STAMP}.log}"
LOG_HELPER_PYTHON="${SUMMARY_PYTHON:-}"
if [ -z "$LOG_HELPER_PYTHON" ]; then
    if [ -x "/path/to/workspace/miniforge3/envs/verl-rl-train/bin/python" ]; then
        LOG_HELPER_PYTHON="/path/to/workspace/miniforge3/envs/verl-rl-train/bin/python"
    elif command -v python3 >/dev/null 2>&1; then
        LOG_HELPER_PYTHON="python3"
    else
        LOG_HELPER_PYTHON="python"
    fi
fi

echo "Writing training log to $LOG_FILE"
set +e
if [ "${LOG_CONSOLE_FILTER:-1}" = "1" ] && [ -f "$WORKSPACE/scripts/filter_deepresearch_log.py" ]; then
    bash "$WORKSPACE/scripts/run_deepresearch_search_grpo.sh" "$@" 2>&1 \
        | tee "$LOG_FILE" \
        | "$LOG_HELPER_PYTHON" "$WORKSPACE/scripts/filter_deepresearch_log.py"
    status=${PIPESTATUS[0]}
else
    bash "$WORKSPACE/scripts/run_deepresearch_search_grpo.sh" "$@" 2>&1 | tee "$LOG_FILE"
    status=${PIPESTATUS[0]}
fi
set -e

echo "Training command exited with status $status"
echo "Log: $LOG_FILE"

if [ "${WRITE_LOG_SUMMARY:-1}" = "1" ]; then
    SUMMARY_SCRIPT="$WORKSPACE/scripts/summarize_deepresearch_log.py"
    SUMMARY_FILE="${LOG_FILE%.log}.summary.txt"
    if [ -f "$SUMMARY_SCRIPT" ]; then
        if "$LOG_HELPER_PYTHON" "$SUMMARY_SCRIPT" "$LOG_FILE" > "$SUMMARY_FILE"; then
            echo "Summary: $SUMMARY_FILE"
        else
            echo "WARNING: failed to summarize training log" >&2
        fi
    fi
fi

exit "$status"
