#!/bin/bash
# Run Search-R1 4B GRPO with an auto-started local retriever.
set -euo pipefail

WORKSPACE="${WORKSPACE:-/path/to/KTAscendRL}"
LOG_DIR="${LOG_DIR:-$WORKSPACE/logs}"
RUN_MODE="${RUN_MODE:-short}"  # smoke | short | train
RETRIEVER_LOG="${RETRIEVER_LOG:-$LOG_DIR/search_r1_retriever_4b_${RUN_MODE}_$(date +%Y%m%d_%H%M%S).log}"
TRAIN_LOG="${TRAIN_LOG:-$LOG_DIR/deepresearch_search_r1_4b_${RUN_MODE}_$(date +%Y%m%d_%H%M%S).log}"
RETRIEVER_PID=""

cleanup() {
    if [ -n "$RETRIEVER_PID" ] && kill -0 "$RETRIEVER_PID" 2>/dev/null; then
        kill "$RETRIEVER_PID" 2>/dev/null || true
    fi
}
trap cleanup EXIT

mkdir -p "$LOG_DIR"
cd "$WORKSPACE"

export START_RETRIEVER=0
export RETRIEVAL_SERVICE_URL="${RETRIEVAL_SERVICE_URL:-http://127.0.0.1:8000/retrieve}"

echo "$(date '+%F %T') starting Search-R1 retriever"
echo "  log: $RETRIEVER_LOG"
bash "$WORKSPACE/scripts/launch_search_r1_retriever.sh" >"$RETRIEVER_LOG" 2>&1 &
RETRIEVER_PID=$!

for _ in $(seq 1 60); do
    if curl -fsS --max-time 5 "$RETRIEVAL_SERVICE_URL" \
        -H 'Content-Type: application/json' \
        -d '{"queries":["Who wrote Pride and Prejudice?"],"topk":1,"return_scores":true}' >/dev/null 2>&1; then
        echo "$(date '+%F %T') retriever ready"
        break
    fi
    if ! kill -0 "$RETRIEVER_PID" 2>/dev/null; then
        echo "ERROR: retriever exited early; tail follows:" >&2
        tail -100 "$RETRIEVER_LOG" >&2 || true
        exit 1
    fi
    sleep 5
done

if ! curl -fsS --max-time 5 "$RETRIEVAL_SERVICE_URL" \
    -H 'Content-Type: application/json' \
    -d '{"queries":["Who wrote Pride and Prejudice?"],"topk":1,"return_scores":true}' >/dev/null; then
    echo "ERROR: retriever did not become ready at $RETRIEVAL_SERVICE_URL" >&2
    exit 1
fi

case "$RUN_MODE" in
    smoke)
        echo "$(date '+%F %T') launching 4B one-step smoke"
        bash "$WORKSPACE/scripts/submit_deepresearch_search_4b_smoke.sh" "$@" 2>&1 | tee "$TRAIN_LOG"
        ;;
    short)
        echo "$(date '+%F %T') launching 4B short training"
        TOTAL_TRAINING_STEPS="${TOTAL_TRAINING_STEPS:-3}"
        SMOKE_TRAIN_MAX_SAMPLES="${SMOKE_TRAIN_MAX_SAMPLES:-64}"
        SMOKE_VAL_MAX_SAMPLES="${SMOKE_VAL_MAX_SAMPLES:-8}"
        TEST_FREQ="${TEST_FREQ:-0}"
        SAVE_FREQ="${SAVE_FREQ:-1}"
        EXPERIMENT_NAME="${EXPERIMENT_NAME:-search_r1_nq_hotpotqa_4b_short_$(date +%m%d_%H%M)}"
        export TOTAL_TRAINING_STEPS SMOKE_TRAIN_MAX_SAMPLES SMOKE_VAL_MAX_SAMPLES TEST_FREQ SAVE_FREQ EXPERIMENT_NAME
        bash "$WORKSPACE/scripts/submit_deepresearch_search_4b_smoke.sh" "$@" 2>&1 | tee "$TRAIN_LOG"
        ;;
    train)
        echo "$(date '+%F %T') launching 4B training"
        bash "$WORKSPACE/scripts/submit_deepresearch_search_r1_4b.sh" "$@" 2>&1 | tee "$TRAIN_LOG"
        ;;
    *)
        echo "ERROR: RUN_MODE must be smoke, short, or train, got $RUN_MODE" >&2
        exit 2
        ;;
esac
