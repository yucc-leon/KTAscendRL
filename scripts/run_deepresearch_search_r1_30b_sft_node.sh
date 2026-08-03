#!/bin/bash
# Run Search-R1 30B SFT GRPO on an actual 8-card training node/task.
set -euo pipefail

WORKSPACE="${WORKSPACE:-/path/to/KTAscendRL}"
LOG_DIR="${LOG_DIR:-$WORKSPACE/logs}"
RUN_MODE="${RUN_MODE:-smoke}"  # smoke | train
RETRIEVER_LOG="${RETRIEVER_LOG:-$LOG_DIR/search_r1_retriever_30b_${RUN_MODE}_$(date +%Y%m%d_%H%M%S).log}"
TRAIN_LOG="${TRAIN_LOG:-$LOG_DIR/deepresearch_search_r1_30b_sft_${RUN_MODE}_$(date +%Y%m%d_%H%M%S).log}"
RETRIEVER_PID=""

cleanup() {
    if [ -n "$RETRIEVER_PID" ] && kill -0 "$RETRIEVER_PID" 2>/dev/null; then
        kill "$RETRIEVER_PID" 2>/dev/null || true
    fi
}
trap cleanup EXIT

mkdir -p "$LOG_DIR"
cd "$WORKSPACE"

export CLUSTER_RUN=1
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
        echo "$(date '+%F %T') launching 30B SFT one-step smoke"
        bash "$WORKSPACE/scripts/submit_deepresearch_search_30b_sft_smoke.sh" 2>&1 | tee "$TRAIN_LOG"
        ;;
    train)
        echo "$(date '+%F %T') launching 30B SFT training"
        bash "$WORKSPACE/scripts/submit_deepresearch_search_r1_30b_sft.sh" "$@" 2>&1 | tee "$TRAIN_LOG"
        ;;
    *)
        echo "ERROR: RUN_MODE must be smoke or train, got $RUN_MODE" >&2
        exit 2
        ;;
esac
