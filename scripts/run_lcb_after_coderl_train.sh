#!/bin/bash
# Run LCB on the latest CodeRL HF checkpoint in the same platform task.
set -euo pipefail

WORKSPACE="${WORKSPACE:-/path/to/KTAscendRL}"
CKPT_PATH="${CKPT_PATH:?ERROR: CKPT_PATH is required}"
EXP_NAME="${EXP_NAME:-$(basename "$CKPT_PATH")}"
LOG_DIR="${LOG_DIR:-$WORKSPACE/logs}"
EVAL_DIR="${EVAL_DIR:-$WORKSPACE/eval_results/coderl_after_train/$EXP_NAME}"

latest_hf_checkpoint() {
    find "$CKPT_PATH" -maxdepth 4 -path "*/global_step_*/actor/huggingface/config.json" -print 2>/dev/null \
        | sed 's#/config.json$##' \
        | sort -V \
        | tail -1
}

MODEL_PATH="$(latest_hf_checkpoint)"
if [ -z "$MODEL_PATH" ]; then
    echo "ERROR: no HF checkpoint found under $CKPT_PATH/global_step_*/actor/huggingface" >&2
    exit 1
fi

step_name="$(basename "$(dirname "$(dirname "$MODEL_PATH")")")"
MODEL_NAME="${MODEL_NAME:-${EXP_NAME}_${step_name}}"

echo "=========================================="
echo "  CodeRL post-train LCB"
echo "  Experiment: $EXP_NAME"
echo "  Checkpoint: $MODEL_PATH"
echo "  Model name: $MODEL_NAME"
echo "  Eval dir:   $EVAL_DIR"
echo "=========================================="

# Training may leave a local Ray runtime alive. Stop it before starting the
# eval serve so vLLM can reclaim NPUs cleanly.
ray stop --force 2>/dev/null || true
sleep 5

MODEL_PATH="$MODEL_PATH" \
MODEL_NAME="$MODEL_NAME" \
EVAL_DIR="$EVAL_DIR" \
LOG_DIR="$LOG_DIR" \
    bash "$WORKSPACE/scripts/submit_eval_lcb_one_ckpt.sh"
