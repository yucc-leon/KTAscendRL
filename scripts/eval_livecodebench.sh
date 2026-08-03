#!/bin/bash
# ============================================================================
# LiveCodeBench evaluation through the official lcb_runner entrypoint.
#
# This script intentionally does not start an OpenAI-compatible vLLM server.
# Official LiveCodeBench runs open models through in-process vLLM with:
#   python -m lcb_runner.runner.main --local_model_path ... --evaluate
#
# Usage:
#   MODEL_PATH=/path/to/model LCB_MODEL=<registered-lcb-model> bash scripts/eval_livecodebench.sh
#   MODEL_PATH=/path/to/model CHECK_ONLY=1 bash scripts/eval_livecodebench.sh
#   MODEL_PATH=/path/to/model SMOKE_TEST=1 LCB_MODEL=<registered-lcb-model> bash scripts/eval_livecodebench.sh
#
# Dependency policy:
#   Official packaging currently only installs lcb_runner/lm_styles.py, so use
#   a full source checkout and pass LCB_SRC=/path/to/LiveCodeBench if needed.
# ============================================================================
set -euo pipefail

SHAREDATA="${SHAREDATA:-/path/to/workspace}"
WORKSPACE="${WORKSPACE:-$SHAREDATA/workspace/KTAscendRL}"
CONDA_BASE="${CONDA_BASE:-$SHAREDATA/miniforge3}"
CONDA_ENV="${CONDA_ENV:-$CONDA_BASE/envs/verl-rl-train}"
PYTHON="${PYTHON:-$CONDA_ENV/bin/python}"
LOG_DIR="${LOG_DIR:-$WORKSPACE/logs}"
EVAL_DIR="${EVAL_DIR:-$WORKSPACE/eval_results}"

MODEL_PATH="${MODEL_PATH:?ERROR: MODEL_PATH must be set}"
MODEL_NAME="$(basename "$MODEL_PATH")"
LCB_MODEL="${LCB_MODEL:-$MODEL_NAME}"
INFER_TP="${INFER_TP:-1}"
N_SAMPLES="${N_SAMPLES:-1}"
TEMPERATURE="${TEMPERATURE:-0.0}"
TOP_P="${TOP_P:-1.0}"
MAX_TOKENS="${MAX_TOKENS:-2048}"
LCB_RELEASE_VERSION="${LCB_RELEASE_VERSION:-release_v5}"
LCB_START_DATE="${LCB_START_DATE:-2024-08-01}"
LCB_END_DATE="${LCB_END_DATE:-}"
LCB_DTYPE="${LCB_DTYPE:-bfloat16}"
LCB_NUM_PROCESS_EVALUATE="${LCB_NUM_PROCESS_EVALUATE:-8}"
LCB_TIMEOUT="${LCB_TIMEOUT:-6}"
LCB_HF_ENDPOINT="${LCB_HF_ENDPOINT:-https://huggingface.co}"
LCB_DATASET_DIR="${LCB_DATASET_DIR:-$WORKSPACE/data/livecodebench/code_generation_lite}"
CHECK_ONLY="${CHECK_ONLY:-0}"
CHECK_DATA="${CHECK_DATA:-1}"
SMOKE_TEST="${SMOKE_TEST:-0}"
OUTPUT_DIR="${OUTPUT_DIR:-$EVAL_DIR/${MODEL_NAME}_lcb_$(date +%m%d_%H%M)}"
LCB_SRC="${LCB_SRC:-$SHAREDATA/workspace/LiveCodeBench}"

mkdir -p "$OUTPUT_DIR" "$LOG_DIR"

set +eu
source /usr/local/Ascend/ascend-toolkit/set_env.sh 2>/dev/null || \
    source /usr/local/Ascend/ascend-toolkit/latest/bin/setenv.bash 2>/dev/null || true
source /usr/local/Ascend/nnal/atb/set_env.sh 2>/dev/null || true
set -eu

export PATH="$CONDA_ENV/bin:$CONDA_BASE/bin:$PATH"
if [ -d "$LCB_SRC/lcb_runner" ]; then
    export PYTHONPATH="$LCB_SRC:${PYTHONPATH:-}"
fi
export VLLM_ATTENTION_BACKEND="${VLLM_ATTENTION_BACKEND:-XFORMERS}"
export VLLM_ASCEND_ENABLE_NZ="${VLLM_ASCEND_ENABLE_NZ:-0}"
export HF_ENDPOINT="$LCB_HF_ENDPOINT"
export HF_HOME="${HF_HOME:-$WORKSPACE/.cache/huggingface}"
export HF_DATASETS_CACHE="${HF_DATASETS_CACHE:-$HF_HOME/datasets}"
mkdir -p "$HF_DATASETS_CACHE"

fail_missing_lcb() {
    echo "ERROR: lcb_runner is not importable in $PYTHON"
    echo ""
    echo "Use a full LiveCodeBench source checkout. The wheel install is incomplete."
    echo "Recommended:"
    echo "  git clone https://github.com/LiveCodeBench/LiveCodeBench.git $SHAREDATA/workspace/LiveCodeBench"
    echo "  export LCB_SRC=$SHAREDATA/workspace/LiveCodeBench"
    echo ""
    echo "Then run:"
    echo "  MODEL_PATH=$MODEL_PATH CHECK_ONLY=1 bash scripts/eval_livecodebench.sh"
    exit 1
}

prepare_lcb_dataset_link() {
    if [ -d "$LCB_DATASET_DIR" ] && [ -d "$LCB_SRC" ]; then
        mkdir -p "$LCB_SRC/livecodebench"
        if [ ! -e "$LCB_SRC/livecodebench/code_generation_lite" ]; then
            ln -s "$LCB_DATASET_DIR" "$LCB_SRC/livecodebench/code_generation_lite"
            echo "Linked local LCB dataset: $LCB_SRC/livecodebench/code_generation_lite -> $LCB_DATASET_DIR"
        fi
    fi
}

check_lcb_env() {
    LCB_SRC="$LCB_SRC" "$WORKSPACE/scripts/check_livecodebench_env.sh" "$PYTHON"

    if [ ! -e "$MODEL_PATH" ]; then
        echo "ERROR: MODEL_PATH does not exist: $MODEL_PATH"
        exit 1
    fi

    if [ ! -d "$LCB_SRC/lcb_runner" ]; then
        echo "ERROR: LCB_SRC must point to a full LiveCodeBench checkout: $LCB_SRC"
        echo "The pip wheel currently lacks lcb_runner.runner and evaluation modules."
        exit 1
    fi

    (cd "$LCB_SRC" && "$PYTHON" - "$LCB_MODEL" <<'PY'
import sys
from lcb_runner.lm_styles import LanguageModelStore

model = sys.argv[1]
if model not in LanguageModelStore:
    matches = [name for name in LanguageModelStore if model.lower() in name.lower()]
    print(f"ERROR: LCB_MODEL={model!r} is not in lcb_runner.lm_styles.LanguageModelStore")
    if matches:
        print("Close matches:")
        for name in matches[:20]:
            print(f"  {name}")
    else:
        print("Set LCB_MODEL to a registered LiveCodeBench model name, while MODEL_PATH points to local weights.")
        print("First registered names:")
        for name in list(LanguageModelStore)[:30]:
            print(f"  {name}")
    sys.exit(1)
print(f"LCB_MODEL OK: {model}")
PY
)

    if [ "$CHECK_DATA" = "1" ]; then
        (cd "$LCB_SRC" && "$PYTHON" - "$LCB_MODEL" "$LCB_RELEASE_VERSION" "$LCB_START_DATE" "$LCB_END_DATE" <<'PY'
import sys
from lcb_runner.runner.parser import get_args
from lcb_runner.runner.scenario_router import build_prompt_benchmark

model, release_version, start_date, end_date = sys.argv[1:5]
argv = [
    "lcb-check",
    "--model", model,
    "--scenario", "codegeneration",
    "--release_version", release_version,
]
if start_date:
    argv.extend(["--start_date", start_date])
if end_date:
    argv.extend(["--end_date", end_date])
sys.argv = argv
args = get_args()
benchmark, _ = build_prompt_benchmark(args)
print(f"LCB data OK: {len(benchmark)} codegeneration instances after filters")
if benchmark:
    print(f"First question_id: {benchmark[0].question_id}")
PY
)
    fi
}

echo "=========================================="
echo "  LiveCodeBench Evaluation"
echo "  Python:     $PYTHON"
echo "  Model path: $MODEL_PATH"
echo "  LCB model:  $LCB_MODEL"
echo "  LCB src:    $LCB_SRC"
echo "  TP:         $INFER_TP"
echo "  N:          $N_SAMPLES"
echo "  Temp:       $TEMPERATURE"
echo "  Release:    $LCB_RELEASE_VERSION"
echo "  HF endpoint:$HF_ENDPOINT"
echo "  HF cache:   $HF_HOME"
echo "  Dataset:    ${LCB_DATASET_DIR:-<hub>}"
echo "  Output:     $OUTPUT_DIR"
echo "=========================================="

"$PYTHON" -c "import lcb_runner" 2>/dev/null || fail_missing_lcb
prepare_lcb_dataset_link
check_lcb_env

if [ "$CHECK_ONLY" = "1" ]; then
    echo "CHECK_ONLY complete. No model inference was started."
    exit 0
fi

RUN_ARGS=(
    -m lcb_runner.runner.main
    --model "$LCB_MODEL"
    --local_model_path "$MODEL_PATH"
    --scenario codegeneration
    --release_version "$LCB_RELEASE_VERSION"
    --start_date "$LCB_START_DATE"
    --n "$N_SAMPLES"
    --temperature "$TEMPERATURE"
    --top_p "$TOP_P"
    --max_tokens "$MAX_TOKENS"
    --tensor_parallel_size "$INFER_TP"
    --dtype "$LCB_DTYPE"
    --trust_remote_code
    --evaluate
    --num_process_evaluate "$LCB_NUM_PROCESS_EVALUATE"
    --timeout "$LCB_TIMEOUT"
)

if [ -n "$LCB_END_DATE" ]; then
    RUN_ARGS+=(--end_date "$LCB_END_DATE")
fi

if [ "$SMOKE_TEST" = "1" ]; then
    RUN_ARGS+=(--debug)
fi

if [ -n "${LCB_RUNNER_EXTRA_ARGS:-}" ]; then
    # shellcheck disable=SC2206
    EXTRA_ARGS=($LCB_RUNNER_EXTRA_ARGS)
    RUN_ARGS+=("${EXTRA_ARGS[@]}")
fi

echo "$(date '+%F %T') [LCB] running official lcb_runner..."
(
    cd "$LCB_SRC"
    "$PYTHON" "${RUN_ARGS[@]}"
) 2>&1 | tee "$OUTPUT_DIR/livecodebench.log"

LCB_MODEL_REPR="$(
    cd "$LCB_SRC"
    "$PYTHON" - "$LCB_MODEL" <<'PY'
import sys
from lcb_runner.lm_styles import LanguageModelStore
print(LanguageModelStore[sys.argv[1]].model_repr)
PY
)"
if [ -d "$LCB_SRC/output/$LCB_MODEL_REPR" ]; then
    mkdir -p "$OUTPUT_DIR/output"
    rm -rf "$OUTPUT_DIR/output/$LCB_MODEL_REPR"
    cp -a "$LCB_SRC/output/$LCB_MODEL_REPR" "$OUTPUT_DIR/output/"
fi

echo "=========================================="
echo "  LiveCodeBench complete"
echo "  Official outputs are under: $OUTPUT_DIR/output"
echo "  Log: $OUTPUT_DIR/livecodebench.log"
echo "=========================================="
