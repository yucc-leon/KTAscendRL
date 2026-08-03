#!/usr/bin/env bash
# Run the local benchmark wrappers against a remote OpenAI-compatible model API.
#
# Usage:
#   TARGET_OPENAI_BASE_URL=http://remote-host:30141/v1 \
#   TARGET_OPENAI_API_KEY=EMPTY \
#   JUDGE_OPENAI_BASE_URL=http://judge-host:30131/v1 \
#   JUDGE_OPENAI_API_KEY=... \
#   MODEL_NAME=qwen3-30b-a3b-sft \
#   bash scripts/eval_remote_sft_benchmarks.sh
set -euo pipefail

SHAREDATA="${SHAREDATA:-/path/to/workspace}"
WORKSPACE="${WORKSPACE:-$SHAREDATA/workspace/KTAscendRL}"
CONDA_BASE="${CONDA_BASE:-$SHAREDATA/miniforge3}"
CONDA_ENV="${CONDA_ENV:-$CONDA_BASE/envs/verl-rl-train}"
PYTHON="${PYTHON:-$CONDA_ENV/bin/python}"
LCB_CONDA_ENV="${LCB_CONDA_ENV:-$CONDA_BASE/envs/evalscope-lcb}"
LCB_PYTHON="${LCB_PYTHON:-$LCB_CONDA_ENV/bin/python}"
EVAL_DIR="${EVAL_DIR:-$WORKSPACE/eval_results}"

TARGET_OPENAI_BASE_URL="${TARGET_OPENAI_BASE_URL:-${OPENAI_BASE_URL:-}}"
TARGET_OPENAI_API_KEY="${TARGET_OPENAI_API_KEY:-${OPENAI_API_KEY:-EMPTY}}"
TARGET_OPENAI_BASE_URL="${TARGET_OPENAI_BASE_URL:?ERROR: TARGET_OPENAI_BASE_URL or OPENAI_BASE_URL must point to the model /v1 endpoint}"
MODEL_NAME="${MODEL_NAME:-qwen3-30b-a3b-sft}"

RUN_LCB="${RUN_LCB:-1}"
RUN_BROWSECOMP="${RUN_BROWSECOMP:-1}"
CHECK_ONLY="${CHECK_ONLY:-0}"

LCB_LOCAL_PATH="${LCB_LOCAL_PATH:-$WORKSPACE/data/evalscope_lcb_local}"
LCB_SUBSETS="${LCB_SUBSETS:-official_v6_20250201_20250531}"
LCB_MAX_TOKENS="${LCB_MAX_TOKENS:-16384}"
LCB_TEMPERATURE="${LCB_TEMPERATURE:-0.7}"
LCB_TOP_P="${LCB_TOP_P:-0.8}"
LCB_TOP_K="${LCB_TOP_K:-20}"
LCB_MIN_P="${LCB_MIN_P:-0.0}"
LCB_SEED="${LCB_SEED:-42}"
LCB_EVAL_BATCH_SIZE="${LCB_EVAL_BATCH_SIZE:-4}"
LCB_API_TIMEOUT="${LCB_API_TIMEOUT:-1800}"
LCB_STREAM="${LCB_STREAM:-0}"
LCB_STOP_SEQS="${LCB_STOP_SEQS:-}"
LCB_TRUNCATE_FIRST_CODE_BLOCK="${LCB_TRUNCATE_FIRST_CODE_BLOCK:-0}"
LCB_REVIEW_TIMEOUT="${LCB_REVIEW_TIMEOUT:-30}"
LCB_LIMIT="${LCB_LIMIT:-}"
LCB_SAMPLE_SIZE="${LCB_SAMPLE_SIZE:-}"
LCB_SAMPLE_SEED="${LCB_SAMPLE_SEED:-42}"
LCB_SAMPLE_DIR="${LCB_SAMPLE_DIR:-}"
LCB_SYSTEM_PROMPT="${LCB_SYSTEM_PROMPT:-}"
LCB_PROMPT_PREFIX="${LCB_PROMPT_PREFIX:-}"
LCB_ASSISTANT_PREFILL="${LCB_ASSISTANT_PREFILL:-}"
LCB_NO_THINK="${LCB_NO_THINK:-0}"
LCB_EXTRA_BODY="${LCB_EXTRA_BODY:-}"

BROWSECOMP_LIMIT="${BROWSECOMP_LIMIT:-10}"
BROWSECOMP_SEARCH_PROVIDER="${BROWSECOMP_SEARCH_PROVIDER:-serper}"
BROWSECOMP_SEARCH_CACHE="${BROWSECOMP_SEARCH_CACHE:-$EVAL_DIR/search_cache/serper_remote_eval.sqlite}"
BROWSECOMP_MAX_SEARCH_CALLS="${BROWSECOMP_MAX_SEARCH_CALLS:-0}"
BROWSECOMP_AGENT_MAX_TURNS="${BROWSECOMP_AGENT_MAX_TURNS:-12}"
BROWSECOMP_AGENT_SEARCH_RESULTS="${BROWSECOMP_AGENT_SEARCH_RESULTS:-8}"
BROWSECOMP_AGENT_PAGE_CHARS="${BROWSECOMP_AGENT_PAGE_CHARS:-16000}"
BROWSECOMP_AGENT_AUTO_VISIT_TOPK="${BROWSECOMP_AGENT_AUTO_VISIT_TOPK:-0}"
BROWSECOMP_AGENT_AUTO_VISIT_CHARS="${BROWSECOMP_AGENT_AUTO_VISIT_CHARS:-4000}"
BROWSECOMP_AGENT_AUTO_VISIT_SKIP_DOMAINS="${BROWSECOMP_AGENT_AUTO_VISIT_SKIP_DOMAINS:-}"
BROWSECOMP_MAX_OUTPUT_TOKENS="${BROWSECOMP_MAX_OUTPUT_TOKENS:-4096}"
BROWSECOMP_CHAT_TEMPLATE_ENABLE_THINKING="${BROWSECOMP_CHAT_TEMPLATE_ENABLE_THINKING:-false}"
BROWSECOMP_SCORER_CHAT_TEMPLATE_ENABLE_THINKING="${BROWSECOMP_SCORER_CHAT_TEMPLATE_ENABLE_THINKING:-unset}"
BROWSECOMP_TEMPERATURE="${BROWSECOMP_TEMPERATURE:-0.0}"
BROWSECOMP_SCORER_MODEL="${BROWSECOMP_SCORER_MODEL:-gpt-4.1}"
BROWSECOMP_SCORER_PROVIDER="${BROWSECOMP_SCORER_PROVIDER:-openai-compatible}"

mkdir -p "$EVAL_DIR"
export PATH="$CONDA_ENV/bin:$CONDA_BASE/bin:$PATH"
export OPENAI_BASE_URL="$TARGET_OPENAI_BASE_URL"
export OPENAI_API_KEY="$TARGET_OPENAI_API_KEY"

LCB_N_DISPLAY="${LCB_SAMPLE_SIZE:-${LCB_LIMIT:-<full>}}"
if [ -z "$LCB_SAMPLE_SIZE" ] && [ -z "$LCB_LIMIT" ] && [ -n "$LCB_SAMPLE_DIR" ]; then
    LCB_N_DISPLAY="sample-dir:$LCB_SAMPLE_DIR"
fi

echo "=========================================="
echo "  Remote SFT Benchmark Evaluation"
echo "  Python:  $PYTHON"
echo "  LCB py:  $LCB_PYTHON"
echo "  API:     $TARGET_OPENAI_BASE_URL"
echo "  Model:   $MODEL_NAME"
echo "  LCB:     $RUN_LCB ($LCB_SUBSETS)"
echo "  LCB n:   $LCB_N_DISPLAY"
echo "  Browse:  $RUN_BROWSECOMP (limit=$BROWSECOMP_LIMIT)"
echo "=========================================="

curl -fsS "$TARGET_OPENAI_BASE_URL/models" \
    -H "Authorization: Bearer $TARGET_OPENAI_API_KEY" >/dev/null

if [ "$CHECK_ONLY" = "1" ]; then
    echo "CHECK_ONLY complete. Remote /models is reachable."
    exit 0
fi

if [ "$RUN_LCB" = "1" ]; then
    LCB_EFFECTIVE_LOCAL_PATH="$LCB_LOCAL_PATH"
    if [ -n "$LCB_SAMPLE_SIZE" ]; then
        LCB_SAMPLE_DIR="${LCB_SAMPLE_DIR:-$EVAL_DIR/lcb_samples_n${LCB_SAMPLE_SIZE}_seed${LCB_SAMPLE_SEED}_$(date +%m%d_%H%M%S)}"
        mkdir -p "$LCB_SAMPLE_DIR"
        "$LCB_PYTHON" - "$LCB_LOCAL_PATH" "$LCB_SAMPLE_DIR" "$LCB_SAMPLE_SIZE" "$LCB_SAMPLE_SEED" "$LCB_SUBSETS" <<'PY'
import hashlib
import json
import random
import shutil
import sys
from pathlib import Path

src_dir = Path(sys.argv[1])
dst_dir = Path(sys.argv[2])
sample_size = int(sys.argv[3])
seed = int(sys.argv[4])
subsets = [s for s in sys.argv[5].split(",") if s]

for subset in subsets:
    src = src_dir / f"{subset}.jsonl"
    if not src.is_file():
        raise SystemExit(f"missing LCB local subset: {src}")
    rows = src.read_text().splitlines()
    dst = dst_dir / f"{subset}.jsonl"
    if sample_size >= len(rows):
        shutil.copyfile(src, dst)
        print(f"LCB sample {subset}: copied all {len(rows)} rows -> {dst}")
        continue

    digest = hashlib.sha256(subset.encode("utf-8")).hexdigest()
    rng = random.Random(seed + int(digest[:8], 16))
    indices = sorted(rng.sample(range(len(rows)), sample_size))
    with dst.open("w", encoding="utf-8") as f:
        for idx in indices:
            f.write(rows[idx])
            f.write("\n")
    print(f"LCB sample {subset}: {sample_size}/{len(rows)} rows, seed={seed}, indices={indices} -> {dst}")
PY
        LCB_EFFECTIVE_LOCAL_PATH="$LCB_SAMPLE_DIR"
        LCB_LIMIT=""
    elif [ -n "$LCB_SAMPLE_DIR" ]; then
        # Reuse a prebuilt sample directory. This is intentionally separate
        # from LCB_LOCAL_PATH so callers can distinguish raw local LCB slices
        # from deterministic sampled slices in logs and task commands.
        LCB_EFFECTIVE_LOCAL_PATH="$LCB_SAMPLE_DIR"
        LCB_LIMIT=""
    fi

    IFS=',' read -r -a subsets <<< "$LCB_SUBSETS"
    for subset in "${subsets[@]}"; do
        if [ ! -f "$LCB_EFFECTIVE_LOCAL_PATH/$subset.jsonl" ]; then
            echo "ERROR: missing LCB local subset: $LCB_EFFECTIVE_LOCAL_PATH/$subset.jsonl" >&2
            echo "Available subsets:" >&2
            find "$LCB_EFFECTIVE_LOCAL_PATH" -maxdepth 1 -type f -name '*.jsonl' -printf '  %f\n' >&2
            exit 1
        fi
        out="$EVAL_DIR/lcb_${MODEL_NAME}_${subset}_$(date +%m%d_%H%M)"
        LCB_ARGS=(
            "$WORKSPACE/scripts/run_evalscope_lcb_local.py"
            --model "$MODEL_NAME" \
            --api-url "$TARGET_OPENAI_BASE_URL" \
            --api-key "$TARGET_OPENAI_API_KEY" \
            --local-path "$LCB_EFFECTIVE_LOCAL_PATH" \
            --subset "$subset" \
            --work-dir "$out" \
            --max-tokens "$LCB_MAX_TOKENS" \
            --temperature "$LCB_TEMPERATURE" \
            --top-p "$LCB_TOP_P" \
            --top-k "$LCB_TOP_K" \
            --min-p "$LCB_MIN_P" \
            --seed "$LCB_SEED" \
            --api-timeout "$LCB_API_TIMEOUT" \
            --review-timeout "$LCB_REVIEW_TIMEOUT" \
            --eval-batch-size "$LCB_EVAL_BATCH_SIZE"
        )
        if [ -n "${LCB_REPEATS:-}" ]; then
            LCB_ARGS+=(--repeats "$LCB_REPEATS")
        fi
        if [ "$LCB_STREAM" = "1" ]; then
            LCB_ARGS+=(--stream)
        fi
        if [ -n "$LCB_STOP_SEQS" ]; then
            IFS='|' read -r -a stop_seqs <<< "$LCB_STOP_SEQS"
            for stop_seq in "${stop_seqs[@]}"; do
                LCB_ARGS+=(--stop-seq "$stop_seq")
            done
        fi
        if [ "$LCB_TRUNCATE_FIRST_CODE_BLOCK" = "1" ]; then
            LCB_ARGS+=(--truncate-first-code-block)
        fi
        if [ -n "$LCB_SYSTEM_PROMPT" ]; then
            LCB_ARGS+=(--system-prompt "$LCB_SYSTEM_PROMPT")
        fi
        if [ "$LCB_NO_THINK" = "1" ] && [ -z "$LCB_PROMPT_PREFIX" ]; then
            LCB_PROMPT_PREFIX=$'/no_think\n'
        fi
        if [ -n "$LCB_PROMPT_PREFIX" ]; then
            LCB_ARGS+=(--prompt-prefix "$LCB_PROMPT_PREFIX")
        fi
        if [ -n "$LCB_ASSISTANT_PREFILL" ]; then
            LCB_ARGS+=(--assistant-prefill "$LCB_ASSISTANT_PREFILL")
        fi
        if [ -n "$LCB_EXTRA_BODY" ]; then
            LCB_ARGS+=(--extra-body "$LCB_EXTRA_BODY")
        fi
        if [ -n "$LCB_LIMIT" ]; then
            LCB_ARGS+=(--limit "$LCB_LIMIT")
        fi
        "$LCB_PYTHON" "${LCB_ARGS[@]}" 2>&1 | tee "$out.log"
    done
fi

if [ "$RUN_BROWSECOMP" = "1" ]; then
    if [ -n "${JUDGE_OPENAI_BASE_URL:-}" ] && [ -z "${BROWSECOMP_SCORER_BASE_URL:-}" ]; then
        export BROWSECOMP_SCORER_BASE_URL="$JUDGE_OPENAI_BASE_URL"
    fi
    if [ -n "${JUDGE_OPENAI_API_KEY:-}" ] && [ -z "${BROWSECOMP_SCORER_API_KEY:-}" ]; then
        export BROWSECOMP_SCORER_API_KEY="$JUDGE_OPENAI_API_KEY"
    fi
    if [ "$BROWSECOMP_SCORER_MODEL" != "$MODEL_NAME" ] && [ -z "${BROWSECOMP_SCORER_BASE_URL:-}" ] && [ -z "${JUDGE_OPENAI_BASE_URL:-}" ]; then
        echo "WARNING: BrowseComp scorer model is $BROWSECOMP_SCORER_MODEL but no separate judge endpoint was set."
        echo "WARNING: Set JUDGE_OPENAI_BASE_URL/JUDGE_OPENAI_API_KEY if the target vLLM server only serves $MODEL_NAME."
    fi
    export BROWSECOMP_MODEL="$MODEL_NAME"
    export BROWSECOMP_PROVIDER="${BROWSECOMP_PROVIDER:-openai-compatible-agent}"
    export BROWSECOMP_WITH_BROWSING="${BROWSECOMP_WITH_BROWSING:-1}"
    export BROWSECOMP_SEARCH_PROVIDER
    export BROWSECOMP_SEARCH_CACHE
    export BROWSECOMP_MAX_SEARCH_CALLS
    export BROWSECOMP_LIMIT
    export BROWSECOMP_AGENT_MAX_TURNS
    export BROWSECOMP_AGENT_SEARCH_RESULTS
    export BROWSECOMP_AGENT_PAGE_CHARS
    export BROWSECOMP_AGENT_AUTO_VISIT_TOPK
    export BROWSECOMP_AGENT_AUTO_VISIT_CHARS
    export BROWSECOMP_AGENT_AUTO_VISIT_SKIP_DOMAINS
    export BROWSECOMP_SCORER_WORKERS
    export BROWSECOMP_MAX_PENDING_SCORERS
    export BROWSECOMP_MAX_OUTPUT_TOKENS
    export BROWSECOMP_CHAT_TEMPLATE_ENABLE_THINKING
    export BROWSECOMP_SCORER_CHAT_TEMPLATE_ENABLE_THINKING
    export BROWSECOMP_TEMPERATURE
    export BROWSECOMP_SCORER_MODEL
    export BROWSECOMP_SCORER_PROVIDER
    export OUTPUT_DIR="${OUTPUT_DIR:-$EVAL_DIR/browsecomp_${MODEL_NAME}_serper_$(date +%m%d_%H%M)}"
    "$WORKSPACE/scripts/eval_browsecomp.sh"
fi
