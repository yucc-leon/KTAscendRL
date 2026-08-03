#!/bin/bash
# Run Search-R1 fixed-corpus QA evaluation by benchmark/data_source.
set -euo pipefail

SHAREDATA="${SHAREDATA:-/path/to/workspace}"
WORKSPACE="${WORKSPACE:-$SHAREDATA/workspace/KTAscendRL}"
CONDA_BASE="${CONDA_BASE:-$SHAREDATA/miniforge3}"
CONDA_ENV="${CONDA_ENV:-$CONDA_BASE/envs/verl-rl-train}"
PYTHON="${PYTHON:-$CONDA_ENV/bin/python}"
EVAL_DIR="${EVAL_DIR:-$WORKSPACE/eval_results}"

SEARCH_R1_EVAL_MODEL="${SEARCH_R1_EVAL_MODEL:-${MODEL_NAME:-}}"
SEARCH_R1_BENCHMARKS="${SEARCH_R1_BENCHMARKS:-nq,hotpotqa,triviaqa,popqa,2wikimultihopqa,musique,bamboogle}"
SEARCH_R1_LIMIT_PER_BENCHMARK="${SEARCH_R1_LIMIT_PER_BENCHMARK:-2}"
SEARCH_R1_RANDOM_SEED="${SEARCH_R1_RANDOM_SEED:-}"
SEARCH_R1_MAX_TURNS="${SEARCH_R1_MAX_TURNS:-4}"
SEARCH_R1_MAX_TOKENS="${SEARCH_R1_MAX_TOKENS:-1024}"
SEARCH_R1_TOPK="${SEARCH_R1_TOPK:-3}"
SEARCH_R1_MAX_DOC_CHARS="${SEARCH_R1_MAX_DOC_CHARS:-2000}"
SEARCH_R1_TEMPERATURE="${SEARCH_R1_TEMPERATURE:-0.0}"
SEARCH_R1_TOP_P="${SEARCH_R1_TOP_P:-}"
SEARCH_R1_RETRIES="${SEARCH_R1_RETRIES:-3}"
SEARCH_R1_CHAT_TEMPLATE_ENABLE_THINKING="${SEARCH_R1_CHAT_TEMPLATE_ENABLE_THINKING:-false}"
CHECK_ONLY="${CHECK_ONLY:-0}"
OUTPUT_ROOT="${OUTPUT_ROOT:-$EVAL_DIR/search_r1_benchmarks_${SEARCH_R1_EVAL_MODEL:-check}_$(date +%m%d_%H%M)}"

mkdir -p "$OUTPUT_ROOT"
IFS=',' read -r -a BENCHMARKS <<< "$SEARCH_R1_BENCHMARKS"

echo "=========================================="
echo "  Search-R1 Benchmark Suite"
echo "  Python:     $PYTHON"
echo "  Model:      ${SEARCH_R1_EVAL_MODEL:-<unset>}"
echo "  Benchmarks: $SEARCH_R1_BENCHMARKS"
echo "  Limit each: $SEARCH_R1_LIMIT_PER_BENCHMARK"
echo "  Rand seed:  ${SEARCH_R1_RANDOM_SEED:-<unset>}"
echo "  Output:     $OUTPUT_ROOT"
echo "=========================================="

for benchmark in "${BENCHMARKS[@]}"; do
    benchmark="${benchmark//[[:space:]]/}"
    [ -n "$benchmark" ] || continue

    out_dir="$OUTPUT_ROOT/$benchmark"
    mkdir -p "$out_dir"
    echo ""
    echo "----- searchR1_$benchmark -----"
    OUTPUT_DIR="$out_dir" \
    SEARCH_R1_EVAL_MODEL="$SEARCH_R1_EVAL_MODEL" \
    SEARCH_R1_DATA_SOURCES="searchR1_$benchmark" \
    SEARCH_R1_LIMIT="$SEARCH_R1_LIMIT_PER_BENCHMARK" \
    SEARCH_R1_RANDOM_SEED="$SEARCH_R1_RANDOM_SEED" \
    SEARCH_R1_TOPK="$SEARCH_R1_TOPK" \
    SEARCH_R1_MAX_TURNS="$SEARCH_R1_MAX_TURNS" \
    SEARCH_R1_MAX_TOKENS="$SEARCH_R1_MAX_TOKENS" \
    SEARCH_R1_MAX_DOC_CHARS="$SEARCH_R1_MAX_DOC_CHARS" \
    SEARCH_R1_TEMPERATURE="$SEARCH_R1_TEMPERATURE" \
    SEARCH_R1_TOP_P="$SEARCH_R1_TOP_P" \
    SEARCH_R1_RETRIES="$SEARCH_R1_RETRIES" \
    SEARCH_R1_CHAT_TEMPLATE_ENABLE_THINKING="$SEARCH_R1_CHAT_TEMPLATE_ENABLE_THINKING" \
    CHECK_ONLY="$CHECK_ONLY" \
    bash "$WORKSPACE/scripts/eval_search_r1_qa.sh"
done

"$PYTHON" - "$OUTPUT_ROOT" <<'PY'
import json
import sys
from pathlib import Path

root = Path(sys.argv[1])
summary = {}
for path in sorted(root.glob("*/search_r1_summary.json")):
    with path.open(encoding="utf-8") as f:
        summary[path.parent.name] = json.load(f)
(root / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
print("")
print("AGGREGATE SEARCH-R1 BENCHMARK SUMMARY")
for name, item in summary.items():
    fields = {
        "records": item.get("records"),
        "official_em_score_rate": item.get("official_em_score_rate"),
        "official_answer_rate": item.get("official_answer_rate"),
        "exact_match_rate": item.get("exact_match_rate"),
        "contains_match_rate": item.get("contains_match_rate"),
        "relaxed_contains_match_rate": item.get("relaxed_contains_match_rate"),
        "finish_rate": item.get("finish_rate"),
        "avg_invalid_actions": item.get("avg_invalid_actions"),
        "error_count": item.get("error_count"),
    }
    print(f"{name}: {fields}")
PY
