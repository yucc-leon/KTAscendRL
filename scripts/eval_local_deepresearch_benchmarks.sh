#!/bin/bash
# Run local, fixed-corpus DeepResearch benchmark splits.
set -euo pipefail

SHAREDATA="${SHAREDATA:-/path/to/workspace}"
WORKSPACE="${WORKSPACE:-$SHAREDATA/workspace/KTAscendRL}"
CONDA_BASE="${CONDA_BASE:-$SHAREDATA/miniforge3}"
CONDA_ENV="${CONDA_ENV:-$CONDA_BASE/envs/verl-rl-train}"
PYTHON="${PYTHON:-$CONDA_ENV/bin/python}"
EVAL_DIR="${EVAL_DIR:-$WORKSPACE/eval_results}"

LOCAL_DEEPRESEARCH_MODEL="${LOCAL_DEEPRESEARCH_MODEL:-${LOCAL_SEARCH_MODEL:-${MODEL_NAME:-}}}"
LOCAL_DEEPRESEARCH_BENCHMARKS="${LOCAL_DEEPRESEARCH_BENCHMARKS:-hotpotqa_local_bridge,hotpotqa_local_comparison,handcrafted_local_mixed}"
LOCAL_DEEPRESEARCH_LIMIT="${LOCAL_DEEPRESEARCH_LIMIT:-3}"
LOCAL_DEEPRESEARCH_MAX_TURNS="${LOCAL_DEEPRESEARCH_MAX_TURNS:-8}"
LOCAL_DEEPRESEARCH_MAX_TOKENS="${LOCAL_DEEPRESEARCH_MAX_TOKENS:-512}"
LOCAL_DEEPRESEARCH_TEMPERATURE="${LOCAL_DEEPRESEARCH_TEMPERATURE:-0.0}"
LOCAL_DEEPRESEARCH_CHAT_TEMPLATE_ENABLE_THINKING="${LOCAL_DEEPRESEARCH_CHAT_TEMPLATE_ENABLE_THINKING:-false}"
LOCAL_DEEPRESEARCH_DATA_ROOT="${LOCAL_DEEPRESEARCH_DATA_ROOT:-$WORKSPACE/data/local_deepresearch_benchmarks}"
CHECK_ONLY="${CHECK_ONLY:-0}"
OUTPUT_ROOT="${OUTPUT_ROOT:-$EVAL_DIR/local_deepresearch_${LOCAL_DEEPRESEARCH_MODEL:-check}_$(date +%m%d_%H%M)}"

mkdir -p "$OUTPUT_ROOT"

"$PYTHON" "$WORKSPACE/scripts/build_local_deepresearch_benchmarks.py" \
    --output-root "$LOCAL_DEEPRESEARCH_DATA_ROOT"

IFS=',' read -r -a BENCHMARKS <<< "$LOCAL_DEEPRESEARCH_BENCHMARKS"

echo "=========================================="
echo "  Local DeepResearch Benchmarks"
echo "  Python:     $PYTHON"
echo "  Model:      ${LOCAL_DEEPRESEARCH_MODEL:-<unset>}"
echo "  Benchmarks: $LOCAL_DEEPRESEARCH_BENCHMARKS"
echo "  Limit:      $LOCAL_DEEPRESEARCH_LIMIT"
echo "  Output:     $OUTPUT_ROOT"
echo "=========================================="

for benchmark in "${BENCHMARKS[@]}"; do
    benchmark="${benchmark//[[:space:]]/}"
    [ -n "$benchmark" ] || continue

    tasks_file="$LOCAL_DEEPRESEARCH_DATA_ROOT/$benchmark/tasks.jsonl"
    docs_file="$LOCAL_DEEPRESEARCH_DATA_ROOT/$benchmark/docs.jsonl"
    if [ ! -f "$tasks_file" ] || [ ! -f "$docs_file" ]; then
        echo "ERROR: benchmark files not found for $benchmark" >&2
        exit 2
    fi

    out_dir="$OUTPUT_ROOT/$benchmark"
    mkdir -p "$out_dir"
    echo ""
    echo "----- $benchmark -----"
    args=(
        "$WORKSPACE/scripts/run_local_search_rollout.py"
        --tasks-file "$tasks_file" \
        --docs-file "$docs_file" \
        --output-dir "$out_dir" \
        --model "$LOCAL_DEEPRESEARCH_MODEL" \
        --limit "$LOCAL_DEEPRESEARCH_LIMIT" \
        --max-turns "$LOCAL_DEEPRESEARCH_MAX_TURNS" \
        --max-tokens "$LOCAL_DEEPRESEARCH_MAX_TOKENS" \
        --temperature "$LOCAL_DEEPRESEARCH_TEMPERATURE" \
        --chat-template-enable-thinking "$LOCAL_DEEPRESEARCH_CHAT_TEMPLATE_ENABLE_THINKING"
    )
    if [ "$CHECK_ONLY" = "1" ]; then
        args+=(--check-only)
    fi
    "$PYTHON" "${args[@]}" 2>&1 | tee "$out_dir/local_search_rollout.log"
done

"$PYTHON" - "$OUTPUT_ROOT" <<'PY'
import json
import sys
from pathlib import Path

root = Path(sys.argv[1])
summary = {}
for path in sorted(root.glob("*/local_search_summary.json")):
    with path.open(encoding="utf-8") as f:
        summary[path.parent.name] = json.load(f)
(root / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
print("")
print("AGGREGATE BENCHMARK SUMMARY")
for name, item in summary.items():
    fields = {
        "records": item.get("records"),
        "accuracy": item.get("accuracy"),
        "finish_rate": item.get("finish_rate"),
        "opened_gold_doc_rate": item.get("opened_gold_doc_rate"),
        "avg_invalid_actions": item.get("avg_invalid_actions"),
    }
    print(f"{name}: {fields}")
PY
