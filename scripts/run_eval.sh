#!/bin/bash
# ============================================================================
# 训练前/后独立评测脚本
#
# 评测任务：
#   math       - MATH500 + AIME2024 (verl main_generation + main_eval)
#   lcb        - LiveCodeBench code generation pass@1
#   browsecomp - BrowseComp deep-research/browser benchmark
#   local_search - Local search/open/finish zero-shot diagnostic
#   search_r1   - Search-R1 NQ/HotpotQA local-retrieval QA
#   search_r1_suite - Search-R1 fixed-corpus benchmark suite by data_source
#   benchmarks - lcb + browsecomp
#   all        - math + lcb + browsecomp
#
# 用法（独立提交）：
#   export EVAL_TASK=math MODEL_PATH=/path/to/model
#   bash scripts/run_eval.sh
#
# 用法（嵌入训练脚本）：
#   _EVAL_EMBEDDED=1 EVAL_TASK=math MODEL_PATH=$MP EVAL_LABEL=before \
#       bash scripts/run_eval.sh
#
# 环境变量：
#   EVAL_TASK    - math / lcb / browsecomp / local_search / search_r1 / search_r1_suite / benchmarks / all (必需)
#   MODEL_PATH   - 模型路径 (math/lcb 必需；browsecomp API 模式不需要)
#   EVAL_LABEL   - 标签，如 before_train / after_train (可选)
# ============================================================================
set -euo pipefail

SHAREDATA="/path/to/workspace"
CONDA_BASE="$SHAREDATA/miniforge3"
WORKSPACE="$SHAREDATA/workspace/KTAscendRL"
DATA_DIR="$WORKSPACE/data"
LOG_DIR="$WORKSPACE/logs"
EVAL_DIR="$WORKSPACE/eval_results"

EVAL_TASK="${EVAL_TASK:?ERROR: EVAL_TASK not set}"
MODEL_PATH="${MODEL_PATH:-}"
EVAL_LABEL="${EVAL_LABEL:-}"

case "$EVAL_TASK" in
    math|lcb|all|benchmarks)
        MODEL_PATH="${MODEL_PATH:?ERROR: MODEL_PATH not set for EVAL_TASK=$EVAL_TASK}"
        ;;
esac

mkdir -p "$LOG_DIR" "$EVAL_DIR"

# CANN
set +eu
source /usr/local/Ascend/ascend-toolkit/set_env.sh 2>/dev/null || \
    source /usr/local/Ascend/ascend-toolkit/latest/bin/setenv.bash 2>/dev/null || true
source /usr/local/Ascend/nnal/atb/set_env.sh 2>/dev/null || true
set -eu

PYTHON="$CONDA_BASE/envs/verl-rl-train/bin/python"
export PATH="$CONDA_BASE/envs/verl-rl-train/bin:$CONDA_BASE/bin:$PATH"

export VLLM_ATTENTION_BACKEND=XFORMERS
export VLLM_ASCEND_ENABLE_NZ=0

N_GPUS=$(timeout 5s npu-smi info -l 2>/dev/null | grep "Total Count" | awk '{print $NF}' || echo "")
if [ -z "$N_GPUS" ] || [ "$N_GPUS" -eq 0 ] 2>/dev/null; then
    N_GPUS=$( (ls /dev/davinci[0-9]* 2>/dev/null || true) | wc -l )
fi
[ -z "$N_GPUS" ] || [ "$N_GPUS" -eq 0 ] 2>/dev/null && N_GPUS=4

MODEL_NAME=$(basename "${MODEL_PATH:-${BROWSECOMP_MODEL:-${SEARCH_R1_EVAL_MODEL:-api_model}}}")
LABEL="${EVAL_LABEL:+_${EVAL_LABEL}}"
STAMP=$(date +%m%d_%H%M)
EXP="eval_${EVAL_TASK}_${MODEL_NAME}${LABEL}_${STAMP}"

# 日志：嵌入模式不重定向（用主脚本的日志）
if [ -z "${_EVAL_EMBEDDED:-}" ]; then
    exec > >(tee -a "$LOG_DIR/${EXP}.log") 2>&1
fi

echo "=========================================="
echo "$(date '+%F %T') [EVAL] $EVAL_TASK ${EVAL_LABEL:+($EVAL_LABEL)}"
echo "  Model:  ${MODEL_PATH:-${BROWSECOMP_MODEL:-${SEARCH_R1_EVAL_MODEL:-<api model unset>}}}"
echo "  N_GPUS: $N_GPUS"
echo "=========================================="

# ── Math 评测：verl main_generation → main_eval ──
run_math() {
    local EVAL_DATA="$DATA_DIR/eval/math_val.parquet"
    local REWARD_FN="$WORKSPACE/verl/verl/utils/reward_score/new_math_reward.py"
    local GEN_OUT="$EVAL_DIR/${EXP}_math_gen.parquet"

    if [ ! -f "$EVAL_DATA" ]; then
        echo "ERROR: $EVAL_DATA not found"
        return 1
    fi

    echo "$(date '+%T') [EVAL] Math: generating responses (MATH500+AIME2024, 590 problems)..."
    $PYTHON -m verl.trainer.main_generation \
        trainer.nnodes=1 \
        trainer.n_gpus_per_node=$N_GPUS \
        trainer.device=npu \
        data.path="$EVAL_DATA" \
        data.prompt_key=prompt \
        data.batch_size=512 \
        data.n_samples=1 \
        data.output_path="$GEN_OUT" \
        model.path="$MODEL_PATH" \
        rollout.temperature=0.0 \
        rollout.top_p=1.0 \
        rollout.prompt_length=512 \
        rollout.response_length=2048 \
        rollout.tensor_model_parallel_size=2 \
        rollout.gpu_memory_utilization=0.85 \
        rollout.max_num_batched_tokens=8192 \
        rollout.enforce_eager=True \
        rollout.free_cache_engine=True 2>&1

    echo "$(date '+%T') [EVAL] Math: scoring responses..."
    $PYTHON -m verl.trainer.main_eval \
        data.path="$GEN_OUT" \
        data.prompt_key=prompt \
        data.response_key=responses \
        data.data_source_key=data_source \
        data.reward_model_key=reward_model \
        custom_reward_function.path="$REWARD_FN" \
        custom_reward_function.name=compute_score 2>&1

    echo "$(date '+%T') [EVAL] Math done. Results above."
}

# ── LiveCodeBench 评测：official lcb_runner in-process vLLM ──
run_lcb() {
    local OUT="$EVAL_DIR/${EXP}_lcb"
    mkdir -p "$OUT"

    echo "$(date '+%T') [EVAL] LiveCodeBench: official lcb_runner in-process vLLM..."
    OUTPUT_DIR="$OUT" \
    INFER_TP="${INFER_TP:-$N_GPUS}" \
    MODEL_PATH="$MODEL_PATH" \
    CHECK_ONLY="${CHECK_ONLY:-0}" \
    SMOKE_TEST="${SMOKE_TEST:-0}" \
    bash "$WORKSPACE/scripts/eval_livecodebench.sh"

    # 打印结果
    local RES=$(find "$OUT" -name "*_eval.json" -not -name "*_eval_all.json" | head -1)
    if [ -n "$RES" ]; then
        echo "$(date '+%T') [EVAL] LiveCodeBench results:"
        $PYTHON -c "
import json, sys
with open('$RES') as f:
    data = json.load(f)
d = data[0] if isinstance(data, list) else data
for k, v in (d.items() if isinstance(d, dict) else []):
    if k != 'detail' and not isinstance(v, (dict, list)):
        print(f'  {k}: {v}')
" 2>/dev/null || cat "$RES"
    fi
    echo "$(date '+%T') [EVAL] LiveCodeBench done."
}

# ── BrowseComp 评测：OpenAI Responses API / OpenAI-compatible API ──
run_browsecomp() {
    local OUT="$EVAL_DIR/${EXP}_browsecomp"
    mkdir -p "$OUT"

    echo "$(date '+%T') [EVAL] BrowseComp: browser/deep research benchmark..."
    OUTPUT_DIR="$OUT" \
    MODEL_NAME="$MODEL_NAME" \
    CHECK_ONLY="${CHECK_ONLY:-0}" \
    bash "$WORKSPACE/scripts/eval_browsecomp.sh"

    local SUMMARY="$OUT/browsecomp_summary.json"
    if [ -f "$SUMMARY" ]; then
        echo "$(date '+%T') [EVAL] BrowseComp results:"
        $PYTHON -c "
import json
with open('$SUMMARY') as f:
    data = json.load(f)
for key in ('records', 'correct', 'incorrect', 'accuracy', 'expected_calibration_error'):
    if key in data:
        print(f'  {key}: {data[key]}')
"
    fi
    echo "$(date '+%T') [EVAL] BrowseComp done."
}

# ── Local Search 评测：本地 search/open/finish zero-shot 诊断 ──
run_local_search() {
    local OUT="$EVAL_DIR/${EXP}_local_search"
    mkdir -p "$OUT"

    echo "$(date '+%T') [EVAL] Local Search: zero-shot search/open/finish diagnostic..."
    OUTPUT_DIR="$OUT" \
    LOCAL_SEARCH_MODEL="${LOCAL_SEARCH_MODEL:-${BROWSECOMP_MODEL:-}}" \
    CHECK_ONLY="${CHECK_ONLY:-0}" \
    bash "$WORKSPACE/scripts/run_local_search_smoke.sh"

    local SUMMARY="$OUT/local_search_summary.json"
    if [ -f "$SUMMARY" ]; then
        echo "$(date '+%T') [EVAL] Local Search results:"
        $PYTHON -c "
import json
with open('$SUMMARY') as f:
    data = json.load(f)
for key in ('records', 'correct', 'accuracy', 'finish_rate', 'opened_gold_doc_rate', 'avg_invalid_actions'):
    if key in data:
        print(f'  {key}: {data[key]}')
"
    fi
    echo "$(date '+%T') [EVAL] Local Search done."
}

# ── Search-R1 QA 评测：固定 wiki-18 语料 + 本地 /retrieve ──
run_search_r1() {
    local OUT="$EVAL_DIR/${EXP}_search_r1"
    mkdir -p "$OUT"

    echo "$(date '+%T') [EVAL] Search-R1 QA: local-retrieval NQ/HotpotQA benchmark..."
    OUTPUT_DIR="$OUT" \
    SEARCH_R1_EVAL_MODEL="${SEARCH_R1_EVAL_MODEL:-${MODEL_NAME:-}}" \
    CHECK_ONLY="${CHECK_ONLY:-0}" \
    bash "$WORKSPACE/scripts/eval_search_r1_qa.sh"

    local SUMMARY="$OUT/search_r1_summary.json"
    if [ -f "$SUMMARY" ]; then
        echo "$(date '+%T') [EVAL] Search-R1 QA results:"
        $PYTHON -c "
import json
with open('$SUMMARY') as f:
    data = json.load(f)
for key in ('records', 'official_em_score_rate', 'official_answer_rate', 'exact_match', 'exact_match_rate', 'contains_match_rate', 'relaxed_exact_match_rate', 'relaxed_contains_match_rate', 'finish_rate', 'avg_search_calls', 'avg_mixed_actions', 'avg_invalid_actions', 'error_count'):
    if key in data:
        print(f'  {key}: {data[key]}')
"
    fi
    echo "$(date '+%T') [EVAL] Search-R1 QA done."
}

# ── Search-R1 benchmark suite：按 NQ/HotpotQA/TriviaQA/PopQA/2Wiki/Musique/Bamboogle 分开跑 ──
run_search_r1_suite() {
    local OUT="$EVAL_DIR/${EXP}_search_r1_suite"
    mkdir -p "$OUT"

    echo "$(date '+%T') [EVAL] Search-R1 benchmark suite by data_source..."
    OUTPUT_ROOT="$OUT" \
    SEARCH_R1_EVAL_MODEL="${SEARCH_R1_EVAL_MODEL:-${MODEL_NAME:-}}" \
    CHECK_ONLY="${CHECK_ONLY:-0}" \
    bash "$WORKSPACE/scripts/eval_search_r1_benchmarks.sh"

    local SUMMARY="$OUT/summary.json"
    if [ -f "$SUMMARY" ]; then
        echo "$(date '+%T') [EVAL] Search-R1 benchmark suite summary:"
        $PYTHON -c "
import json
with open('$SUMMARY') as f:
    data = json.load(f)
for name, item in data.items():
    print(f'  {name}: records={item.get(\"records\")} official={item.get(\"official_em_score_rate\")} official_answer={item.get(\"official_answer_rate\")} contains={item.get(\"contains_match_rate\")} relaxed_contains={item.get(\"relaxed_contains_match_rate\")} finish={item.get(\"finish_rate\")} invalid={item.get(\"avg_invalid_actions\")} errors={item.get(\"error_count\")}')
"
    fi
    echo "$(date '+%T') [EVAL] Search-R1 benchmark suite done."
}

# ── 分发 ──
case $EVAL_TASK in
    math)       run_math ;;
    lcb)        run_lcb ;;
    browsecomp) run_browsecomp ;;
    local_search) run_local_search ;;
    search_r1)  run_search_r1 ;;
    search_r1_suite) run_search_r1_suite ;;
    benchmarks) run_lcb; echo ""; run_browsecomp ;;
    all)        run_math; echo ""; run_lcb; echo ""; run_browsecomp ;;
    *)          echo "Unknown: $EVAL_TASK (math/lcb/browsecomp/local_search/search_r1/search_r1_suite/benchmarks/all)"; exit 1 ;;
esac

echo "$(date '+%T') [EVAL] All done."
