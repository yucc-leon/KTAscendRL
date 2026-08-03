#!/usr/bin/env bash
set -euo pipefail

# Run the internal short-output code-eval panel against an already running
# OpenAI-compatible chat endpoint.
#
# Required:
#   MODEL_NAME=<served-model-name>
#
# Common optional variables:
#   OPENAI_BASE_URL=http://127.0.0.1:30201/v1
#   OPENAI_API_KEY=EMPTY
#   RUN_NAME=<stable-name-for-output-dir>
#   V1_BUDGETS="512 1024 2048"
#   HARD_BUDGETS="2048"
#   WORKERS=4
#   DISABLE_THINKING=0

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT_DIR}"

MODEL_NAME="${MODEL_NAME:-${OPENAI_MODEL:-}}"
if [[ -z "${MODEL_NAME}" ]]; then
  echo "Set MODEL_NAME or OPENAI_MODEL to the served model name." >&2
  exit 2
fi

OPENAI_BASE_URL="${OPENAI_BASE_URL:-http://127.0.0.1:8000/v1}"
OPENAI_API_KEY="${OPENAI_API_KEY:-EMPTY}"
RUN_NAME="${RUN_NAME:-${MODEL_NAME}}"
RUN_NAME="$(printf '%s' "${RUN_NAME}" | tr '/:@ ' '____' | tr -cd 'A-Za-z0-9._-')"
if [[ -z "${RUN_NAME}" ]]; then
  RUN_NAME="model"
fi

OUTPUT_ROOT="${OUTPUT_ROOT:-outputs/internal_code_eval_panel}"
PANEL_DIR="${PANEL_DIR:-${OUTPUT_ROOT}/${RUN_NAME}}"
V1_DIR="${V1_DIR:-data/internal_budget_code_eval_v1}"
HARD_DIR="${HARD_DIR:-data/internal_budget_code_eval_hard_v1}"
V1_BUDGETS="${V1_BUDGETS:-512 1024 2048}"
HARD_BUDGETS="${HARD_BUDGETS:-2048}"
WORKERS="${WORKERS:-4}"
TIMEOUT="${TIMEOUT:-180}"
TEMPERATURE="${TEMPERATURE:-0.0}"
DISABLE_THINKING="${DISABLE_THINKING:-0}"
QWEN3_NO_THINK="${QWEN3_NO_THINK:-0}"
RESUME="${RESUME:-1}"

python scripts/build_budget_code_eval_v1.py --output-dir "${V1_DIR}"
python scripts/build_budget_code_eval_hard_v1.py --output-dir "${HARD_DIR}"

runner_flags=(
  --base-url "${OPENAI_BASE_URL}"
  --api-key "${OPENAI_API_KEY}"
  --model "${MODEL_NAME}"
  --temperature "${TEMPERATURE}"
  --timeout "${TIMEOUT}"
  --workers "${WORKERS}"
)
if [[ "${RESUME}" == "1" ]]; then
  runner_flags+=(--resume)
fi
if [[ "${DISABLE_THINKING}" == "1" ]]; then
  runner_flags+=(--disable-thinking)
fi
if [[ "${QWEN3_NO_THINK}" == "1" ]]; then
  runner_flags+=(--qwen3-no-think)
fi

run_split() {
  local split_name="$1"
  local dataset="$2"
  local budgets="$3"
  local split_dir="${PANEL_DIR}/${split_name}"
  mkdir -p "${split_dir}"

  for budget in ${budgets}; do
    local pred="${split_dir}/budget${budget}.predictions.jsonl"
    local score="${split_dir}/budget${budget}.scores.jsonl"
    local summary="${split_dir}/budget${budget}.summary.json"
    echo "[panel] ${RUN_NAME} ${split_name} budget=${budget}"
    python scripts/run_budget_code_eval.py \
      --dataset "${dataset}" \
      --output "${pred}" \
      --max-tokens "${budget}" \
      "${runner_flags[@]}"
    python scripts/score_budget_code_eval.py \
      --dataset "${dataset}" \
      --predictions "${pred}" \
      --output "${score}" \
      --summary "${summary}" \
      >/dev/null
  done
}

run_split "v1" "${V1_DIR}/samples.jsonl" "${V1_BUDGETS}"
run_split "hard_v1" "${HARD_DIR}/samples.jsonl" "${HARD_BUDGETS}"

cat >"${PANEL_DIR}/run_config.json" <<EOF
{
  "run_name": "${RUN_NAME}",
  "model_name": "${MODEL_NAME}",
  "openai_base_url": "${OPENAI_BASE_URL}",
  "v1_budgets": "${V1_BUDGETS}",
  "hard_budgets": "${HARD_BUDGETS}",
  "workers": ${WORKERS},
  "timeout": ${TIMEOUT},
  "temperature": ${TEMPERATURE},
  "disable_thinking": ${DISABLE_THINKING},
  "qwen3_no_think": ${QWEN3_NO_THINK}
}
EOF

python scripts/summarize_internal_code_eval_panel.py \
  --run "${RUN_NAME}=${PANEL_DIR}" \
  --output-json "${PANEL_DIR}/panel_summary.json" \
  --output-md "${PANEL_DIR}/panel_summary.md"

echo "[panel] wrote ${PANEL_DIR}/panel_summary.md"
