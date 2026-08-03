#!/usr/bin/env bash
# DeepResearch experiment A: 4B Search-R1 with denser reward + more rollouts.
#
# Motivation (see PLAN_5W_2026_06.md §3): the 5/21 50-step 4B run sat at
# critic/score/mean ~= 0 because strict EM reward is too sparse for early
# learning. This wrapper:
#   - swaps in F1-weighted reward (deepresearch_qa_reward.py)
#   - bumps ROLLOUT_N 4 -> 16 (more variance => non-zero advantage)
#   - bumps temperature 0.9 -> 1.0 and MAX_ASSISTANT_TURNS 4 -> 8
#   - runs 100 steps so we can read a trend, not 3 like "short" mode
#
# Cluster submit (preferred):
#   bash /path/to/KTAscendRL/scripts/submit_deepresearch_4b_exp_a.sh
#
# Or locally on a workspace machine with 2+ NPU cards visible:
#   ASCEND_RT_VISIBLE_DEVICES=0,1 bash scripts/submit_deepresearch_4b_exp_a.sh

set -euo pipefail

WORKSPACE="${WORKSPACE:-/path/to/KTAscendRL}"

export TOTAL_TRAINING_STEPS="${TOTAL_TRAINING_STEPS:-100}"
export TEST_FREQ="${TEST_FREQ:-25}"
export SAVE_FREQ="${SAVE_FREQ:-25}"
export TOTAL_EPOCHS="${TOTAL_EPOCHS:-1}"

# Densify reward + more diverse rollouts.
export ROLLOUT_N="${ROLLOUT_N:-16}"
export TRAIN_TEMPERATURE="${TRAIN_TEMPERATURE:-1.0}"
export MAX_ASSISTANT_TURNS="${MAX_ASSISTANT_TURNS:-8}"
export MAX_USER_TURNS="${MAX_USER_TURNS:-8}"

# Sample budget — short mode caps at 64, we want at least 100 batches' worth.
export SMOKE_TRAIN_MAX_SAMPLES="${SMOKE_TRAIN_MAX_SAMPLES:-2000}"
export SMOKE_VAL_MAX_SAMPLES="${SMOKE_VAL_MAX_SAMPLES:-64}"

EXP_TAG="${EXP_TAG:-exp_a_f1_rn16}"
export EXPERIMENT_NAME="${EXPERIMENT_NAME:-search_r1_nq_hotpotqa_4b_${EXP_TAG}_$(date +%m%d_%H%M)}"

# F1-weighted custom reward.
export DR_REWARD_F1_WEIGHT="${DR_REWARD_F1_WEIGHT:-0.5}"
export DR_REWARD_FORMAT_BONUS="${DR_REWARD_FORMAT_BONUS:-0.0}"
REWARD_PATH="$WORKSPACE/scripts/deepresearch_qa_reward.py"

if [[ ! -f "$REWARD_PATH" ]]; then
    echo "ERROR: custom reward script missing at $REWARD_PATH" >&2
    exit 1
fi

echo "=========================================="
echo "  DeepResearch 4B exp A"
echo "  Steps:           $TOTAL_TRAINING_STEPS  (test/save every $TEST_FREQ)"
echo "  Rollout N:       $ROLLOUT_N"
echo "  Temperature:     $TRAIN_TEMPERATURE"
echo "  Max turns:       $MAX_ASSISTANT_TURNS"
echo "  Reward:          F1 (weight=$DR_REWARD_F1_WEIGHT, format_bonus=$DR_REWARD_FORMAT_BONUS)"
echo "  Experiment tag:  $EXP_TAG"
echo "=========================================="

# Run the standard 4B chain; append hydra overrides for the custom reward.
exec bash "$WORKSPACE/scripts/run_deepresearch_search_r1_4b_node.sh" \
    "custom_reward_function.path=$REWARD_PATH" \
    "custom_reward_function.name=compute_score" \
    "$@"
