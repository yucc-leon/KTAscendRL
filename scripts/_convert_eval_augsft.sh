#!/bin/bash
# One root pod: finalize the aug-continue-SFT iter27 ckpt -> HF (eos-patched) -> serve + LCB v6 eval.
# Compares against step200 baseline (v6=0.313), SAME eval config (max_tokens 30720, temp 0.7).
set -e
WS=/path/to/KTAscendRL
CKPT=$WS/checkpoints/cr8b-augsft-cont-step200-0617
HF=$WS/checkpoints/cr8b-augsft-step200-hf

# the SFT pod left latest_checkpointed_iteration.txt empty — point it at the final iter
echo 27 > "$CKPT/latest_checkpointed_iteration.txt"

# 1) mcore -> HF (+eos=151645 patch, +world-readable), as root subshell
LOAD="$CKPT" SAVE="$HF" bash "$WS/scripts/mcore2hf_sft_l1.sh"

# 2) serve + LCB v6 eval, matching the step200 baseline eval config
MODEL_PATH="$HF" MODEL_NAME="augsft-step200-v6" \
LCB_SUBSETS="official_v6_20250201_20250531" \
LCB_MAX_TOKENS=30720 LCB_TEMPERATURE=0.7 \
bash "$WS/scripts/submit_eval_lcb_one_ckpt.sh"
echo "CONVERT_EVAL_AUGSFT_DONE"
