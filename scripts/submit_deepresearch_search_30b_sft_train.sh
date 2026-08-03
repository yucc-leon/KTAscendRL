#!/bin/bash
# Convenience wrapper for Deep Research GRPO training from the 30B SFT checkpoint.
set -euo pipefail

WORKSPACE="${WORKSPACE:-/path/to/KTAscendRL}"
export MODEL_SIZE=30b_sft

exec bash "$WORKSPACE/scripts/submit_deepresearch_search_train.sh" "$@"
