#!/bin/bash
# Convenience wrapper for Deep Research GRPO training on Qwen3-4B-Instruct-2507.
set -euo pipefail

WORKSPACE="${WORKSPACE:-/path/to/KTAscendRL}"
export MODEL_SIZE=4b

exec bash "$WORKSPACE/scripts/submit_deepresearch_search_train.sh" "$@"
