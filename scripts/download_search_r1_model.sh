#!/usr/bin/env bash
# Download an official Search-R1 trained checkpoint from Hugging Face.
set -euo pipefail

SHAREDATA="${SHAREDATA:-/path/to/workspace}"
WORKSPACE="${WORKSPACE:-$SHAREDATA/workspace/KTAscendRL}"
CONDA_BASE="${CONDA_BASE:-$SHAREDATA/miniforge3}"
CONDA_ENV="${CONDA_ENV:-$CONDA_BASE/envs/verl-rl-train}"
PYTHON="${PYTHON:-$CONDA_ENV/bin/python}"

SEARCH_R1_MODEL_REPO="${SEARCH_R1_MODEL_REPO:-PeterJinGo/SearchR1-nq_hotpotqa_train-qwen2.5-3b-em-ppo-v0.3}"
SEARCH_R1_MODEL_DIR="${SEARCH_R1_MODEL_DIR:-$WORKSPACE/models/search_r1/${SEARCH_R1_MODEL_REPO##*/}}"
HF_ENDPOINT="${HF_ENDPOINT:-https://huggingface.co}"
HF_HOME="${HF_HOME:-$WORKSPACE/.cache/huggingface}"

mkdir -p "$SEARCH_R1_MODEL_DIR" "$HF_HOME"

echo "=========================================="
echo "  Search-R1 Model Download"
echo "  Python: $PYTHON"
echo "  Repo:   $SEARCH_R1_MODEL_REPO"
echo "  Target: $SEARCH_R1_MODEL_DIR"
echo "  HF:     $HF_ENDPOINT"
echo "=========================================="

export SEARCH_R1_MODEL_REPO SEARCH_R1_MODEL_DIR HF_ENDPOINT HF_HOME
"$PYTHON" - <<'PY'
import os
from huggingface_hub import snapshot_download

snapshot_download(
    repo_id=os.environ["SEARCH_R1_MODEL_REPO"],
    local_dir=os.environ["SEARCH_R1_MODEL_DIR"],
    local_dir_use_symlinks=False,
    resume_download=True,
)
print(os.environ["SEARCH_R1_MODEL_DIR"])
PY
