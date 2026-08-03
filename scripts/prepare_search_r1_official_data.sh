#!/bin/bash
# Thin wrapper around verl's official Search-R1-like data preprocessor.
set -euo pipefail

WORKSPACE="${WORKSPACE:-/path/to/KTAscendRL}"
CONDA_BASE="${CONDA_BASE:-/path/to/workspace/miniforge3}"
PYTHON="${PYTHON:-$CONDA_BASE/envs/verl-rl-train/bin/python}"

HF_REPO_ID="${HF_REPO_ID:-PeterJinGo/nq_hotpotqa_train}"
OUTPUT_DIR="${OUTPUT_DIR:-$WORKSPACE/data/search_r1/searchR1_processed_direct}"
HDFS_DIR="${HDFS_DIR:-}"
HF_ENDPOINT="${HF_ENDPOINT:-}"

cd "$WORKSPACE/verl"
export PYTHONNOUSERSITE="${PYTHONNOUSERSITE:-1}"
export TORCH_DEVICE_BACKEND_AUTOLOAD="${TORCH_DEVICE_BACKEND_AUTOLOAD:-0}"
export LD_LIBRARY_PATH="$CONDA_BASE/envs/verl-rl-train/lib:${LD_LIBRARY_PATH:-}"
if [ -n "$HF_ENDPOINT" ]; then
    export HF_ENDPOINT
fi

args=(--hf_repo_id "$HF_REPO_ID" --local_dir "$OUTPUT_DIR")
if [ -n "$HDFS_DIR" ]; then
    args+=(--hdfs_dir "$HDFS_DIR")
fi

"$PYTHON" examples/data_preprocess/preprocess_search_r1_dataset.py "${args[@]}"
