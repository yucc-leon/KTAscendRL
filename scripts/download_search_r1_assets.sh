#!/bin/bash
# Download upstream Search-R1 data and local wiki-18 retrieval assets.
set -euo pipefail

WORKSPACE="${WORKSPACE:-/path/to/KTAscendRL}"
CONDA_BASE="${CONDA_BASE:-/path/to/workspace/miniforge3}"
PYTHON="${PYTHON:-$CONDA_BASE/envs/verl-rl-train/bin/python}"

WIKI18_DIR="${WIKI18_DIR:-$WORKSPACE/data/search_r1/wiki18}"
DOWNLOAD_BM25="${DOWNLOAD_BM25:-1}"
DOWNLOAD_CORPUS="${DOWNLOAD_CORPUS:-1}"
DOWNLOAD_E5_HNSW="${DOWNLOAD_E5_HNSW:-0}"
HF_ENDPOINT="${HF_ENDPOINT:-}"

cd "$WORKSPACE"
mkdir -p "$WIKI18_DIR"
export PYTHONNOUSERSITE="${PYTHONNOUSERSITE:-1}"
if [ -n "$HF_ENDPOINT" ]; then
    export HF_ENDPOINT
fi

if [ "$DOWNLOAD_BM25" = "1" ]; then
    HF_REPO_ID="PeterJinGo/wiki-18-bm25-index" HF_LOCAL_DIR="$WIKI18_DIR" "$PYTHON" - <<'PY'
import os
from huggingface_hub import snapshot_download

snapshot_download(
    repo_id=os.environ["HF_REPO_ID"],
    repo_type="dataset",
    local_dir=os.environ["HF_LOCAL_DIR"],
)
PY
fi

if [ "$DOWNLOAD_CORPUS" = "1" ]; then
    HF_REPO_ID="PeterJinGo/wiki-18-corpus" HF_LOCAL_DIR="$WIKI18_DIR" "$PYTHON" - <<'PY'
import os
from huggingface_hub import snapshot_download

snapshot_download(
    repo_id=os.environ["HF_REPO_ID"],
    repo_type="dataset",
    local_dir=os.environ["HF_LOCAL_DIR"],
)
PY
fi

if [ "$DOWNLOAD_E5_HNSW" = "1" ]; then
    HF_REPO_ID="PeterJinGo/wiki-18-e5-index-HNSW64" HF_LOCAL_DIR="$WIKI18_DIR" "$PYTHON" - <<'PY'
import os
from huggingface_hub import snapshot_download

snapshot_download(
    repo_id=os.environ["HF_REPO_ID"],
    repo_type="dataset",
    local_dir=os.environ["HF_LOCAL_DIR"],
)
PY
    cat "$WIKI18_DIR"/part_* > "$WIKI18_DIR/e5_HNSW64.index"
fi

echo "Search-R1 assets:"
echo "  WIKI18_DIR=$WIKI18_DIR"
