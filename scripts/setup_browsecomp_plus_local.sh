#!/usr/bin/env bash
set -euo pipefail

WORKSPACE="${WORKSPACE:-/path/to/KTAscendRL}"
BCP_DIR="${BCP_DIR:-$WORKSPACE/external/BrowseComp-Plus}"
HF_ENDPOINT="${HF_ENDPOINT:-https://huggingface.co}"
DOWNLOAD_INDEXES="${DOWNLOAD_INDEXES:-all}"
PYTHON_BIN="${PYTHON_BIN:-python}"
INSTALL_BM25_RUNTIME="${INSTALL_BM25_RUNTIME:-0}"
MAMBA_BIN="${MAMBA_BIN:-/path/to/workspace/miniforge3/bin/mamba}"

repo_url="https://github.com/texttron/BrowseComp-Plus.git"

echo "[BrowseComp-Plus] workspace: $WORKSPACE"
echo "[BrowseComp-Plus] directory: $BCP_DIR"
echo "[BrowseComp-Plus] HF_ENDPOINT: $HF_ENDPOINT"
echo "[BrowseComp-Plus] DOWNLOAD_INDEXES: $DOWNLOAD_INDEXES"
echo "[BrowseComp-Plus] INSTALL_BM25_RUNTIME: $INSTALL_BM25_RUNTIME"

mkdir -p "$WORKSPACE/external"
if [[ ! -d "$BCP_DIR/.git" ]]; then
  git clone "$repo_url" "$BCP_DIR"
fi

cd "$BCP_DIR"

if [[ ! -d .venv ]]; then
  "$PYTHON_BIN" -m venv .venv
fi

source .venv/bin/activate
python -m pip install -U pip
python -m pip install "datasets>=4.0.0" "huggingface_hub>=1.0.0"

export HF_ENDPOINT

mkdir -p Tevatron/browsecomp-plus Tevatron/browsecomp-plus-corpus indexes

hf download Tevatron/browsecomp-plus \
  --repo-type dataset \
  --local-dir Tevatron/browsecomp-plus

python scripts_build_index/decrypt_dataset.py \
  --output data/browsecomp_plus_decrypted.jsonl \
  --generate-tsv topics-qrels/queries.tsv

hf download Tevatron/browsecomp-plus-corpus \
  --repo-type dataset \
  --local-dir Tevatron/browsecomp-plus-corpus

case "$DOWNLOAD_INDEXES" in
  all)
    hf download Tevatron/browsecomp-plus-indexes \
      --repo-type dataset \
      --local-dir indexes
    ;;
  bm25)
    hf download Tevatron/browsecomp-plus-indexes \
      --repo-type dataset \
      --include "bm25/*" \
      --local-dir indexes
    ;;
  qwen3-embedding-0.6b|qwen3-embedding-4b|qwen3-embedding-8b)
    hf download Tevatron/browsecomp-plus-indexes \
      --repo-type dataset \
      --include "$DOWNLOAD_INDEXES/*" \
      --local-dir indexes
    ;;
  none)
    echo "[BrowseComp-Plus] skipping index download"
    ;;
  *)
    echo "Unsupported DOWNLOAD_INDEXES=$DOWNLOAD_INDEXES" >&2
    exit 2
    ;;
esac

if [[ "$INSTALL_BM25_RUNTIME" == "1" ]]; then
  if [[ ! -x "$MAMBA_BIN" ]]; then
    echo "Missing mamba binary: $MAMBA_BIN" >&2
    exit 1
  fi

  if [[ ! -x .runtime/lib/jvm/bin/java ]]; then
    "$MAMBA_BIN" create -y -p "$BCP_DIR/.runtime" python=3.10 openjdk=21 pip -c conda-forge
  fi

  python -m pip install --no-deps pyjnius==1.7.0 pyserini==1.2.0
  python -m pip install scipy scikit-learn onnxruntime sentencepiece tiktoken pillow flask fastapi uvicorn openai Cython
fi

mkdir -p "$WORKSPACE/external/OpenResearcher/Tevatron"
ln -sfn ../../BrowseComp-Plus/Tevatron/browsecomp-plus \
  "$WORKSPACE/external/OpenResearcher/Tevatron/browsecomp-plus"
ln -sfn ../../BrowseComp-Plus/Tevatron/browsecomp-plus-corpus \
  "$WORKSPACE/external/OpenResearcher/Tevatron/browsecomp-plus-corpus"
ln -sfn ../../BrowseComp-Plus/indexes \
  "$WORKSPACE/external/OpenResearcher/Tevatron/browsecomp-plus-indexes"

echo "[BrowseComp-Plus] local files:"
wc -l data/browsecomp_plus_decrypted.jsonl topics-qrels/queries.tsv
du -sh Tevatron/browsecomp-plus Tevatron/browsecomp-plus-corpus indexes \
  data/browsecomp_plus_decrypted.jsonl topics-qrels/queries.tsv

echo "[BrowseComp-Plus] done"
