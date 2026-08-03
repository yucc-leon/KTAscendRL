#!/bin/bash
# Launch Search-R1's local wiki-18 retriever behind the /retrieve API.
set -euo pipefail

WORKSPACE="${WORKSPACE:-/path/to/KTAscendRL}"
VERL_DIR="${VERL_DIR:-$WORKSPACE/verl}"
CONDA_BASE="${CONDA_BASE:-/path/to/workspace/miniforge3}"
RETRIEVER_ENV="${RETRIEVER_ENV:-search-r1-retriever}"
PYTHON="${PYTHON:-$CONDA_BASE/envs/$RETRIEVER_ENV/bin/python}"
JAVA_HOME="${JAVA_HOME:-$CONDA_BASE/envs/$RETRIEVER_ENV}"
JVM_PATH="${JVM_PATH:-$JAVA_HOME/lib/jvm/lib/server/libjvm.so}"
export JAVA_HOME
export JVM_PATH
export PATH="$JAVA_HOME/bin:$PATH"
export LD_LIBRARY_PATH="$JAVA_HOME/lib:${LD_LIBRARY_PATH:-}"

RETRIEVER_NAME="${RETRIEVER_NAME:-bm25}"
SEARCH_R1_INDEX_PATH="${SEARCH_R1_INDEX_PATH:-$WORKSPACE/data/search_r1/wiki18/bm25}"
SEARCH_R1_CORPUS_PATH="${SEARCH_R1_CORPUS_PATH:-$WORKSPACE/data/search_r1/wiki18/wiki-18.jsonl}"
if [ ! -f "$SEARCH_R1_CORPUS_PATH" ] && [ -f "${SEARCH_R1_CORPUS_PATH}.gz" ]; then
    SEARCH_R1_CORPUS_PATH="${SEARCH_R1_CORPUS_PATH}.gz"
fi
SEARCH_R1_RETRIEVER_MODEL="${SEARCH_R1_RETRIEVER_MODEL:-intfloat/e5-base-v2}"
SEARCH_R1_FAISS_GPU="${SEARCH_R1_FAISS_GPU:-0}"
RETRIEVER_TOPK="${RETRIEVER_TOPK:-3}"
RETRIEVER_PORT="${RETRIEVER_PORT:-8000}"
HF_HOME="${HF_HOME:-$WORKSPACE/data/search_r1/hf_cache}"
HF_DATASETS_CACHE="${HF_DATASETS_CACHE:-$HF_HOME/datasets}"
export HF_HOME
export HF_DATASETS_CACHE
mkdir -p "$HF_DATASETS_CACHE"

if [ ! -f "$VERL_DIR/examples/sglang_multiturn/search_r1_like/local_dense_retriever/retrieval_server.py" ]; then
    echo "ERROR: official verl Search-R1-like retriever not found under $VERL_DIR" >&2
    exit 2
fi
if [ ! -e "$SEARCH_R1_INDEX_PATH" ]; then
    echo "ERROR: retriever index not found: $SEARCH_R1_INDEX_PATH" >&2
    echo "For BM25, download PeterJinGo/wiki-18-bm25-index into data/search_r1/wiki18." >&2
    echo "For e5, prepare e5_HNSW64.index or e5_Flat.index and set SEARCH_R1_INDEX_PATH." >&2
    exit 2
fi
if [ "$RETRIEVER_NAME" != "bm25" ] && [ ! -f "$SEARCH_R1_CORPUS_PATH" ]; then
    echo "ERROR: dense retriever requires corpus file: $SEARCH_R1_CORPUS_PATH" >&2
    exit 2
fi

args=(
    "$VERL_DIR/examples/sglang_multiturn/search_r1_like/local_dense_retriever/retrieval_server.py"
    --index_path "$SEARCH_R1_INDEX_PATH"
    --corpus_path "$SEARCH_R1_CORPUS_PATH"
    --topk "$RETRIEVER_TOPK"
    --retriever_name "$RETRIEVER_NAME"
    --retriever_model "$SEARCH_R1_RETRIEVER_MODEL"
)
if [ "$SEARCH_R1_FAISS_GPU" = "1" ]; then
    args+=(--faiss_gpu)
fi

cd "$VERL_DIR"
echo "Starting official verl Search-R1-like retriever on :$RETRIEVER_PORT"
echo "  RETRIEVER_NAME=$RETRIEVER_NAME"
echo "  SEARCH_R1_INDEX_PATH=$SEARCH_R1_INDEX_PATH"
echo "  SEARCH_R1_CORPUS_PATH=$SEARCH_R1_CORPUS_PATH"
echo "Note: upstream retrieval_server.py listens on port 8000."
if [ "$RETRIEVER_PORT" != "8000" ]; then
    echo "ERROR: upstream Search-R1 retrieval_server.py currently hard-codes port 8000; use RETRIEVER_PORT=8000." >&2
    exit 2
fi

exec "$PYTHON" "${args[@]}"
