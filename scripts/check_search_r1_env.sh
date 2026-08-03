#!/bin/bash
# Check dependencies and assets for the Search-R1 local baseline.
set -euo pipefail

WORKSPACE="${WORKSPACE:-/path/to/KTAscendRL}"
CONDA_BASE="${CONDA_BASE:-/path/to/workspace/miniforge3}"
TRAIN_PYTHON="${TRAIN_PYTHON:-$CONDA_BASE/envs/verl-rl-train/bin/python}"
RETRIEVER_ENV="${RETRIEVER_ENV:-search-r1-retriever}"
RETRIEVER_PYTHON="${RETRIEVER_PYTHON:-$CONDA_BASE/envs/$RETRIEVER_ENV/bin/python}"
JAVA_HOME="${JAVA_HOME:-$CONDA_BASE/envs/$RETRIEVER_ENV}"
JVM_PATH="${JVM_PATH:-$JAVA_HOME/lib/jvm/lib/server/libjvm.so}"

TOOL_DATA_DIR="${TOOL_DATA_DIR:-$WORKSPACE/data/search_r1/searchR1_processed_direct}"
WIKI18_DIR="${WIKI18_DIR:-$WORKSPACE/data/search_r1/wiki18}"
RETRIEVER_NAME="${RETRIEVER_NAME:-bm25}"
RETRIEVER_SERVER="${RETRIEVER_SERVER:-$WORKSPACE/verl/examples/sglang_multiturn/search_r1_like/local_dense_retriever/retrieval_server.py}"

export PYTHONNOUSERSITE="${PYTHONNOUSERSITE:-1}"
export JAVA_HOME
export JVM_PATH
export PATH="$JAVA_HOME/bin:$PATH"
export LD_LIBRARY_PATH="$JAVA_HOME/lib:${LD_LIBRARY_PATH:-}"
export RETRIEVER_SERVER

"$TRAIN_PYTHON" - <<'PY'
import importlib.util
import sys

required = ["pandas", "huggingface_hub"]
missing = [name for name in required if importlib.util.find_spec(name) is None]
if missing:
    print("ERROR: missing Python packages:", ", ".join(missing), file=sys.stderr)
    raise SystemExit(1)
print("Python base deps: OK")
PY

if [ "$RETRIEVER_NAME" = "bm25" ]; then
    if [ ! -x "$RETRIEVER_PYTHON" ]; then
        echo "ERROR: retriever python not found: $RETRIEVER_PYTHON" >&2
        exit 1
    fi
    if ! command -v java >/dev/null 2>&1; then
        echo "ERROR: java not found; run scripts/setup_search_r1_retriever_env.sh" >&2
        exit 1
    fi
    if [ ! -f "$JVM_PATH" ]; then
        echo "ERROR: libjvm.so not found at JVM_PATH=$JVM_PATH" >&2
        exit 1
    fi
    "$RETRIEVER_PYTHON" - <<'PY'
import importlib.util
import os
import sys

missing = [name for name in ["pyserini", "fastapi", "uvicorn", "datasets"] if importlib.util.find_spec(name) is None]
if missing:
    print("ERROR: missing BM25 retriever packages:", ", ".join(missing), file=sys.stderr)
    raise SystemExit(1)
server_path = os.environ["RETRIEVER_SERVER"]
spec = importlib.util.spec_from_file_location("search_r1_retrieval_server_check", server_path)
server = importlib.util.module_from_spec(spec)
spec.loader.exec_module(server)
server.load_pyserini_lucene_searcher()
print("BM25 deps: OK")
PY
elif [ "$RETRIEVER_NAME" = "e5" ]; then
    if [ ! -x "$RETRIEVER_PYTHON" ]; then
        echo "ERROR: retriever python not found: $RETRIEVER_PYTHON" >&2
        exit 1
    fi
    "$RETRIEVER_PYTHON" - <<'PY'
import importlib.util
import sys

missing = [name for name in ["faiss", "transformers", "torch"] if importlib.util.find_spec(name) is None]
if missing:
    print("ERROR: missing dense retriever packages:", ", ".join(missing), file=sys.stderr)
    raise SystemExit(1)
print("Dense retriever deps: OK")
PY
else
    echo "ERROR: unknown RETRIEVER_NAME=$RETRIEVER_NAME" >&2
    exit 2
fi

for path in "$TOOL_DATA_DIR/train.parquet" "$TOOL_DATA_DIR/test.parquet"; do
    if [ -f "$path" ]; then
        echo "Found $path"
    else
        echo "Missing $path"
    fi
done

if [ "$RETRIEVER_NAME" = "bm25" ]; then
    if [ -d "$WIKI18_DIR/bm25" ]; then
        echo "Found BM25 index: $WIKI18_DIR/bm25"
    else
        echo "Missing BM25 index: $WIKI18_DIR/bm25"
    fi
    if [ -f "$WIKI18_DIR/wiki-18.jsonl" ]; then
        echo "Found corpus: $WIKI18_DIR/wiki-18.jsonl"
    elif [ -f "$WIKI18_DIR/wiki-18.jsonl.gz" ]; then
        echo "Found compressed corpus: $WIKI18_DIR/wiki-18.jsonl.gz"
    else
        echo "Missing corpus: $WIKI18_DIR/wiki-18.jsonl(.gz)"
    fi
else
    if [ -f "$WIKI18_DIR/e5_HNSW64.index" ] || [ -f "$WIKI18_DIR/e5_Flat.index" ]; then
        echo "Found e5 index under $WIKI18_DIR"
    else
        echo "Missing e5 index under $WIKI18_DIR"
    fi
fi
