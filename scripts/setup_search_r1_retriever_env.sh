#!/bin/bash
# Create a separate Python environment for the Search-R1 local retriever.
set -euo pipefail

CONDA_BASE="${CONDA_BASE:-/path/to/workspace/miniforge3}"
RETRIEVER_ENV="${RETRIEVER_ENV:-search-r1-retriever}"
PYSERINI_VERSION="${PYSERINI_VERSION:-0.22.1}"
PYTHON_BIN="$CONDA_BASE/envs/$RETRIEVER_ENV/bin/python"

if [ ! -x "$CONDA_BASE/bin/conda" ]; then
    echo "ERROR: conda not found at $CONDA_BASE/bin/conda" >&2
    exit 2
fi

if [ ! -x "$PYTHON_BIN" ]; then
    "$CONDA_BASE/bin/conda" create -y -n "$RETRIEVER_ENV" python=3.10
fi

"$CONDA_BASE/bin/conda" install -y -n "$RETRIEVER_ENV" openjdk=17 faiss-cpu
export JAVA_HOME="$CONDA_BASE/envs/$RETRIEVER_ENV"
export JVM_PATH="$JAVA_HOME/lib/jvm/lib/server/libjvm.so"
export PATH="$JAVA_HOME/bin:$PATH"
export LD_LIBRARY_PATH="$JAVA_HOME/lib:${LD_LIBRARY_PATH:-}"

"$PYTHON_BIN" -m pip install -U pip
"$PYTHON_BIN" -m pip install \
    fastapi \
    uvicorn \
    datasets \
    huggingface_hub \
    numpy \
    pandas \
    pyjnius \
    pyyaml \
    requests \
    scikit-learn \
    scipy \
    tqdm
"$PYTHON_BIN" -m pip install --no-deps "pyserini==$PYSERINI_VERSION"

"$JAVA_HOME/bin/java" -version
if [ ! -f "$JVM_PATH" ]; then
    echo "ERROR: libjvm.so not found at $JVM_PATH" >&2
    exit 1
fi
echo "Search-R1 retriever env ready: $PYTHON_BIN"
