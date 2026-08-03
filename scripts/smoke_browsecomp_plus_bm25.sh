#!/usr/bin/env bash
set -euo pipefail

WORKSPACE="${WORKSPACE:-/path/to/KTAscendRL}"
BCP_DIR="${BCP_DIR:-$WORKSPACE/external/BrowseComp-Plus}"
PYTHON_BIN="${PYTHON_BIN:-$BCP_DIR/.venv/bin/python}"
JAVA_HOME="${JAVA_HOME:-$BCP_DIR/.runtime/lib/jvm}"
TORCH_SITE_PACKAGES="${TORCH_SITE_PACKAGES:-/path/to/workspace/envs/sglang_npu2/lib/python3.11/site-packages}"

cd "$BCP_DIR"

if [[ ! -x "$PYTHON_BIN" ]]; then
  echo "Missing Python runtime: $PYTHON_BIN" >&2
  exit 1
fi

if [[ ! -x "$JAVA_HOME/bin/java" || ! -x "$JAVA_HOME/bin/javac" ]]; then
  echo "Missing Java runtime under JAVA_HOME=$JAVA_HOME" >&2
  exit 1
fi

export JAVA_HOME
export PATH="$JAVA_HOME/bin:$PATH"
export PYTHONPATH="$TORCH_SITE_PACKAGES${PYTHONPATH:+:$PYTHONPATH}"
export JAVA_TOOL_OPTIONS="${JAVA_TOOL_OPTIONS:-} -Dorg.apache.lucene.store.MMapDirectory.enableMemorySegments=false -Xint"

"$PYTHON_BIN" - <<'PY'
from pyserini.search.lucene import LuceneSearcher

searcher = LuceneSearcher("indexes/bm25")
hits = searcher.search("test query", 1)
print("bm25_index_loaded=True")
print(f"hit_count={len(hits)}")
print(f"hit_has_docid={bool(hits and hits[0].docid)}")
print(f"hit_has_score={bool(hits and hits[0].score is not None)}")
PY
