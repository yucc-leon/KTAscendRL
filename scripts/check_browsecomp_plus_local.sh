#!/usr/bin/env bash
set -euo pipefail

WORKSPACE="${WORKSPACE:-/path/to/KTAscendRL}"
BCP_DIR="${BCP_DIR:-$WORKSPACE/external/BrowseComp-Plus}"

if [[ ! -d "$BCP_DIR" ]]; then
  echo "Missing BrowseComp-Plus checkout: $BCP_DIR" >&2
  exit 1
fi

cd "$BCP_DIR"

echo "[BrowseComp-Plus] checkout:"
git rev-parse HEAD

echo "[BrowseComp-Plus] data files:"
test -f data/browsecomp_plus_decrypted.jsonl
test -f topics-qrels/queries.tsv
test -d Tevatron/browsecomp-plus/data
test -d Tevatron/browsecomp-plus-corpus/data
test -d indexes

wc -l data/browsecomp_plus_decrypted.jsonl topics-qrels/queries.tsv
query_parquets=$(find Tevatron/browsecomp-plus/data -type f -name '*.parquet' | wc -l)
corpus_parquets=$(find Tevatron/browsecomp-plus-corpus/data -type f -name '*.parquet' | wc -l)
index_files=$(find indexes -maxdepth 2 -type f | wc -l)
echo "query_parquets=$query_parquets"
echo "corpus_parquets=$corpus_parquets"
echo "index_files=$index_files"
du -sh Tevatron/browsecomp-plus Tevatron/browsecomp-plus-corpus indexes data/browsecomp_plus_decrypted.jsonl

if [[ -x .venv/bin/python ]]; then
  .venv/bin/python - <<'PY'
from datasets import load_dataset
import glob

queries = load_dataset("parquet", data_files=sorted(glob.glob("Tevatron/browsecomp-plus/data/*.parquet")), split="train")
corpus = load_dataset("parquet", data_files=sorted(glob.glob("Tevatron/browsecomp-plus-corpus/data/*.parquet")), split="train")
print("queries", len(queries), queries.column_names)
print("corpus", len(corpus), corpus.column_names)
PY
else
  echo "Warning: .venv/bin/python is missing; skipping parquet load check" >&2
fi

echo "[BrowseComp-Plus] runtime deps:"
if command -v java >/dev/null 2>&1; then
  java -version 2>&1 | head -1
elif [[ -x "$BCP_DIR/.runtime/lib/jvm/bin/java" ]]; then
  "$BCP_DIR/.runtime/lib/jvm/bin/java" -version 2>&1 | head -1
else
  echo "java: missing; BM25/pyserini runtime still needs Java 21"
fi

if [[ -x .venv/bin/python ]]; then
  .venv/bin/python - <<'PY'
for module in ["datasets", "pyserini", "fastmcp", "transformers", "faiss", "qwen_agent", "openai"]:
    try:
        mod = __import__(module)
        print(module, getattr(mod, "__version__", "ok"))
    except Exception as exc:
        print(module, "missing", type(exc).__name__)
PY
fi

echo "[BrowseComp-Plus] BM25 smoke:"
if [[ -x "$WORKSPACE/scripts/smoke_browsecomp_plus_bm25.sh" ]]; then
  "$WORKSPACE/scripts/smoke_browsecomp_plus_bm25.sh" || true
else
  echo "smoke script missing"
fi

echo "[BrowseComp-Plus] OpenResearcher symlinks:"
ls -l "$WORKSPACE/external/OpenResearcher/Tevatron" 2>/dev/null || true
