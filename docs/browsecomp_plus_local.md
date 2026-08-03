# BrowseComp-Plus Local Setup

BrowseComp-Plus is the preferred reproducibility-focused deep-research benchmark for this repo because it uses a fixed local corpus and local retriever indexes instead of live web search.

## Local Artifacts

The official implementation is checked out under:

```bash
external/BrowseComp-Plus
```

Current local checkout:

```bash
56534c8453a9efe37862f0173cf221974a99a49c
```

The setup script downloads:

- obfuscated query parquet files into `external/BrowseComp-Plus/Tevatron/browsecomp-plus`
- decrypted local JSONL into `external/BrowseComp-Plus/data/browsecomp_plus_decrypted.jsonl`
- query TSV into `external/BrowseComp-Plus/topics-qrels/queries.tsv`
- fixed corpus parquet files into `external/BrowseComp-Plus/Tevatron/browsecomp-plus-corpus`
- official BM25 and Qwen3-Embedding indexes into `external/BrowseComp-Plus/indexes`

It also creates OpenResearcher-compatible symlinks under:

```bash
external/OpenResearcher/Tevatron
```

## Setup And Check

Use the official Hugging Face endpoint unless there is a known-good mirror. The local mirror may not return the file metadata required by the newer `hf` client.

```bash
HF_ENDPOINT=https://huggingface.co DOWNLOAD_INDEXES=all \
  bash scripts/setup_browsecomp_plus_local.sh
```

To recreate the local BM25 smoke runtime too:

```bash
HF_ENDPOINT=https://huggingface.co DOWNLOAD_INDEXES=all INSTALL_BM25_RUNTIME=1 \
  bash scripts/setup_browsecomp_plus_local.sh
```

Verify local files without printing benchmark questions or answers:

```bash
bash scripts/check_browsecomp_plus_local.sh
```

Expected current counts:

- 830 BrowseComp-Plus queries
- 100195 corpus documents
- 7 corpus parquet shards
- 29 index files when all indexes are downloaded

## Retrieval-Only Calibration

Run retrieval-only before interpreting agent scores. This keeps model behavior and judge behavior out of the loop and
checks whether the retriever can find the evidence/gold documents at all.

Qwen3-Embedding-0.6B dense retrieval, fixed 50-query seed:

```bash
HF_ENDPOINT=https://huggingface.co \
PYTHONPATH=/path/to/workspace/envs/sglang_npu2/lib/python3.11/site-packages \
external/BrowseComp-Plus/.venv/bin/python scripts/eval_browsecomp_plus_retrieval.py \
  --retriever dense \
  --bcp-dir external/BrowseComp-Plus \
  --output-dir eval_results/browsecomp_plus_retrieval_qwen3emb06_50_$(date +%Y%m%d)_top1000 \
  --limit 50 \
  --seed 20260527 \
  --depth 1000 \
  --dense-index-glob 'external/BrowseComp-Plus/indexes/qwen3-embedding-0.6b/corpus.shard*.pkl' \
  --dense-model-name Qwen/Qwen3-Embedding-0.6B \
  --normalize \
  --normalize-corpus \
  --batch-size 4 \
  --search-batch-size 4 \
  --torch-dtype float32 \
  --device cpu
```

The first validated 50-query result is:

- output: `eval_results/browsecomp_plus_retrieval_qwen3emb06_50_20260528_top1000`
- evidence: recall@5 `0.0983`, recall@100 `0.3115`, recall@1000 `0.6349`, nDCG@10 `0.1199`
- gold: recall@5 `0.1224`, recall@100 `0.3611`, recall@1000 `0.6507`, nDCG@10 `0.1150`

On this ARM machine, Pyserini's bundled `trec_eval` binary is unavailable for `linux-aarch64`; the local script falls
back to an in-Python implementation of recall@5/100/1000 and nDCG@10.

## Agent Runner

The lightweight local agent runner supports both BM25 and dense retrieval. Dense mode uses the same local Qwen3-Embedding
index and can be selected through the wrapper:

```bash
BROWSECOMP_PLUS_RETRIEVER=dense \
BROWSECOMP_PLUS_DENSE_MODEL=Qwen/Qwen3-Embedding-0.6B \
BROWSECOMP_PLUS_DENSE_NORMALIZE=1 \
BROWSECOMP_PLUS_DENSE_NORMALIZE_CORPUS=1 \
BROWSECOMP_PLUS_DENSE_LOCAL_FILES_ONLY=1 \
bash scripts/run_browsecomp_plus_local_smoke.sh
```

## Runtime Gap

The data and indexes are local now. BM25 index loading has been smoke-tested with local Java 21 plus Pyserini:

```bash
bash scripts/smoke_browsecomp_plus_bm25.sh
```

Running the full official agent service still needs the heavier runtime environment:

- `fastmcp`, `qwen-agent`, and model/client dependencies for the MCP/Qwen clients
- Qwen3-32B judge if using the official `scripts_evaluation/evaluate_run.py`

BM25 index loading has to keep `-Dorg.apache.lucene.store.MMapDirectory.enableMemorySegments=false`. Removing it
reproduced a Lucene/JDK crash on this ARM runtime. Adding `-Xint` avoids the crash but makes deeper BM25 retrieval slow,
so use dense retrieval for score calibration unless BM25 is specifically being diagnosed.
