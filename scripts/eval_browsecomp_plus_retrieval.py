#!/usr/bin/env python3
"""Evaluate BrowseComp-Plus retrieval-only metrics.

This script keeps the agent and judge out of the loop. It writes a TREC run for
either the official BM25 index or the official Qwen3-Embedding FAISS shards, then
calls Pyserini's trec_eval wrapper against subsetted BrowseComp-Plus qrels.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import pickle
import random
import re
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np


TASK_PREFIX = "Instruct: Given a web search query, retrieve relevant passages that answer the query\nQuery:"


@dataclass(frozen=True)
class Query:
    qid: str
    text: str


def load_queries(path: Path) -> list[Query]:
    rows: list[Query] = []
    with path.open(newline="", encoding="utf-8") as f:
        reader = csv.reader(f, delimiter="\t")
        for row in reader:
            if len(row) >= 2:
                rows.append(Query(row[0].strip(), row[1].strip()))
    return rows


def select_queries(queries: list[Query], limit: int | None, seed: int, offset: int) -> list[Query]:
    selected = queries[:]
    if seed >= 0:
        random.Random(seed).shuffle(selected)
    if limit is None or limit <= 0:
        return selected[offset:]
    return selected[offset : offset + limit]


def write_subset_qrels(source: Path, dest: Path, qids: set[str]) -> int:
    kept = 0
    with source.open("r", encoding="utf-8") as src, dest.open("w", encoding="utf-8") as out:
        for line in src:
            if not line.strip():
                continue
            parts = line.split()
            if parts and parts[0] in qids:
                out.write(line)
                kept += 1
    return kept


def run_bm25(queries: list[Query], index_path: Path, depth: int, output_trec: Path) -> None:
    from pyserini.search.lucene import LuceneSearcher

    searcher = LuceneSearcher(str(index_path))
    with output_trec.open("w", encoding="utf-8") as out:
        for query in queries:
            hits = searcher.search(query.text, depth)
            for rank, hit in enumerate(hits, start=1):
                out.write(f"{query.qid} Q0 {hit.docid} {rank} {float(hit.score):.8f} bm25\n")


def load_dense_index(index_glob: str) -> tuple[np.ndarray, list[str]]:
    import glob

    reps_list: list[np.ndarray] = []
    lookup: list[str] = []
    paths = sorted(glob.glob(index_glob))
    if not paths:
        raise FileNotFoundError(f"No dense index shards matched: {index_glob}")
    for path in paths:
        with open(path, "rb") as f:
            reps, shard_lookup = pickle.load(f)
        reps_list.append(np.asarray(reps, dtype=np.float32))
        lookup.extend(str(x) for x in shard_lookup)
    return np.concatenate(reps_list, axis=0), lookup


def last_token_pool(last_hidden_states: Any, attention_mask: Any) -> Any:
    left_padding = bool((attention_mask[:, -1].sum() == attention_mask.shape[0]).item())
    if left_padding:
        return last_hidden_states[:, -1]
    sequence_lengths = attention_mask.sum(dim=1) - 1
    batch_size = last_hidden_states.shape[0]
    return last_hidden_states[range(batch_size), sequence_lengths]


def encode_queries(
    queries: list[Query],
    model_name: str,
    batch_size: int,
    max_length: int,
    normalize: bool,
    device: str,
    torch_dtype: str,
    local_files_only: bool,
) -> np.ndarray:
    import torch
    import torch.nn.functional as F
    from transformers import AutoModel, AutoTokenizer

    dtype_map = {
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
        "float32": torch.float32,
    }
    dtype = dtype_map[torch_dtype]
    tokenizer = AutoTokenizer.from_pretrained(model_name, padding_side="left", local_files_only=local_files_only)
    model = AutoModel.from_pretrained(
        model_name,
        torch_dtype=dtype,
        trust_remote_code=True,
        local_files_only=local_files_only,
    )
    model.to(device)
    model.eval()

    encoded: list[np.ndarray] = []
    texts = [TASK_PREFIX + query.text for query in queries]
    for start in range(0, len(texts), batch_size):
        batch = texts[start : start + batch_size]
        inputs = tokenizer(
            batch,
            padding=True,
            truncation=True,
            max_length=max_length,
            return_tensors="pt",
        )
        inputs = {k: v.to(device) for k, v in inputs.items()}
        with torch.no_grad():
            outputs = model(**inputs)
            pooled = last_token_pool(outputs.last_hidden_state, inputs["attention_mask"])
            if normalize:
                pooled = F.normalize(pooled, p=2, dim=1)
        encoded.append(pooled.float().cpu().numpy())
    return np.concatenate(encoded, axis=0)


def normalize_rows(x: np.ndarray) -> np.ndarray:
    denom = np.linalg.norm(x, axis=1, keepdims=True)
    denom[denom == 0] = 1.0
    return x / denom


def run_dense(
    queries: list[Query],
    index_glob: str,
    model_name: str,
    depth: int,
    output_trec: Path,
    batch_size: int,
    max_length: int,
    normalize: bool,
    normalize_corpus: bool,
    device: str,
    torch_dtype: str,
    local_files_only: bool,
    search_batch_size: int,
) -> None:
    corpus_reps, lookup = load_dense_index(index_glob)
    if normalize_corpus:
        corpus_reps = normalize_rows(corpus_reps)
    query_reps = encode_queries(
        queries=queries,
        model_name=model_name,
        batch_size=batch_size,
        max_length=max_length,
        normalize=normalize,
        device=device,
        torch_dtype=torch_dtype,
        local_files_only=local_files_only,
    )

    k = min(depth, corpus_reps.shape[0])
    with output_trec.open("w", encoding="utf-8") as out:
        for start in range(0, query_reps.shape[0], search_batch_size):
            q_batch = query_reps[start : start + search_batch_size]
            scores = q_batch @ corpus_reps.T
            top_idx = np.argpartition(-scores, kth=k - 1, axis=1)[:, :k]
            top_scores = np.take_along_axis(scores, top_idx, axis=1)
            order = np.argsort(-top_scores, axis=1)
            sorted_idx = np.take_along_axis(top_idx, order, axis=1)
            sorted_scores = np.take_along_axis(top_scores, order, axis=1)
            for row_idx in range(sorted_idx.shape[0]):
                qid = queries[start + row_idx].qid
                for rank, (doc_idx, score) in enumerate(zip(sorted_idx[row_idx], sorted_scores[row_idx]), start=1):
                    out.write(f"{qid} Q0 {lookup[int(doc_idx)]} {rank} {float(score):.8f} dense\n")


def parse_trec_eval(text: str) -> dict[str, float]:
    metrics: dict[str, float] = {}
    for line in text.splitlines():
        parts = line.split()
        if len(parts) == 3 and parts[1] == "all":
            try:
                metrics[parts[0]] = float(parts[2])
            except ValueError:
                pass
    return metrics


def run_python_eval(qrels: Path, trec_run: Path) -> dict[str, float]:
    labels: dict[str, dict[str, float]] = {}
    with qrels.open("r", encoding="utf-8") as f:
        for line in f:
            parts = line.split()
            if len(parts) < 4:
                continue
            qid, docid, rel = parts[0], parts[2], float(parts[3])
            if rel > 0:
                labels.setdefault(qid, {})[docid] = rel

    ranking: dict[str, list[str]] = {}
    with trec_run.open("r", encoding="utf-8") as f:
        for line in f:
            parts = line.split()
            if len(parts) < 6:
                continue
            qid, docid, rank = parts[0], parts[2], int(parts[3])
            ranking.setdefault(qid, []).append((rank, docid))
    ranked_docids = {
        qid: [docid for _, docid in sorted(rows, key=lambda x: x[0])] for qid, rows in ranking.items()
    }

    metrics: dict[str, float] = {}
    qids = sorted(labels)
    for k in (5, 100, 1000):
        values = []
        for qid in qids:
            relevant = set(labels[qid])
            retrieved = set(ranked_docids.get(qid, [])[:k])
            values.append(len(relevant & retrieved) / len(relevant))
        metrics[f"recall_{k}"] = sum(values) / max(len(values), 1)

    ndcg_values = []
    for qid in qids:
        rels = labels[qid]
        docs = ranked_docids.get(qid, [])[:10]
        dcg = 0.0
        for rank, docid in enumerate(docs, start=1):
            rel = rels.get(docid, 0.0)
            dcg += (2**rel - 1.0) / math.log2(rank + 1)
        ideal = 0.0
        for rank, rel in enumerate(sorted(rels.values(), reverse=True)[:10], start=1):
            ideal += (2**rel - 1.0) / math.log2(rank + 1)
        ndcg_values.append(dcg / ideal if ideal > 0 else 0.0)
    metrics["ndcg_cut_10"] = sum(ndcg_values) / max(len(ndcg_values), 1)
    return metrics


def run_trec_eval(qrels: Path, trec_run: Path, java_home: Path | None = None) -> dict[str, float]:
    cmd = [
        sys.executable,
        "-m",
        "pyserini.eval.trec_eval",
        "-c",
        "-m",
        "recall.5,100,1000",
        "-m",
        "ndcg_cut.10",
        str(qrels),
        str(trec_run),
    ]
    env = os.environ.copy()
    if java_home is not None and java_home.exists() and not env.get("JAVA_HOME"):
        env["JAVA_HOME"] = str(java_home)
        env["PATH"] = f"{java_home / 'bin'}:{env.get('PATH', '')}"
    proc = subprocess.run(cmd, check=False, text=True, capture_output=True, env=env)
    if proc.returncode == 0:
        metrics = parse_trec_eval(proc.stdout)
        if metrics:
            return metrics
    return run_python_eval(qrels, trec_run)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--bcp-dir", default="external/BrowseComp-Plus")
    parser.add_argument("--retriever", choices=["bm25", "dense"], required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--limit", type=int, default=0, help="0 means all queries")
    parser.add_argument("--seed", type=int, default=-1, help="negative keeps source order")
    parser.add_argument("--offset", type=int, default=0)
    parser.add_argument("--depth", type=int, default=1000)
    parser.add_argument("--bm25-index-path", default=None)
    parser.add_argument("--dense-index-glob", default=None)
    parser.add_argument("--dense-model-name", default="Qwen/Qwen3-Embedding-0.6B")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--search-batch-size", type=int, default=8)
    parser.add_argument("--max-length", type=int, default=512)
    parser.add_argument("--normalize", action="store_true", default=False)
    parser.add_argument("--normalize-corpus", action="store_true", default=False)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--torch-dtype", choices=["float16", "bfloat16", "float32"], default="float32")
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument("--reuse-run", action="store_true", help="Reuse an existing TREC run in output-dir")
    args = parser.parse_args()

    bcp_dir = Path(args.bcp_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    queries = select_queries(
        load_queries(bcp_dir / "topics-qrels/queries.tsv"),
        limit=args.limit,
        seed=args.seed,
        offset=args.offset,
    )
    if not queries:
        raise ValueError("No queries selected")
    qids = {query.qid for query in queries}

    trec_run = output_dir / f"{args.retriever}_top{args.depth}.trec"
    if args.reuse_run and trec_run.exists() and trec_run.stat().st_size > 0:
        retriever_name = args.retriever
    elif args.retriever == "bm25":
        index_path = Path(args.bm25_index_path) if args.bm25_index_path else bcp_dir / "indexes/bm25"
        run_bm25(queries, index_path, args.depth, trec_run)
        retriever_name = "bm25"
    else:
        dense_index_glob = args.dense_index_glob or str(bcp_dir / "indexes/qwen3-embedding-0.6b/corpus.shard*.pkl")
        run_dense(
            queries=queries,
            index_glob=dense_index_glob,
            model_name=args.dense_model_name,
            depth=args.depth,
            output_trec=trec_run,
            batch_size=args.batch_size,
            max_length=args.max_length,
            normalize=args.normalize,
            normalize_corpus=args.normalize_corpus,
            device=args.device,
            torch_dtype=args.torch_dtype,
            local_files_only=args.local_files_only,
            search_batch_size=args.search_batch_size,
        )
        retriever_name = f"dense:{args.dense_model_name}"

    qrels_dir = output_dir / "qrels"
    qrels_dir.mkdir(exist_ok=True)
    evidence_qrels = qrels_dir / "qrel_evidence_subset.txt"
    gold_qrels = qrels_dir / "qrel_golds_subset.txt"
    evidence_rows = write_subset_qrels(bcp_dir / "topics-qrels/qrel_evidence.txt", evidence_qrels, qids)
    gold_rows = write_subset_qrels(bcp_dir / "topics-qrels/qrel_golds.txt", gold_qrels, qids)

    summary = {
        "retriever": retriever_name,
        "num_queries": len(queries),
        "limit": args.limit,
        "seed": args.seed,
        "offset": args.offset,
        "depth": args.depth,
        "trec_run": str(trec_run),
        "evidence_qrels": str(evidence_qrels),
        "gold_qrels": str(gold_qrels),
        "evidence_qrel_rows": evidence_rows,
        "gold_qrel_rows": gold_rows,
        "evidence": run_trec_eval(evidence_qrels, trec_run, java_home=bcp_dir / ".runtime/lib/jvm"),
        "gold": run_trec_eval(gold_qrels, trec_run, java_home=bcp_dir / ".runtime/lib/jvm"),
    }
    with (output_dir / "summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
