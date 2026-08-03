#!/usr/bin/env python3
"""Run a small BrowseComp-Plus local-corpus evaluation.

This runner intentionally keeps the retrieval side local: it reads the official
BrowseComp-Plus BM25 Lucene index and exposes search/get_document as chat tools
to an OpenAI-compatible model endpoint. It writes the official run-record shape
expected by BrowseComp-Plus and can grade with an OpenAI-compatible judge API.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import random
import re
import sys
import time
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
from openai import APITimeoutError, OpenAI

from eval_browsecomp_plus_retrieval import TASK_PREFIX, last_token_pool, load_dense_index, normalize_rows


QUERY_TEMPLATE = """
You are a deep research agent. You need to answer the given question by interacting with a search engine, using the search and get_document tools provided. Please perform reasoning and use the tools step by step, in an interleaved manner. You may use the search and get_document tools multiple times.

Question: {Question}

Your response should be in the following format:
Explanation: {{your explanation for your final answer. For this explanation section only, you should cite your evidence documents inline by enclosing their docids in square brackets [] at the end of sentences. For example, [20].}}
Exact Answer: {{your succinct, final answer}}
Confidence: {{your confidence score between 0% and 100% for your answer}}
""".strip()


QUERY_TEMPLATE_NO_GET_DOCUMENT = """
You are a deep research agent. You need to answer the given question by interacting with a search engine, using the search tool provided. Please perform reasoning and use the tool step by step, in an interleaved manner. You may use the search tool multiple times.

Question: {Question}

Your response should be in the following format:
Explanation: {{your explanation for your final answer. For this explanation section only, you should cite your evidence documents inline by enclosing their docids in square brackets [] at the end of sentences. For example, [20].}}
Exact Answer: {{your succinct, final answer}}
Confidence: {{your confidence score between 0% and 100% for your answer}}
""".strip()


GRADER_TEMPLATE = """
Judge whether the following [response] to [question] is correct or not based on the precise and unambiguous [correct_answer] below.

[question]: {question}

[response]: {response}

Your judgement must be in the format and criteria specified below:

extracted_final_answer: The final exact answer extracted from the [response]. Put the extracted answer as 'None' if there is no exact, final answer to extract from the response.

[correct_answer]: {correct_answer}

reasoning: Explain why the extracted_final_answer is correct or incorrect based on [correct_answer], focusing only on if there are meaningful differences between [correct_answer] and the extracted_final_answer. Do not comment on any background to the problem, do not attempt to solve the problem, do not argue for any answer different than [correct_answer], focus only on whether the answers match.

correct: Answer 'yes' if extracted_final_answer matches the [correct_answer] given above, or is within a small margin of error for numerical problems. Answer 'no' otherwise, i.e. if there if there is any inconsistency, ambiguity, non-equivalency, or if the extracted answer is incorrect.


confidence: The extracted confidence score between 0|%| and 100|%| from [response]. Put 100 if there is no confidence score available.
""".strip()


def load_ground_truth(path: Path) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            out[str(row["query_id"])] = row
    return out


def load_queries(path: Path) -> list[tuple[str, str]]:
    rows: list[tuple[str, str]] = []
    with path.open(newline="", encoding="utf-8") as f:
        reader = csv.reader(f, delimiter="\t")
        for row in reader:
            if len(row) >= 2:
                rows.append((row[0].strip(), row[1].strip()))
    return rows


def load_qrels(path: Path) -> dict[str, list[str]]:
    qrels: dict[str, list[str]] = defaultdict(list)
    if not path.exists():
        return dict(qrels)
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) == 4:
                qrels[parts[0]].append(parts[2])
    return dict(qrels)


def parse_judge_response(text: str) -> dict[str, Any]:
    result: dict[str, Any] = {
        "extracted_final_answer": None,
        "reasoning": None,
        "correct": None,
        "confidence": None,
        "parse_error": False,
    }
    if not text:
        result["parse_error"] = True
        return result

    answer_match = re.search(r"extracted_final_answer:\s*(.*?)(?=\n|$)", text, re.I | re.S)
    if answer_match:
        result["extracted_final_answer"] = answer_match.group(1).strip()

    reasoning_match = re.search(r"reasoning:\s*(.*?)(?=\ncorrect:|$)", text, re.I | re.S)
    if reasoning_match:
        result["reasoning"] = reasoning_match.group(1).strip()

    correct_match = re.search(r"correct:\s*(yes|no)", text, re.I)
    if correct_match:
        result["correct"] = correct_match.group(1).lower() == "yes"

    confidence_match = re.search(r"confidence:\s*(\d+(?:\.\d+)?)\s*%?", text, re.I)
    if confidence_match:
        result["confidence"] = min(float(confidence_match.group(1)), 100.0)

    if result["correct"] is None:
        result["parse_error"] = True
    return result


class BM25Tools:
    def __init__(self, index_path: str, snippet_chars: int, k: int):
        from pyserini.search.lucene import LuceneSearcher

        self.searcher = LuceneSearcher(index_path)
        self.snippet_chars = snippet_chars
        self.k = k

    @staticmethod
    def _raw_text(hit: Any) -> str:
        raw = hit.lucene_document.get("raw")
        try:
            obj = json.loads(raw)
            return str(obj.get("contents") or obj.get("text") or raw)
        except Exception:
            return str(raw or "")

    def search(self, query: str) -> list[dict[str, Any]]:
        hits = self.searcher.search(query, self.k)
        rows: list[dict[str, Any]] = []
        for hit in hits:
            text = self._raw_text(hit)
            rows.append(
                {
                    "docid": str(hit.docid),
                    "score": float(hit.score),
                    "snippet": text[: self.snippet_chars],
                }
            )
        return rows

    def get_document(self, docid: str) -> dict[str, Any]:
        doc = self.searcher.doc(str(docid))
        if doc is None:
            return {"error": f"Document not found: {docid}"}
        try:
            obj = json.loads(doc.raw())
            text = str(obj.get("contents") or obj.get("text") or doc.raw())
        except Exception:
            text = str(doc.raw() or "")
        return {"docid": str(docid), "text": text[: self.snippet_chars * 4]}


class DenseTools:
    def __init__(
        self,
        bcp_dir: Path,
        index_glob: str,
        model_name: str,
        snippet_chars: int,
        k: int,
        normalize: bool,
        normalize_corpus: bool,
        device: str,
        torch_dtype: str,
        local_files_only: bool,
    ):
        import torch
        from datasets import load_dataset
        from transformers import AutoModel, AutoTokenizer

        dtype_map = {
            "float16": torch.float16,
            "bfloat16": torch.bfloat16,
            "float32": torch.float32,
        }
        self.torch = torch
        self.normalize = normalize
        self.device = device
        self.snippet_chars = snippet_chars
        self.k = k
        self.reps, self.lookup = load_dense_index(index_glob)
        if normalize_corpus:
            self.reps = normalize_rows(self.reps)

        self.tokenizer = AutoTokenizer.from_pretrained(
            model_name,
            padding_side="left",
            local_files_only=local_files_only,
        )
        self.model = AutoModel.from_pretrained(
            model_name,
            torch_dtype=dtype_map[torch_dtype],
            trust_remote_code=True,
            local_files_only=local_files_only,
        )
        self.model.to(device)
        self.model.eval()

        data_files = sorted(str(path) for path in (bcp_dir / "Tevatron/browsecomp-plus-corpus/data").glob("*.parquet"))
        ds = load_dataset("parquet", data_files=data_files, split="train")
        self.docid_to_text = {str(row["docid"]): str(row.get("text") or row.get("contents") or "") for row in ds}

    def _encode(self, query: str) -> np.ndarray:
        import torch.nn.functional as F

        inputs = self.tokenizer(
            [TASK_PREFIX + query],
            padding=True,
            truncation=True,
            max_length=512,
            return_tensors="pt",
        )
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        with self.torch.no_grad():
            outputs = self.model(**inputs)
            pooled = last_token_pool(outputs.last_hidden_state, inputs["attention_mask"])
            if self.normalize:
                pooled = F.normalize(pooled, p=2, dim=1)
        return pooled.float().cpu().numpy()[0]

    def search(self, query: str) -> list[dict[str, Any]]:
        qrep = self._encode(query)
        scores = qrep @ self.reps.T
        k = min(self.k, len(self.lookup))
        top_idx = np.argpartition(-scores, kth=k - 1)[:k]
        top_idx = top_idx[np.argsort(-scores[top_idx])]
        rows = []
        for idx in top_idx:
            docid = str(self.lookup[int(idx)])
            text = self.docid_to_text.get(docid, "")
            rows.append({"docid": docid, "score": float(scores[int(idx)]), "snippet": text[: self.snippet_chars]})
        return rows

    def get_document(self, docid: str) -> dict[str, Any]:
        text = self.docid_to_text.get(str(docid))
        if text is None:
            return {"error": f"Document not found: {docid}"}
        return {"docid": str(docid), "text": text[: self.snippet_chars * 4]}


def tool_definitions(include_get_document: bool) -> list[dict[str, Any]]:
    tools = [
        {
            "type": "function",
            "function": {
                "name": "search",
                "description": "Search the fixed BrowseComp-Plus corpus. Returns top documents with docid, score, and snippet.",
                "parameters": {
                    "type": "object",
                    "properties": {"query": {"type": "string"}},
                    "required": ["query"],
                },
            },
        }
    ]
    if include_get_document:
        tools.append(
            {
                "type": "function",
                "function": {
                    "name": "get_document",
                    "description": "Retrieve a longer document passage by docid from the fixed BrowseComp-Plus corpus.",
                    "parameters": {
                        "type": "object",
                        "properties": {"docid": {"type": "string"}},
                        "required": ["docid"],
                    },
                },
            }
        )
    return tools


def message_text(message: Any) -> str:
    content = getattr(message, "content", None)
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        chunks = []
        for item in content:
            if isinstance(item, dict):
                chunks.append(str(item.get("text") or ""))
        return "\n".join(x for x in chunks if x).strip()
    return ""


def run_agent_one(
    client: OpenAI,
    model: str,
    question: str,
    tools_backend: BM25Tools,
    args: argparse.Namespace,
) -> tuple[list[dict[str, Any]], dict[str, int], str, str]:
    template = QUERY_TEMPLATE if args.get_document else QUERY_TEMPLATE_NO_GET_DOCUMENT
    messages: list[dict[str, Any]] = [{"role": "user", "content": template.format(Question=question)}]
    normalized: list[dict[str, Any]] = []
    tool_counts: dict[str, int] = defaultdict(int)
    final_text = ""
    finish_reason = ""

    for _ in range(args.max_iterations):
        response = client.chat.completions.create(
            model=model,
            messages=messages,
            tools=tool_definitions(args.get_document),
            tool_choice="auto",
            temperature=args.temperature,
            top_p=args.top_p,
            max_tokens=args.max_tokens,
            extra_body={"chat_template_kwargs": {"enable_thinking": False}},
        )
        choice = response.choices[0]
        msg = choice.message
        finish_reason = str(choice.finish_reason or "")
        tool_calls = list(getattr(msg, "tool_calls", None) or [])

        assistant_msg: dict[str, Any] = {"role": "assistant", "content": msg.content or ""}
        if tool_calls:
            assistant_msg["tool_calls"] = [tc.model_dump(mode="json") for tc in tool_calls]
        messages.append(assistant_msg)

        if not tool_calls:
            final_text = message_text(msg)
            if final_text:
                normalized.append(
                    {
                        "type": "output_text",
                        "tool_name": None,
                        "arguments": None,
                        "output": final_text,
                    }
                )
            break

        for tool_call in tool_calls:
            name = tool_call.function.name
            try:
                parsed_args = json.loads(tool_call.function.arguments or "{}")
            except Exception:
                parsed_args = {}

            if name == "search":
                output_obj = tools_backend.search(str(parsed_args.get("query", "")))
            elif name == "get_document":
                output_obj = tools_backend.get_document(str(parsed_args.get("docid", "")))
            else:
                output_obj = {"error": f"Unknown tool: {name}"}

            output_text = json.dumps(output_obj, ensure_ascii=False)
            tool_counts[name] += 1
            normalized.append(
                {
                    "type": "tool_call",
                    "tool_name": name,
                    "arguments": json.dumps(parsed_args, ensure_ascii=False),
                    "output": output_text,
                }
            )
            messages.append({"role": "tool", "tool_call_id": tool_call.id, "content": output_text})

    return normalized, dict(tool_counts), final_text, finish_reason


def extract_retrieved_docids(result: list[dict[str, Any]]) -> list[str]:
    out: set[str] = set()
    for item in result:
        if item.get("type") != "tool_call":
            continue
        output = item.get("output")
        try:
            parsed = json.loads(output) if isinstance(output, str) else output
        except Exception:
            parsed = None
        if isinstance(parsed, list):
            for row in parsed:
                if isinstance(row, dict) and "docid" in row:
                    out.add(str(row["docid"]))
        elif isinstance(parsed, dict) and "docid" in parsed:
            out.add(str(parsed["docid"]))
    return sorted(out)


def judge_one(client: OpenAI, model: str, question: str, answer: str, response: str, args: argparse.Namespace) -> dict[str, Any]:
    prompt = GRADER_TEMPLATE.format(question=question, response=response, correct_answer=answer)
    completion = client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": prompt}],
        temperature=0.0,
        top_p=1.0,
        max_tokens=args.judge_max_tokens,
        extra_body={"chat_template_kwargs": {"enable_thinking": False}},
    )
    text = message_text(completion.choices[0].message)
    return {"judge_response": text, "judge_result": parse_judge_response(text)}


def empty_agent_record(error: str) -> tuple[list[dict[str, Any]], dict[str, int], str, str]:
    return (
        [
            {
                "type": "error",
                "tool_name": None,
                "arguments": None,
                "output": error,
            }
        ],
        {},
        "",
        "error",
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--bcp-dir", default="external/BrowseComp-Plus")
    parser.add_argument("--model", required=True)
    parser.add_argument("--base-url", default=os.environ.get("OPENAI_BASE_URL", "http://127.0.0.1:8000/v1"))
    parser.add_argument("--api-key", default=os.environ.get("OPENAI_API_KEY", "EMPTY"))
    parser.add_argument("--judge-model", default=os.environ.get("BROWSECOMP_PLUS_JUDGE_MODEL", "qwen3.5-flash"))
    parser.add_argument("--judge-base-url", default=os.environ.get("BROWSECOMP_PLUS_JUDGE_BASE_URL"))
    parser.add_argument("--judge-api-key", default=os.environ.get("BROWSECOMP_PLUS_JUDGE_API_KEY"))
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--limit", type=int, default=5)
    parser.add_argument("--seed", type=int, default=20260527)
    parser.add_argument("--offset", type=int, default=0)
    parser.add_argument("--max-iterations", type=int, default=6)
    parser.add_argument("--max-tokens", type=int, default=2048)
    parser.add_argument("--judge-max-tokens", type=int, default=1024)
    parser.add_argument("--temperature", type=float, default=0.2)
    parser.add_argument("--top-p", type=float, default=0.8)
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument("--snippet-chars", type=int, default=1800)
    parser.add_argument("--retriever", choices=["bm25", "dense"], default="bm25")
    parser.add_argument("--dense-index-glob", default=None)
    parser.add_argument("--dense-model-name", default="Qwen/Qwen3-Embedding-0.6B")
    parser.add_argument("--dense-device", default="cpu")
    parser.add_argument("--dense-torch-dtype", choices=["float16", "bfloat16", "float32"], default="float32")
    parser.add_argument("--dense-normalize", action="store_true")
    parser.add_argument("--dense-normalize-corpus", action="store_true")
    parser.add_argument("--dense-local-files-only", action="store_true")
    parser.add_argument("--get-document", action="store_true")
    parser.add_argument("--skip-judge", action="store_true")
    parser.add_argument("--request-timeout", type=float, default=120.0)
    parser.add_argument("--judge-timeout", type=float, default=60.0)
    args = parser.parse_args()

    bcp_dir = Path(args.bcp_dir)
    gt_path = bcp_dir / "data/browsecomp_plus_decrypted.jsonl"
    queries_path = bcp_dir / "topics-qrels/queries.tsv"
    qrel_path = bcp_dir / "topics-qrels/qrel_evidence.txt"
    index_path = bcp_dir / "indexes/bm25"
    output_dir = Path(args.output_dir)
    runs_dir = output_dir / "runs"
    eval_dir = output_dir / "evals"
    runs_dir.mkdir(parents=True, exist_ok=True)
    eval_dir.mkdir(parents=True, exist_ok=True)

    ground_truth = load_ground_truth(gt_path)
    queries = load_queries(queries_path)
    qrels = load_qrels(qrel_path)
    rng = random.Random(args.seed)
    selected = queries[:]
    rng.shuffle(selected)
    selected = selected[args.offset : args.offset + args.limit]

    agent_client = OpenAI(base_url=args.base_url, api_key=args.api_key, timeout=args.request_timeout, max_retries=0)
    judge_client = None
    if not args.skip_judge:
        judge_client = OpenAI(
            base_url=args.judge_base_url,
            api_key=args.judge_api_key,
            timeout=args.judge_timeout,
            max_retries=0,
        )

    if args.retriever == "bm25":
        tools_backend = BM25Tools(str(index_path), snippet_chars=args.snippet_chars, k=args.k)
        retriever_name = "browsecomp-plus-bm25"
    else:
        dense_index_glob = args.dense_index_glob or str(bcp_dir / "indexes/qwen3-embedding-0.6b/corpus.shard*.pkl")
        tools_backend = DenseTools(
            bcp_dir=bcp_dir,
            index_glob=dense_index_glob,
            model_name=args.dense_model_name,
            snippet_chars=args.snippet_chars,
            k=args.k,
            normalize=args.dense_normalize,
            normalize_corpus=args.dense_normalize_corpus,
            device=args.dense_device,
            torch_dtype=args.dense_torch_dtype,
            local_files_only=args.dense_local_files_only,
        )
        retriever_name = f"browsecomp-plus-dense:{args.dense_model_name}"

    per_query: list[dict[str, Any]] = []
    for idx, (query_id, question) in enumerate(selected, start=1):
        print(f"[{idx}/{len(selected)}] query_id={query_id}", flush=True)
        started = time.time()
        agent_error = None
        try:
            result, tool_counts, final_text, finish_reason = run_agent_one(
                agent_client, args.model, question, tools_backend, args
            )
        except APITimeoutError as exc:
            agent_error = f"agent_timeout: {exc}"
            result, tool_counts, final_text, finish_reason = empty_agent_record(agent_error)
        except Exception as exc:
            agent_error = f"agent_error: {type(exc).__name__}: {exc}"
            result, tool_counts, final_text, finish_reason = empty_agent_record(agent_error)
        status = "completed" if final_text else "incomplete"
        retrieved_docids = extract_retrieved_docids(result)
        run_record = {
            "metadata": {
                "model": args.model,
                "base_url": args.base_url,
                "retriever": retriever_name,
                "max_tokens": args.max_tokens,
                "max_iterations": args.max_iterations,
                "finish_reason": finish_reason,
            },
            "query_id": query_id,
            "tool_call_counts": tool_counts,
            "status": status,
            "retrieved_docids": retrieved_docids,
            "result": result,
        }
        if agent_error:
            run_record["error"] = agent_error
        run_path = runs_dir / f"run_{query_id}.json"
        with run_path.open("w", encoding="utf-8") as f:
            json.dump(run_record, f, ensure_ascii=False, indent=2)

        gt = ground_truth[str(query_id)]
        relevant = set(qrels.get(str(query_id), []))
        recall = len(set(retrieved_docids) & relevant) / len(relevant) if relevant else 0.0
        eval_record: dict[str, Any] = {
            "query_id": query_id,
            "run_path": str(run_path),
            "status": status,
            "tool_call_counts": tool_counts,
            "retrieval": {"recall": recall, "retrieved_docids": retrieved_docids},
            "latency_seconds": round(time.time() - started, 3),
        }
        if judge_client is not None and final_text:
            try:
                judged = judge_one(judge_client, args.judge_model, question, gt["answer"], final_text, args)
                eval_record.update(judged)
            except APITimeoutError as exc:
                eval_record["judge_result"] = {"parse_error": True, "correct": None, "error": f"judge_timeout: {exc}"}
            except Exception as exc:
                eval_record["judge_result"] = {
                    "parse_error": True,
                    "correct": None,
                    "error": f"judge_error: {type(exc).__name__}: {exc}",
                }
        elif final_text:
            eval_record["judge_result"] = {"parse_error": True, "correct": None}
        else:
            eval_record["judge_result"] = {"parse_error": True, "correct": False, "error": "incomplete"}

        eval_path = eval_dir / f"eval_{query_id}.json"
        with eval_path.open("w", encoding="utf-8") as f:
            json.dump(eval_record, f, ensure_ascii=False, indent=2)
        per_query.append(eval_record)
        correct_value = eval_record.get("judge_result", {}).get("correct")
        print(
            f"[{idx}/{len(selected)}] query_id={query_id} status={status} correct={correct_value} "
            f"search_calls={tool_counts.get('search', 0)} latency={eval_record['latency_seconds']}s",
            flush=True,
        )

    completed = sum(1 for row in per_query if row.get("status") == "completed")
    judged = [
        row
        for row in per_query
        if row.get("status") == "completed"
        and row.get("judge_result", {}).get("correct") is not None
        and not row.get("judge_result", {}).get("parse_error")
    ]
    correct = sum(1 for row in judged if row.get("judge_result", {}).get("correct") is True)
    correct_all = sum(1 for row in per_query if row.get("judge_result", {}).get("correct") is True)
    parse_errors = sum(1 for row in per_query if row.get("judge_result", {}).get("parse_error"))
    avg_recall = sum(row.get("retrieval", {}).get("recall", 0.0) for row in per_query) / max(len(per_query), 1)
    avg_search = sum(row.get("tool_call_counts", {}).get("search", 0) for row in per_query) / max(len(per_query), 1)
    summary = {
        "model": args.model,
        "judge_model": None if args.skip_judge else args.judge_model,
        "num_examples": len(per_query),
        "completed": completed,
        "completion_rate": completed / max(len(per_query), 1),
        "judged": len(judged),
        "correct": correct,
        "accuracy": correct / max(len(judged), 1) if judged else 0.0,
        "accuracy_all": correct_all / max(len(per_query), 1),
        "judge_parse_errors": parse_errors,
        "avg_retrieval_recall": avg_recall,
        "avg_search_calls": avg_search,
        "output_dir": str(output_dir),
        "created_at": datetime.utcnow().isoformat() + "Z",
    }
    with (output_dir / "summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
