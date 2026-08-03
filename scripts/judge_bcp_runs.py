#!/usr/bin/env python3
"""2nd-pass judge of BrowseComp-Plus run-records produced on-cluster.

Reads the run_*.json records under <output-dir>/runs, reconstructs each
agent's final answer text, grades it against the BCP ground-truth answer with
an OpenAI-compatible judge (gpt-4.1) using the OFFICIAL BrowseComp grader
template (imported from eval_browsecomp_plus_local), then writes evals/ and a
summary.json with accuracy / avg_retrieval_recall / avg_search_calls.

Run from the dev box (which can reach the judge); does NOT need NPU or vLLM.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any

from openai import OpenAI

# reuse the exact official grader + parser from the local harness
sys.path.insert(0, str(Path(__file__).resolve().parent))
from eval_browsecomp_plus_local import (  # noqa: E402
    GRADER_TEMPLATE,
    load_ground_truth,
    load_qrels,
    load_queries,
    parse_judge_response,
)


def final_text_from_result(result: list[dict[str, Any]]) -> str:
    for item in reversed(result):
        if item.get("type") == "output_text" and item.get("output"):
            return str(item["output"]).strip()
    return ""


def search_calls_from_record(rec: dict[str, Any]) -> int:
    return int((rec.get("tool_call_counts") or {}).get("search", 0))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--output-dir", required=True, help="dir containing runs/ from on-cluster pass")
    ap.add_argument("--bcp-dir", default="/path/to/KTAscendRL/external/BrowseComp-Plus")
    ap.add_argument("--judge-base-url", required=True)
    ap.add_argument("--judge-model", default="gpt-4.1")
    ap.add_argument("--judge-api-key-file", required=True)
    ap.add_argument("--judge-max-tokens", type=int, default=1024)
    ap.add_argument("--judge-timeout", type=float, default=120.0)
    args = ap.parse_args()

    bcp_dir = Path(args.bcp_dir)
    ground_truth = load_ground_truth(bcp_dir / "data/browsecomp_plus_decrypted.jsonl")
    queries = dict(load_queries(bcp_dir / "topics-qrels/queries.tsv"))
    qrels = load_qrels(bcp_dir / "topics-qrels/qrel_evidence.txt")

    out_dir = Path(args.output_dir)
    runs_dir = out_dir / "runs"
    eval_dir = out_dir / "evals"
    eval_dir.mkdir(parents=True, exist_ok=True)

    # bypass any http(s)_proxy for the judge host (httpx honors *_proxy env)
    import os
    from urllib.parse import urlparse
    judge_host = urlparse(args.judge_base_url).hostname or ""
    extra = ",".join(x for x in (judge_host, "127.0.0.1", "localhost") if x)
    for var in ("no_proxy", "NO_PROXY"):
        cur = os.environ.get(var, "")
        os.environ[var] = f"{cur},{extra}" if cur else extra

    key = Path(args.judge_api_key_file).read_text().strip()
    judge = OpenAI(base_url=args.judge_base_url, api_key=key, timeout=args.judge_timeout, max_retries=2)

    run_files = sorted(runs_dir.glob("run_*.json"))
    per_query: list[dict[str, Any]] = []
    for rf in run_files:
        rec = json.loads(rf.read_text())
        qid = str(rec["query_id"])
        result = rec.get("result", [])
        final_text = final_text_from_result(result)
        status = rec.get("status", "incomplete")
        retrieved = set(rec.get("retrieved_docids", []))
        relevant = set(qrels.get(qid, []))
        recall = (len(retrieved & relevant) / len(relevant)) if relevant else 0.0
        ev: dict[str, Any] = {
            "query_id": qid,
            "status": status,
            "tool_call_counts": rec.get("tool_call_counts", {}),
            "retrieval": {"recall": recall, "retrieved_docids": sorted(retrieved)},
        }
        if final_text and qid in ground_truth:
            question = queries.get(qid, "")
            prompt = GRADER_TEMPLATE.format(
                question=question, response=final_text, correct_answer=ground_truth[qid]["answer"]
            )
            try:
                comp = judge.chat.completions.create(
                    model=args.judge_model,
                    messages=[{"role": "user", "content": prompt}],
                    temperature=0.0,
                    top_p=1.0,
                    max_tokens=args.judge_max_tokens,
                )
                txt = comp.choices[0].message.content or ""
                ev["judge_response"] = txt
                ev["judge_result"] = parse_judge_response(txt)
            except Exception as exc:  # noqa: BLE001
                ev["judge_result"] = {"parse_error": True, "correct": None, "error": f"{type(exc).__name__}: {exc}"}
        else:
            ev["judge_result"] = {"parse_error": True, "correct": False, "error": "no_final_text_or_missing_gt"}

        (eval_dir / f"eval_{qid}.json").write_text(json.dumps(ev, ensure_ascii=False, indent=2))
        per_query.append(ev)
        c = ev.get("judge_result", {}).get("correct")
        print(f"qid={qid} status={status} correct={c} search_calls={search_calls_from_record(rec)} recall={recall:.3f}", flush=True)

    completed = sum(1 for r in per_query if r.get("status") == "completed")
    judged = [
        r for r in per_query
        if r.get("status") == "completed"
        and r.get("judge_result", {}).get("correct") is not None
        and not r.get("judge_result", {}).get("parse_error")
    ]
    correct = sum(1 for r in judged if r.get("judge_result", {}).get("correct") is True)
    correct_all = sum(1 for r in per_query if r.get("judge_result", {}).get("correct") is True)
    parse_errors = sum(1 for r in per_query if r.get("judge_result", {}).get("parse_error"))
    n = max(len(per_query), 1)
    avg_recall = sum(r.get("retrieval", {}).get("recall", 0.0) for r in per_query) / n
    avg_search = sum((r.get("tool_call_counts", {}) or {}).get("search", 0) for r in per_query) / n
    summary = {
        "judge_model": args.judge_model,
        "num_examples": len(per_query),
        "completed": completed,
        "completion_rate": completed / n,
        "judged": len(judged),
        "correct": correct,
        "accuracy": correct / max(len(judged), 1) if judged else 0.0,
        "accuracy_all": correct_all / n,
        "judge_parse_errors": parse_errors,
        "avg_retrieval_recall": avg_recall,
        "avg_search_calls": avg_search,
        "output_dir": str(out_dir),
        "created_at": datetime.utcnow().isoformat() + "Z",
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2))
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
