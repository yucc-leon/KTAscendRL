#!/usr/bin/env python3
"""Run zero-shot local search/open/finish rollouts against an instruct model.

This is a small diagnostic harness, not the RL trainer. It answers one question:
can the current instruct model follow the local tool protocol well enough to skip
SFT cold start and go straight to GRPO?
"""

from __future__ import annotations

import argparse
import json
import os
import re
import time
import urllib.error
import urllib.request
from collections import Counter
from pathlib import Path
from typing import Any


SYSTEM_PROMPT = """You are an agent in a local Search-and-Verify environment.

At each turn, output exactly one action and no other text:

<search>query text</search>
<open>doc_id</open>
<finish>
answer: concise final answer
citations: doc_id_1, doc_id_2
</finish>

Rules:
- Use search to find candidate documents.
- Use open to inspect documents before finishing.
- Finish only when the answer is supported by opened documents.
- Citations must be doc_id values from opened documents.
"""


TOKEN_RE = re.compile(r"[a-z0-9]+", re.IGNORECASE)


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def tokenize(text: str) -> list[str]:
    return [m.group(0).lower() for m in TOKEN_RE.finditer(text)]


def snippet(text: str, max_chars: int = 320) -> str:
    text = re.sub(r"\s+", " ", text).strip()
    return text[:max_chars]


class LocalSearchEnv:
    def __init__(self, docs: list[dict[str, Any]], top_k: int = 4):
        self.docs = {doc["doc_id"]: doc for doc in docs}
        self.top_k = top_k
        self.doc_terms = {
            doc["doc_id"]: Counter(tokenize(f"{doc.get('title', '')} {doc.get('content', '')}")) for doc in docs
        }

    def search(self, query: str) -> dict[str, Any]:
        query_terms = Counter(tokenize(query))
        scored = []
        for doc_id, terms in self.doc_terms.items():
            score = sum(min(count, terms.get(term, 0)) for term, count in query_terms.items())
            if score:
                scored.append((score, doc_id))
        scored.sort(key=lambda item: (-item[0], item[1]))
        results = []
        for score, doc_id in scored[: self.top_k]:
            doc = self.docs[doc_id]
            results.append(
                {
                    "doc_id": doc_id,
                    "title": doc.get("title", ""),
                    "score": score,
                    "snippet": snippet(doc.get("content", "")),
                }
            )
        return {"results": results}

    def open(self, doc_id: str) -> dict[str, Any]:
        doc = self.docs.get(doc_id)
        if not doc:
            return {"error": f"unknown doc_id: {doc_id}"}
        return {
            "doc_id": doc_id,
            "title": doc.get("title", ""),
            "content": doc.get("content", ""),
        }


def post_json(url: str, headers: dict[str, str], payload: dict[str, Any], retries: int) -> dict[str, Any]:
    body = json.dumps(payload).encode("utf-8")
    request = urllib.request.Request(url, data=body, headers=headers, method="POST")
    for attempt in range(retries + 1):
        try:
            with urllib.request.urlopen(request, timeout=300) as response:
                return json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            error_body = exc.read().decode("utf-8", errors="replace")
            if exc.code in {429, 500, 502, 503, 504} and attempt < retries:
                time.sleep(min(60, 2**attempt))
                continue
            raise RuntimeError(f"HTTP {exc.code} from {url}: {error_body}") from exc
        except urllib.error.URLError as exc:
            if attempt < retries:
                time.sleep(min(60, 2**attempt))
                continue
            raise RuntimeError(f"Request failed for {url}: {exc}") from exc
    raise RuntimeError(f"Request failed for {url}")


def chat_completion(
    *,
    base_url: str,
    api_key: str,
    model: str,
    messages: list[dict[str, str]],
    temperature: float,
    max_tokens: int,
    retries: int,
    chat_template_enable_thinking: bool | None,
) -> str:
    payload = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    if chat_template_enable_thinking is not None:
        payload["chat_template_kwargs"] = {"enable_thinking": chat_template_enable_thinking}
    data = post_json(
        f"{base_url.rstrip('/')}/chat/completions",
        {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
        payload,
        retries,
    )
    choices = data.get("choices") or []
    if not choices:
        return json.dumps(data, ensure_ascii=False)
    content = (choices[0].get("message") or {}).get("content")
    return content if isinstance(content, str) else json.dumps(data, ensure_ascii=False)


def parse_action(text: str) -> tuple[str, str]:
    text = text.strip()
    search_match = re.search(r"<search>\s*(.*?)\s*</search>", text, flags=re.IGNORECASE | re.DOTALL)
    if search_match:
        return "search", search_match.group(1).strip()
    open_match = re.search(r"<open>\s*(.*?)\s*</open>", text, flags=re.IGNORECASE | re.DOTALL)
    if open_match:
        return "open", open_match.group(1).strip()
    finish_match = re.search(r"<finish>\s*(.*?)\s*</finish>", text, flags=re.IGNORECASE | re.DOTALL)
    if finish_match:
        return "finish", finish_match.group(1).strip()
    return "invalid", text


def parse_finish(text: str) -> tuple[str, list[str]]:
    answer_match = re.search(r"answer\s*:\s*(.*?)(?:\n\s*citations\s*:|$)", text, flags=re.IGNORECASE | re.DOTALL)
    citations_match = re.search(r"citations\s*:\s*(.*)", text, flags=re.IGNORECASE | re.DOTALL)
    answer = answer_match.group(1).strip() if answer_match else text.strip()
    citations = []
    if citations_match:
        citations = [item.strip() for item in re.split(r"[,;\n]+", citations_match.group(1)) if item.strip()]
    return answer, citations


def normalize(text: str) -> str:
    synonyms = {"v": "versus", "vs": "versus"}
    return " ".join(synonyms.get(token, token) for token in tokenize(text))


def answer_matches(prediction: str, answer: str) -> bool:
    pred_norm = normalize(prediction)
    answer_norm = normalize(answer)
    return bool(answer_norm and (answer_norm in pred_norm or pred_norm in answer_norm))


def is_correct(prediction: str, task: dict[str, Any]) -> bool:
    answers = [task.get("answer", ""), *(task.get("answer_aliases") or [])]
    return any(answer_matches(prediction, answer) for answer in answers)


def run_task(args: argparse.Namespace, env: LocalSearchEnv, task: dict[str, Any]) -> dict[str, Any]:
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": f"Question: {task['question']}"},
    ]
    opened: set[str] = set()
    trace = []
    invalid_actions = 0
    final_answer = ""
    final_citations: list[str] = []

    for turn in range(1, args.max_turns + 1):
        raw = chat_completion(
            base_url=args.base_url,
            api_key=args.api_key,
            model=args.model,
            messages=messages,
            temperature=args.temperature,
            max_tokens=args.max_tokens,
            retries=args.retries,
            chat_template_enable_thinking=args.chat_template_enable_thinking,
        )
        action, argument = parse_action(raw)
        trace.append({"turn": turn, "raw": raw, "action": action, "argument": argument})

        if action == "search":
            result = env.search(argument)
            observation = json.dumps(result, ensure_ascii=False)
        elif action == "open":
            result = env.open(argument)
            if "doc_id" in result:
                opened.add(result["doc_id"])
            observation = json.dumps(result, ensure_ascii=False)
        elif action == "finish":
            final_answer, final_citations = parse_finish(argument)
            break
        else:
            invalid_actions += 1
            observation = (
                "Invalid action. Output exactly one of <search>query</search>, "
                "<open>doc_id</open>, or <finish>answer: ... citations: ...</finish>."
            )

        messages.append({"role": "assistant", "content": raw})
        messages.append({"role": "user", "content": f"Observation: {observation}"})

    gold_docs = set(task.get("gold_docs") or [])
    cited_docs = set(final_citations)
    return {
        "qid": task.get("qid"),
        "question": task.get("question"),
        "gold_answer": task.get("answer"),
        "gold_docs": sorted(gold_docs),
        "final_answer": final_answer,
        "final_citations": final_citations,
        "correct": is_correct(final_answer, task),
        "opened_gold_doc": bool(opened & gold_docs),
        "citation_gold_doc": bool(cited_docs & gold_docs),
        "opened_docs": sorted(opened),
        "turns": len(trace),
        "invalid_actions": invalid_actions,
        "search_calls": sum(1 for item in trace if item["action"] == "search"),
        "open_calls": sum(1 for item in trace if item["action"] == "open"),
        "finished": bool(final_answer),
        "trace": trace,
    }


def parse_optional_bool(value: str) -> bool | None:
    if value == "unset":
        return None
    return value == "true"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Zero-shot rollout on a local search environment.")
    parser.add_argument("--docs-file", default="data/local_search_smoke/docs.jsonl")
    parser.add_argument("--tasks-file", default="data/local_search_smoke/tasks.jsonl")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--model", default=os.environ.get("LOCAL_SEARCH_MODEL"))
    parser.add_argument("--base-url", default=os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1"))
    parser.add_argument("--api-key", default=os.environ.get("OPENAI_API_KEY", ""))
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--top-k", type=int, default=4)
    parser.add_argument("--max-turns", type=int, default=8)
    parser.add_argument("--max-tokens", type=int, default=512)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--retries", type=int, default=3)
    parser.add_argument(
        "--chat-template-enable-thinking",
        choices=["true", "false", "unset"],
        default=os.environ.get("LOCAL_SEARCH_CHAT_TEMPLATE_ENABLE_THINKING", "false"),
    )
    parser.add_argument("--check-only", action="store_true")
    return parser


def main() -> int:
    args = build_parser().parse_args()
    args.chat_template_enable_thinking = parse_optional_bool(args.chat_template_enable_thinking)
    docs = load_jsonl(Path(args.docs_file))
    tasks = load_jsonl(Path(args.tasks_file))
    if args.limit is not None:
        tasks = tasks[: args.limit]
    env = LocalSearchEnv(docs, top_k=args.top_k)
    print(f"Local search data OK: {len(docs)} docs, {len(tasks)} tasks selected")

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    records_path = output_dir / "local_search_rollout.jsonl"
    summary_path = output_dir / "local_search_summary.json"

    if args.check_only:
        print("CHECK_ONLY complete. No model calls were made.")
        return 0

    if not args.model:
        raise SystemExit("ERROR: --model or LOCAL_SEARCH_MODEL must be set")
    if not args.api_key:
        raise SystemExit("ERROR: OPENAI_API_KEY or --api-key must be set")

    records = []
    with records_path.open("w", encoding="utf-8") as out:
        for index, task in enumerate(tasks, start=1):
            record = run_task(args, env, task)
            records.append(record)
            out.write(json.dumps(record, ensure_ascii=False) + "\n")
            out.flush()
            print(
                f"[{index}/{len(tasks)}] {record['qid']} "
                f"correct={record['correct']} finished={record['finished']} "
                f"invalid={record['invalid_actions']} opened_gold={record['opened_gold_doc']}"
            )

    total = len(records)
    summary = {
        "records": total,
        "correct": sum(1 for item in records if item["correct"]),
        "accuracy": sum(1.0 for item in records if item["correct"]) / total if total else 0.0,
        "finish_rate": sum(1.0 for item in records if item["finished"]) / total if total else 0.0,
        "opened_gold_doc_rate": sum(1.0 for item in records if item["opened_gold_doc"]) / total if total else 0.0,
        "citation_gold_doc_rate": sum(1.0 for item in records if item["citation_gold_doc"]) / total if total else 0.0,
        "avg_invalid_actions": sum(item["invalid_actions"] for item in records) / total if total else 0.0,
        "avg_search_calls": sum(item["search_calls"] for item in records) / total if total else 0.0,
        "avg_open_calls": sum(item["open_calls"] for item in records) / total if total else 0.0,
        "model": args.model,
    }
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print("AGGREGATE METRICS")
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
