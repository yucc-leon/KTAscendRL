#!/usr/bin/env python3
"""Run LCB semantic-proxy probes against an OpenAI-compatible chat server."""

from __future__ import annotations

import argparse
import json
import os
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any


OBJECTIVE_TYPES = "count|minimize|maximize|construct|decide|simulate"
CONSTRAINT_CLASSES = "constant|logarithmic|linear|n_log_n|quadratic_ok|exponential_small"
ALGORITHM_SCHEMAS = (
    "hash_set|hashing|sorting_sweep|sort_and_scan|kadane|dynamic_programming|stack|bfs|"
    "breadth_first_search|binary_search|graph|greedy|string_matching|prefix_sum|data_structure|math|simulation"
)


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open() as f:
        return [json.loads(line) for line in f if line.strip()]


def append_jsonl(path: Path, row: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")


def build_prompt(sample: dict[str, Any], no_think: bool = False) -> str:
    probe_type = sample["probe_type"]
    prompt = sample["prompt"]
    suffix = "\n/no_think\n" if no_think else ""
    if probe_type == "semantic_labels":
        return f"""Solve this semantic-label probe.

Problem:
{prompt}

Return only a JSON object with exactly these fields:
- input_protocol: one of stdin|call_based
- objective_type: one of {OBJECTIVE_TYPES}
- core_objects: a JSON array of short snake_case labels
- constraint_class: one of {CONSTRAINT_CLASSES}
- edge_case_tags: a JSON array of short snake_case labels
{suffix}"""
    if probe_type == "principle_labels":
        return f"""Solve this algorithm-principle probe.

Problem:
{prompt}

Return only a JSON object with exactly these fields:
- algorithm_schema: one of {ALGORITHM_SCHEMAS}
- key_property: one short snake_case label
- complexity: asymptotic class like O(n), O(n log n), O(log n), O(mn), or O(n^2)
- bruteforce_failure: one short snake_case label
{suffix}"""
    if probe_type == "algorithm_reconstruction":
        return f"""Solve this algorithm-reconstruction probe.

Problem:
{prompt}

Return only a JSON object with exactly these fields:
- decomposition: a JSON array of short snake_case subproblem labels
- state_model: one short snake_case label
- transition: one short snake_case label
- pruning_or_ordering: one short snake_case label
- complexity: asymptotic class like O(n), O(n log n), O(n^2), O(n^3), O(nk), O(nm), or O(V+E)
- critical_edge_cases: a JSON array of short snake_case labels
{suffix}"""
    if probe_type == "repair_choice":
        return f"""Solve this flawed-plan repair probe.

Task:
{prompt}

Return only a JSON object with exactly these fields:
- bug_type: one short snake_case label
- fix_strategy: one short snake_case label
- complexity_after: asymptotic class like O(n), O(n log n), O(n^2), O(n^3), O(nk), O(nm), or O(V+E)
- rejected_fix: one short snake_case label
{suffix}"""
    if probe_type in {"core_implementation", "hard_tail_core"}:
        return f"""Solve this core-implementation probe.

Task:
{prompt}

Return only Python code. Define the requested function. Do not include markdown fences or explanation.
{suffix}"""
    if probe_type == "counterexample_debug":
        return f"""Solve this counterexample-debug probe.

Task:
{prompt}

Return only a JSON object with exactly these fields:
- is_correct: false
- counterexample: the function-call arguments as a JSON array
- failure_type: one short snake_case label
{suffix}"""
    raise ValueError(f"unsupported probe_type: {probe_type}")


def chat_completion(
    base_url: str,
    api_key: str,
    model: str,
    messages: list[dict[str, str]],
    temperature: float,
    max_tokens: int,
    timeout: float,
) -> dict[str, Any]:
    url = base_url.rstrip("/") + "/chat/completions"
    payload = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}",
        },
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def extract_content(response: dict[str, Any]) -> str:
    choices = response.get("choices") or []
    if not choices:
        return ""
    message = choices[0].get("message") or {}
    content = message.get("content")
    return content if isinstance(content, str) else ""


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--base-url", default=os.environ.get("OPENAI_BASE_URL", "http://127.0.0.1:8000/v1"))
    parser.add_argument("--api-key", default=os.environ.get("OPENAI_API_KEY", "EMPTY"))
    parser.add_argument("--model", default=os.environ.get("MODEL_NAME") or os.environ.get("OPENAI_MODEL"))
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--max-tokens", type=int, default=1024)
    parser.add_argument("--timeout", type=float, default=120.0)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--sleep", type=float, default=0.0)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument(
        "--qwen3-no-think",
        action="store_true",
        help="Append Qwen3 /no_think control text to each user prompt to reduce proxy-eval latency.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not args.model:
        raise SystemExit("Set --model or MODEL_NAME/OPENAI_MODEL.")

    done: set[str] = set()
    if args.resume and args.output.exists():
        for row in read_jsonl(args.output):
            if row.get("sample_id"):
                done.add(str(row["sample_id"]))

    samples = read_jsonl(args.dataset)
    if args.limit is not None:
        samples = samples[: args.limit]

    for index, sample in enumerate(samples):
        sample_id = str(sample["id"])
        if sample_id in done:
            continue
        messages = [
            {
                "role": "system",
                "content": "You are evaluated by a deterministic parser. Follow the requested output format exactly.",
            },
            {"role": "user", "content": build_prompt(sample, no_think=args.qwen3_no_think)},
        ]
        started = time.time()
        try:
            response = chat_completion(
                base_url=args.base_url,
                api_key=args.api_key,
                model=args.model,
                messages=messages,
                temperature=args.temperature,
                max_tokens=args.max_tokens,
                timeout=args.timeout,
            )
            answer = extract_content(response)
            error = None
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
            response = None
            answer = ""
            error = repr(exc)

        append_jsonl(
            args.output,
            {
                "sample_id": sample_id,
                "probe_type": sample["probe_type"],
                "answer": answer,
                "latency_seconds": round(time.time() - started, 3),
                "error": error,
                "model": args.model,
                "response": response,
            },
        )
        print(f"[{index + 1}/{len(samples)}] {sample_id} error={error is not None}")
        if args.sleep:
            time.sleep(args.sleep)


if __name__ == "__main__":
    main()
