#!/usr/bin/env python3
"""Run budget-aware code eval samples against an OpenAI-compatible chat server."""

from __future__ import annotations

import argparse
import json
import os
import time
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open() as f:
        return [json.loads(line) for line in f if line.strip()]


def append_jsonl(path: Path, row: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")


def build_prompt(sample: dict[str, Any], qwen3_no_think: bool) -> str:
    starter = sample.get("starter_code") or ""
    starter_block = f"\nStarter code:\n```python\n{starter}\n```\n" if starter else ""
    suffix = "\n/no_think\n" if qwen3_no_think else ""
    if sample.get("protocol") == "stdin":
        output_contract = "Return only complete Python code. Do not include markdown fences or explanation."
    else:
        function_name = (sample.get("scoring") or {}).get("function_name", "the requested function")
        output_contract = (
            f"Return only Python code defining `{function_name}`. Do not include markdown fences or explanation."
        )
    return f"""Solve this short-budget internal code evaluation task.

Task:
{sample["prompt"]}
{starter_block}
{output_contract}
{suffix}"""


def chat_completion(
    base_url: str,
    api_key: str,
    model: str,
    messages: list[dict[str, str]],
    temperature: float,
    max_tokens: int,
    timeout: float,
    disable_thinking: bool = False,
    stop: list[str] | None = None,
) -> dict[str, Any]:
    opener = urllib.request.build_opener()
    host = urllib.parse.urlparse(base_url).hostname
    if host in {"127.0.0.1", "localhost", "0.0.0.0", "::1"}:
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    payload = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    if disable_thinking:
        payload["chat_template_kwargs"] = {"enable_thinking": False}
    if stop:
        payload["stop"] = stop
    req = urllib.request.Request(
        base_url.rstrip("/") + "/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {api_key}"},
        method="POST",
    )
    with opener.open(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def extract_content(response: dict[str, Any]) -> str:
    choices = response.get("choices") or []
    if not choices:
        return ""
    message = choices[0].get("message") or {}
    content = message.get("content")
    return content if isinstance(content, str) else ""


def extract_finish_reason(response: dict[str, Any]) -> str | None:
    choices = response.get("choices") or []
    if not choices:
        return None
    value = choices[0].get("finish_reason")
    return str(value) if value is not None else None


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--base-url", default=os.environ.get("OPENAI_BASE_URL", "http://127.0.0.1:8000/v1"))
    parser.add_argument("--api-key", default=os.environ.get("OPENAI_API_KEY", "EMPTY"))
    parser.add_argument("--model", default=os.environ.get("MODEL_NAME") or os.environ.get("OPENAI_MODEL"))
    parser.add_argument("--max-tokens", type=int, default=1024)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--timeout", type=float, default=120.0)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--sleep", type=float, default=0.0)
    parser.add_argument("--workers", type=int, default=1, help="Number of concurrent request workers.")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--qwen3-no-think", action="store_true")
    parser.add_argument(
        "--disable-thinking",
        action="store_true",
        help="Pass chat_template_kwargs={enable_thinking:false}; preferred for Qwen3/vLLM when supported.",
    )
    parser.add_argument("--stop", action="append", default=None, help="Optional stop string; may be repeated.")
    return parser.parse_args()


def run_sample(index: int, total: int, sample: dict[str, Any], args: argparse.Namespace) -> dict[str, Any]:
    sample_id = str(sample["id"])
    messages = [
        {
            "role": "system",
            "content": "You are evaluated by deterministic code execution. Output only the requested final Python code.",
        },
        {"role": "user", "content": build_prompt(sample, args.qwen3_no_think)},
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
            disable_thinking=args.disable_thinking,
            stop=args.stop,
        )
        answer = extract_content(response)
        error = None
    except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
        response = {}
        answer = ""
        error = repr(exc)

    return {
        "sample_id": sample_id,
        "task_type": sample.get("task_type"),
        "protocol": sample.get("protocol"),
        "max_tokens": args.max_tokens,
        "answer": answer,
        "answer_chars": len(answer),
        "latency_seconds": round(time.time() - started, 3),
        "finish_reason": extract_finish_reason(response),
        "usage": response.get("usage", {}),
        "error": error,
        "model": args.model,
        "response": response,
        "_index": index,
        "_total": total,
    }


def main() -> None:
    args = parse_args()
    if not args.model:
        raise SystemExit("Set --model or MODEL_NAME/OPENAI_MODEL.")
    if args.workers < 1:
        raise SystemExit("--workers must be >= 1.")

    done: set[str] = set()
    if args.resume and args.output.exists():
        for row in read_jsonl(args.output):
            if row.get("sample_id") and int(row.get("max_tokens", -1)) == args.max_tokens:
                done.add(str(row["sample_id"]))

    samples = read_jsonl(args.dataset)
    if args.limit is not None:
        samples = samples[: args.limit]

    pending = [(index, sample) for index, sample in enumerate(samples) if str(sample["id"]) not in done]
    if args.workers == 1:
        for index, sample in pending:
            row = run_sample(index, len(samples), sample, args)
            index_display = int(row.pop("_index")) + 1
            total = int(row.pop("_total"))
            append_jsonl(args.output, row)
            print(
                f"[{index_display}/{total}] {row['sample_id']} budget={args.max_tokens} "
                f"error={row['error'] is not None}",
                flush=True,
            )
            if args.sleep:
                time.sleep(args.sleep)
        return

    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        futures = [executor.submit(run_sample, index, len(samples), sample, args) for index, sample in pending]
        completed = 0
        for future in as_completed(futures):
            row = future.result()
            index_display = int(row.pop("_index")) + 1
            total = int(row.pop("_total"))
            append_jsonl(args.output, row)
            completed += 1
            print(
                f"[{completed}/{len(pending)} done; item {index_display}/{total}] "
                f"{row['sample_id']} budget={args.max_tokens} error={row['error'] is not None}",
                flush=True,
            )


if __name__ == "__main__":
    main()
