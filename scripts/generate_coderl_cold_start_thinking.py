#!/usr/bin/env python3
"""Generate concise thinking rationales for CodeRL cold-start SFT data.

This reads protocol SFT parquet files that already contain prompt + reference
solution, asks an OpenAI-compatible API to explain the reference solution, and
writes a new parquet dataset with the generated rationale inside <think>.

Credentials are read from environment variables and are never written to the
output data:

  THINK_API_BASE_URL or OPENAI_BASE_URL
  THINK_API_KEY or OPENAI_API_KEY
  THINK_API_MODEL or OPENAI_MODEL
"""

from __future__ import annotations

import argparse
import json
import os
import re
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from threading import Lock
from typing import Any

import pandas as pd
import requests


ANSWER_CODE_RE = re.compile(r"<answer>\s*```(?:python|py)?\s*\n(.*?)\n```\s*</answer>", re.DOTALL | re.IGNORECASE)
THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
ANSWER_RE = re.compile(r"(<answer>.*?</answer>)", re.DOTALL | re.IGNORECASE)

SYSTEM_PROMPT = """You write concise implementation rationales for programming solutions.

You will receive a programming problem and a reference accepted Python solution.
Explain the algorithm implemented by the reference solution. The rationale must be consistent with that solution.

Rules:
- Do not include code.
- Do not include examples, tests, or sample usage.
- Do not mention that you were given a reference solution.
- Do not use markdown headings or bullet lists.
- Keep it concise: 3 to 6 sentences, under 180 tokens.
"""


def _env(name: str, fallback: str | None = None) -> str | None:
    value = os.environ.get(name)
    if value:
        return value
    return os.environ.get(fallback) if fallback else None


def _chat_completions_url(base_url: str) -> str:
    base = base_url.rstrip("/")
    if base.endswith("/v1"):
        return f"{base}/chat/completions"
    return f"{base}/v1/chat/completions"


def _messages_to_list(value: Any) -> list[dict[str, str]]:
    if hasattr(value, "tolist"):
        value = value.tolist()
    return [dict(item) for item in value]


def _user_problem(messages: list[dict[str, str]]) -> str:
    for message in messages:
        if message.get("role") == "user":
            content = str(message.get("content") or "")
            return content.split("Respond exactly in this format:")[0].strip()
    return ""


def _reference_code(messages: list[dict[str, str]]) -> str:
    assistant = messages[-1].get("content", "") if messages else ""
    match = ANSWER_CODE_RE.search(assistant)
    if not match:
        raise ValueError("assistant answer does not contain one Python code block")
    return match.group(1).strip()


def _sanitize_thinking(text: str, max_chars: int) -> str:
    text = (text or "").strip()
    text = re.sub(r"^```[a-zA-Z0-9_+-]*\s*", "", text)
    text = re.sub(r"```$", "", text).strip()
    text = THINK_RE.sub("", text)
    text = ANSWER_RE.sub("", text)
    text = re.sub(r"\s+", " ", text).strip()
    if "```" in text:
        raise ValueError("rationale contains code fence")
    if not text:
        raise ValueError("empty rationale")
    return text[:max_chars].strip()


def _build_user_prompt(problem: str, code: str) -> str:
    return (
        "Programming problem:\n"
        f"{problem}\n\n"
        "Reference accepted Python solution:\n"
        f"```python\n{code}\n```\n\n"
        "Write only the concise implementation rationale."
    )


def _call_api(
    url: str,
    api_key: str,
    model: str,
    problem: str,
    code: str,
    timeout: float,
    max_tokens: int,
    temperature: float,
) -> str:
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": _build_user_prompt(problem, code)},
        ],
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
    response = requests.post(url, headers=headers, json=payload, timeout=timeout)
    response.raise_for_status()
    data = response.json()
    return data["choices"][0]["message"]["content"]


def _replace_thinking(messages: list[dict[str, str]], thinking: str) -> list[dict[str, str]]:
    patched = [dict(item) for item in messages]
    assistant = str(patched[-1].get("content") or "")
    answer_match = ANSWER_RE.search(assistant)
    if not answer_match:
        raise ValueError("missing <answer> block")
    patched[-1]["content"] = f"<think>\n{thinking}\n</think>\n{answer_match.group(1)}"
    return patched


def _load_cache(cache_path: Path) -> dict[str, str]:
    cache: dict[str, str] = {}
    if not cache_path.exists():
        return cache
    with cache_path.open() as f:
        for line in f:
            if not line.strip():
                continue
            row = json.loads(line)
            cache[str(row["key"])] = str(row["thinking"])
    return cache


def _append_cache(cache_path: Path, key: str, thinking: str, lock: Lock | None = None) -> None:
    if lock is not None:
        with lock:
            _append_cache(cache_path, key, thinking, lock=None)
        return
    with cache_path.open("a") as f:
        f.write(json.dumps({"key": key, "thinking": thinking}, ensure_ascii=False) + "\n")


def _generate_one(
    split: str,
    idx: int,
    row: pd.Series,
    cache: dict[str, str],
    cache_path: Path,
    cache_lock: Lock,
    args: argparse.Namespace,
    url: str,
    api_key: str,
    model: str,
) -> dict[str, Any]:
    key = f"{split}:{idx}"
    messages = _messages_to_list(row["messages"])
    problem = _user_problem(messages)
    code = _reference_code(messages)

    thinking = cache.get(key)
    if thinking is None:
        last_error: Exception | None = None
        for attempt in range(args.retries):
            try:
                raw = _call_api(
                    url=url,
                    api_key=api_key,
                    model=model,
                    problem=problem,
                    code=code,
                    timeout=args.timeout,
                    max_tokens=args.max_tokens,
                    temperature=args.temperature,
                )
                thinking = _sanitize_thinking(raw, max_chars=args.max_think_chars)
                cache[key] = thinking
                _append_cache(cache_path, key, thinking, lock=cache_lock)
                break
            except Exception as exc:
                last_error = exc
                time.sleep(args.sleep * (attempt + 1))
        if thinking is None:
            raise RuntimeError(f"Failed to generate thinking for {key}: {last_error}")
        time.sleep(args.sleep)

    item = row.to_dict()
    item["messages"] = _replace_thinking(messages, thinking)
    item["enable_thinking"] = True
    item["thinking_source"] = "api"
    return item


def process_split(
    split: str,
    input_path: Path,
    output_path: Path,
    cache_path: Path,
    limit: int,
    args: argparse.Namespace,
) -> None:
    df = pd.read_parquet(input_path)
    if limit > 0:
        df = df.head(limit).copy()
    cache = _load_cache(cache_path)

    api_base = _env("THINK_API_BASE_URL", "OPENAI_BASE_URL")
    api_key = _env("THINK_API_KEY", "OPENAI_API_KEY")
    model = _env("THINK_API_MODEL", "OPENAI_MODEL")
    if not args.dry_run and (not api_base or not api_key or not model):
        raise RuntimeError("Set THINK_API_BASE_URL/THINK_API_KEY/THINK_API_MODEL or OPENAI_* equivalents.")

    url = _chat_completions_url(api_base or "http://127.0.0.1:8000/v1")
    if args.dry_run:
        row = df.iloc[0]
        messages = _messages_to_list(row["messages"])
        problem = _user_problem(messages)
        code = _reference_code(messages)
        print("=== API prompt preview ===")
        print(_build_user_prompt(problem, code)[:4000])
        print("=== end preview ===")
        return

    cache_lock = Lock()
    rows_by_pos: dict[int, dict[str, Any]] = {}
    if args.workers <= 1:
        for pos, (idx, row) in enumerate(df.iterrows()):
            rows_by_pos[pos] = _generate_one(
                split,
                int(idx),
                row,
                cache,
                cache_path,
                cache_lock,
                args,
                url,
                api_key or "",
                model or "",
            )
    else:
        with ThreadPoolExecutor(max_workers=args.workers) as executor:
            futures = {
                executor.submit(
                    _generate_one,
                    split,
                    int(idx),
                    row,
                    cache,
                    cache_path,
                    cache_lock,
                    args,
                    url,
                    api_key or "",
                    model or "",
                ): pos
                for pos, (idx, row) in enumerate(df.iterrows())
            }
            completed = 0
            for future in as_completed(futures):
                pos = futures[future]
                rows_by_pos[pos] = future.result()
                completed += 1
                if completed % 10 == 0 or completed == len(futures):
                    print(f"{split}: completed {completed}/{len(futures)}")

    rows = [rows_by_pos[pos] for pos in sorted(rows_by_pos)]

    out = pd.DataFrame(rows)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    out.to_parquet(output_path, index=False)
    print(f"Wrote {output_path}: {len(out)} rows")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=Path("data/coderl_cold_start_sft"))
    parser.add_argument("--output-dir", type=Path, default=Path("data/coderl_cold_start_sft_api_think"))
    parser.add_argument("--cache-dir", type=Path, default=Path("outputs/coderl_cold_start_thinking_cache"))
    parser.add_argument("--train-limit", type=int, default=500)
    parser.add_argument("--val-limit", type=int, default=50)
    parser.add_argument("--max-tokens", type=int, default=220)
    parser.add_argument("--max-think-chars", type=int, default=1200)
    parser.add_argument("--temperature", type=float, default=0.2)
    parser.add_argument("--timeout", type=float, default=120.0)
    parser.add_argument("--retries", type=int, default=3)
    parser.add_argument("--sleep", type=float, default=0.2)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.cache_dir.mkdir(parents=True, exist_ok=True)
    process_split(
        "train",
        args.input_dir / "train.parquet",
        args.output_dir / "train.parquet",
        args.cache_dir / "train.jsonl",
        args.train_limit,
        args,
    )
    if not args.dry_run:
        process_split(
            "validation",
            args.input_dir / "validation.parquet",
            args.output_dir / "validation.parquet",
            args.cache_dir / "validation.jsonl",
            args.val_limit,
            args,
        )


if __name__ == "__main__":
    main()
