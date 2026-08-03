#!/usr/bin/env python3
"""Generate solver-style <think> content for CodeRL SFT data.

This script is for the thinking-lane CodeRL data path. It reads an existing
SFT parquet dataset whose assistant answer is a single Python code block,
generates concise solver reasoning with an OpenAI-compatible API, and writes a
new dataset in this format:

<think>
solver reasoning
</think>
<answer>
```python
...
```
</answer>

Credentials are read from environment variables only:

  THINK_API_BASE_URL or OPENAI_BASE_URL
  THINK_API_KEY or OPENAI_API_KEY
  THINK_API_MODEL or OPENAI_MODEL
"""

from __future__ import annotations

import argparse
import copy
import hashlib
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


THINK_SYSTEM_PROMPT = """你在为一个 thinking-code 模型补全训练样本中的 <think> 内容。

只输出 <think> 内部文本，不要输出 <think> 标签，不要输出代码，不要输出 markdown，不要输出标题或列表。

目标风格：像解题者在写代码前的简短推理，而不是数据标注、题目点评或教学讲解。

必须满足：
- 用中文或简洁英文都可以，但保持自然、具体。
- 说明输入输出契约、核心算法、关键边界条件、复杂度。
- 必须和给定参考代码一致，不要发明另一种算法。
- 80 到 180 个中文字或 70 到 140 English words。
- 禁止出现代码片段、反引号、函数完整实现、测试样例。
- 禁止出现这些口吻：The problem requires, The solution involves, demonstrates, valuable exercise, reference solution, provided solution。
"""

SFT_SYSTEM_PROMPT = (
    "You are a helpful programming assistant. First reason about the task in <think>...</think>, "
    "then provide the final answer in <answer>...</answer>. The <think> section should contain concise "
    "solver reasoning about the algorithm, edge cases, and complexity. The <answer> section must contain "
    "exactly one complete Python solution in one markdown code block. Do not include examples, test calls, "
    "sample usage, or text after </answer>."
)

THINK_USER_SUFFIX = """\
Respond exactly in this format:
<think>
Concise solver reasoning.
</think>
<answer>
```python
# complete solution
```
</answer>"""

CODE_RE = re.compile(r"^```(?:python|py)?\s*\n(.*?)\n```$", re.DOTALL | re.IGNORECASE)
FENCE_RE = re.compile(r"```.*?```", re.DOTALL)
THINK_RE = re.compile(r"</?think>", re.IGNORECASE)
ANSWER_RE = re.compile(r"<answer>.*?</answer>", re.DOTALL | re.IGNORECASE)


def _env(name: str, fallback: str | None = None) -> str | None:
    value = os.environ.get(name)
    if value:
        return value
    return os.environ.get(fallback) if fallback else None


def _chat_url(base_url: str) -> str:
    base = base_url.rstrip("/")
    if base.endswith("/v1"):
        return f"{base}/chat/completions"
    return f"{base}/v1/chat/completions"


def _to_py(value: Any) -> Any:
    if hasattr(value, "tolist"):
        return _to_py(value.tolist())
    if isinstance(value, tuple):
        return [_to_py(item) for item in value]
    if isinstance(value, list):
        return [_to_py(item) for item in value]
    return value


def _messages(value: Any) -> list[dict[str, str]]:
    value = _to_py(value)
    while isinstance(value, list) and len(value) == 1 and isinstance(value[0], list):
        value = value[0]
    if isinstance(value, dict):
        return [dict(value)]
    if isinstance(value, list) and all(isinstance(item, dict) for item in value):
        return [dict(item) for item in value]
    raise TypeError(f"Unsupported messages value: {type(value)}")


def _strip_code_only_suffix(text: str) -> str:
    markers = [
        "Enclose your complete Python solution within delimiters as follows.",
        "Respond exactly in this format:",
    ]
    out = text.rstrip()
    for marker in markers:
        if marker in out:
            out = out.split(marker, 1)[0].rstrip()
    return out


def _patch_prompt(messages: list[dict[str, str]]) -> list[dict[str, str]]:
    patched = [dict(item) for item in messages if item.get("role") != "assistant"]
    if not patched or patched[0].get("role") != "system":
        patched.insert(0, {"role": "system", "content": SFT_SYSTEM_PROMPT})
    else:
        patched[0]["content"] = SFT_SYSTEM_PROMPT
    for message in reversed(patched):
        if message.get("role") == "user":
            base = _strip_code_only_suffix(str(message.get("content") or ""))
            message["content"] = base + "\n\n" + THINK_USER_SUFFIX
            return patched
    raise ValueError("No user message found")


def _user_problem(messages: list[dict[str, str]]) -> str:
    for message in reversed(messages):
        if message.get("role") == "user":
            return _strip_code_only_suffix(str(message.get("content") or ""))
    return ""


def _code_from_assistant(messages: list[dict[str, str]]) -> str:
    if not messages:
        raise ValueError("empty messages")
    assistant = str(messages[-1].get("content") or "")
    match = CODE_RE.match(assistant.strip())
    if not match:
        raise ValueError("assistant is not a single Python code block")
    code = match.group(1).strip()
    if "```" in code:
        raise ValueError("nested code fence")
    return code


def _hash_key(problem: str, code: str) -> str:
    h = hashlib.sha1()
    h.update(problem.encode("utf-8", errors="ignore"))
    h.update(b"\0")
    h.update(code.encode("utf-8", errors="ignore"))
    return h.hexdigest()


def _build_api_prompt(problem: str, code: str) -> str:
    return (
        "题目：\n"
        f"{problem[:5000]}\n\n"
        "参考代码：\n"
        f"```python\n{code[:5000]}\n```\n\n"
        "请只输出训练样本中 <think> 块的内容。"
    )


def _sanitize_thinking(text: str, max_chars: int) -> str:
    text = (text or "").strip()
    text = THINK_RE.sub("", text)
    text = ANSWER_RE.sub("", text)
    text = FENCE_RE.sub("", text)
    text = re.sub(r"^[-*]\s+", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    banned = re.compile(
        r"The problem requires|The solution involves|demonstrat|valuable exercise|"
        r"reference solution|provided solution|```|YOUR CODE HERE",
        re.IGNORECASE,
    )
    if banned.search(text):
        raise ValueError(f"thinking has banned phrase: {text[:160]}")
    if not text:
        raise ValueError("empty thinking")
    if len(text) > max_chars:
        text = text[:max_chars].rsplit(" ", 1)[0].strip()
    return text


def _call_api(url: str, api_key: str, model: str, problem: str, code: str, args: argparse.Namespace) -> str:
    response = requests.post(
        url,
        headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
        json={
            "model": model,
            "messages": [
                {"role": "system", "content": THINK_SYSTEM_PROMPT},
                {"role": "user", "content": _build_api_prompt(problem, code)},
            ],
            "temperature": args.temperature,
            "max_tokens": args.max_tokens,
        },
        timeout=args.timeout,
    )
    response.raise_for_status()
    content = response.json()["choices"][0]["message"]["content"]
    return _sanitize_thinking(content, max_chars=args.max_think_chars)


def _assistant_content(code: str, thinking: str) -> str:
    return f"<think>\n{thinking}\n</think>\n<answer>\n```python\n{code.strip()}\n```\n</answer>"


def _load_cache(path: Path) -> dict[str, str]:
    cache: dict[str, str] = {}
    if not path.exists():
        return cache
    with path.open() as f:
        for line in f:
            if not line.strip():
                continue
            row = json.loads(line)
            cache[str(row["key"])] = _sanitize_thinking(str(row["thinking"]), max_chars=2000)
    return cache


def _append_cache(path: Path, key: str, thinking: str, lock: Lock) -> None:
    with lock:
        with path.open("a") as f:
            f.write(json.dumps({"key": key, "thinking": thinking}, ensure_ascii=False) + "\n")


def _generate_one(
    split: str,
    idx: int,
    row: pd.Series,
    cache: dict[str, str],
    cache_path: Path,
    lock: Lock,
    args: argparse.Namespace,
    url: str,
    api_key: str,
    model: str,
) -> dict[str, Any]:
    messages = _messages(row["messages"])
    problem = _user_problem(messages)
    code = _code_from_assistant(messages)
    key = _hash_key(problem, code)
    thinking = cache.get(key)
    if thinking is None and args.cache_only:
        raise RuntimeError(f"uncached row {split}:{idx}")
    if thinking is None:
        last_error: Exception | None = None
        for attempt in range(args.retries):
            try:
                thinking = _call_api(url, api_key, model, problem, code, args)
                cache[key] = thinking
                _append_cache(cache_path, key, thinking, lock)
                break
            except Exception as exc:
                last_error = exc
                time.sleep(args.sleep * (attempt + 1))
        if thinking is None:
            raise RuntimeError(f"failed to generate {split}:{idx}: {last_error}")
        time.sleep(args.sleep)

    item = row.to_dict()
    item["messages"] = _patch_prompt(messages) + [{"role": "assistant", "content": _assistant_content(code, thinking)}]
    item["enable_thinking"] = True
    item["thinking_source"] = f"solver_api:{model}"
    item["output_style"] = "think_answer_solver"
    return item


def _process_split(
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
    lock = Lock()

    api_base = _env("THINK_API_BASE_URL", "OPENAI_BASE_URL")
    api_key = _env("THINK_API_KEY", "OPENAI_API_KEY")
    model = _env("THINK_API_MODEL", "OPENAI_MODEL")
    if not args.dry_run and not args.cache_only and (not api_base or not api_key or not model):
        raise RuntimeError("Set THINK_API_BASE_URL/THINK_API_KEY/THINK_API_MODEL or OPENAI_* equivalents.")
    url = _chat_url(api_base or "http://127.0.0.1:8000/v1")

    if args.dry_run:
        row = df.iloc[0]
        messages = _messages(row["messages"])
        print(_build_api_prompt(_user_problem(messages), _code_from_assistant(messages))[:6000])
        return

    rows_by_pos: dict[int, dict[str, Any]] = {}
    failures = 0
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        futures = {
            executor.submit(
                _generate_one,
                split,
                int(idx),
                row,
                cache,
                cache_path,
                lock,
                args,
                url,
                api_key or "",
                model or "cache",
            ): pos
            for pos, (idx, row) in enumerate(df.iterrows())
        }
        for done, future in enumerate(as_completed(futures), start=1):
            pos = futures[future]
            try:
                rows_by_pos[pos] = future.result()
            except Exception as exc:
                failures += 1
                print(f"{split}: skip failed {failures}/{args.max_failures}: {exc}", flush=True)
                if failures > args.max_failures:
                    raise
            if done % 10 == 0 or done == len(futures):
                print(f"{split}: completed {done}/{len(futures)}; kept {len(rows_by_pos)}; failures {failures}", flush=True)

    rows = [rows_by_pos[pos] for pos in sorted(rows_by_pos)]
    out = pd.DataFrame(rows)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    out.to_parquet(output_path, index=False)
    print(f"Wrote {output_path}: {len(out)} rows")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=Path("data/coderl_capability_sft_gpt4omini_n400_lcbcode_v0"))
    parser.add_argument("--output-dir", type=Path, default=Path("data/coderl_capability_sft_qwen35_think_v1"))
    parser.add_argument("--cache-dir", type=Path, default=Path("outputs/coderl_solver_thinking_cache/qwen35_v1"))
    parser.add_argument("--train-limit", type=int, default=400)
    parser.add_argument("--val-limit", type=int, default=50)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--max-tokens", type=int, default=260)
    parser.add_argument("--max-think-chars", type=int, default=900)
    parser.add_argument("--temperature", type=float, default=0.2)
    parser.add_argument("--timeout", type=float, default=120.0)
    parser.add_argument("--retries", type=int, default=3)
    parser.add_argument("--sleep", type=float, default=0.1)
    parser.add_argument("--max-failures", type=int, default=20)
    parser.add_argument("--cache-only", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.cache_dir.mkdir(parents=True, exist_ok=True)
    _process_split(
        "train",
        args.input_dir / "train.parquet",
        args.output_dir / "train.parquet",
        args.cache_dir / "train.jsonl",
        args.train_limit,
        args,
    )
    if not args.dry_run:
        _process_split(
            "validation",
            args.input_dir / "validation.parquet",
            args.output_dir / "validation.parquet",
            args.cache_dir / "validation.jsonl",
            args.val_limit,
            args,
        )


if __name__ == "__main__":
    main()
