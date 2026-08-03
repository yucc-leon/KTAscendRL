#!/usr/bin/env python3
"""Build API-labeled CodeRL capability SFT data.

This script turns existing executable code datasets into an SFT view for the
CodeRL Megatron cold-start lane. It asks an OpenAI-compatible model to label
capability/difficulty/quality and to write a concise implementation rationale
that is consistent with the reference solution.

Credentials are read from environment variables only:

  LABEL_API_BASE_URL or OPENAI_BASE_URL
  LABEL_API_KEY or OPENAI_API_KEY
  LABEL_API_MODEL or OPENAI_MODEL
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import random
import re
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from threading import Lock
from typing import Any

import pandas as pd
import requests


SYSTEM_PROMPT = """You are labeling code training data for a general code-capability SFT/RL pipeline.

You receive a programming problem and a reference accepted Python solution.
Return only one JSON object. Do not use markdown.

Labels must describe the capability being trained, not the benchmark source.
The rationale will be inserted into a model training response before the code,
so it must be useful, concise, and consistent with the reference solution.

JSON schema:
{
  "keep": true,
  "capability": "solve_algorithm",
  "difficulty": "easy|medium|hard|very_hard",
  "io_contract": "stdin_stdout|function_signature|class_method|mixed|unknown",
  "reasoning_skills": ["hash_map", "greedy"],
  "quality_score": 1,
  "risk_flags": [],
  "rationale": "3-6 concise sentences, no code, no markdown."
}

Rules:
- capability must be one of: solve_algorithm, solve_data_structure, solve_math, implementation_io,
  simulation, string_processing, graph, dynamic_programming, repair, understand, testing, unknown.
- quality_score is 1 to 5. Use 4-5 for clean generalizable data, 3 for usable but noisy,
  1-2 for malformed, ambiguous, overfit, or reference-inconsistent data.
- keep should be false if the task is not useful for a general code model, lacks a clear problem,
  has a clearly broken/reference-inconsistent solution, or is mostly benchmark artifact.
- risk_flags may include: noisy_prompt, weak_tests, missing_signature, ambiguous_io,
  reference_suspicious, benchmark_artifact, too_long, non_python, other.
- rationale must explain the algorithm/implementation plan, not say that a reference solution was provided.
- rationale must not praise or evaluate the solution. Do not write phrases such as
  "demonstrates understanding", "valuable exercise", or "strong understanding".
- rationale must not include code fences, code snippets, examples, or test calls.
"""


CODE_FENCE_RE = re.compile(r"```[a-zA-Z0-9_+-]*\s*\n(.*?)```", re.DOTALL)
JSON_OBJECT_RE = re.compile(r"\{.*\}", re.DOTALL)

THINK_ANSWER_SYSTEM_PROMPT = (
    "You are a helpful programming assistant. First write concise reasoning in <think>...</think>, "
    "then provide the final answer in <answer>...</answer>. The <think> section should focus on the "
    "algorithm, implementation plan, and edge cases. The <answer> section must contain exactly one "
    "complete Python solution in one markdown code block. Do not include examples, test calls, sample "
    "usage, or text after </answer>."
)

LCB_CODE_SYSTEM_PROMPT = (
    "You are a competitive programming assistant. Return exactly one complete Python solution in a "
    "single markdown code block. Do not include explanations, examples, test calls, sample usage, "
    "or text after the code block."
)

THINK_ANSWER_USER_SUFFIX = """\
Respond exactly in this format:
<think>
Concise algorithm reasoning and edge-case checks.
</think>
<answer>
```python
# complete solution
```
</answer>"""

LCB_CODE_USER_SUFFIX = """\
Enclose your complete Python solution within delimiters as follows.
```python
# complete solution
```"""

CAPABILITIES = {
    "solve_algorithm",
    "solve_data_structure",
    "solve_math",
    "implementation_io",
    "simulation",
    "string_processing",
    "graph",
    "dynamic_programming",
    "repair",
    "understand",
    "testing",
    "unknown",
}
Difficulties = {"easy", "medium", "hard", "very_hard"}
IO_CONTRACTS = {"stdin_stdout", "function_signature", "class_method", "mixed", "unknown"}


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


def _first_scalar(value: Any) -> Any:
    while hasattr(value, "__len__") and not isinstance(value, (str, bytes, dict)) and len(value) == 1:
        value = value[0]
    return value


def _messages_from_prompt(value: Any) -> list[dict[str, str]]:
    value = _first_scalar(value)
    if hasattr(value, "tolist"):
        return _messages_from_prompt(value.tolist())
    if isinstance(value, dict):
        return [copy.deepcopy(value)]
    if isinstance(value, list):
        return [dict(item) for item in value]
    raise TypeError(f"Unsupported prompt type: {type(value)}")


def _solution_text(value: Any) -> str:
    value = _first_scalar(value)
    if hasattr(value, "tolist"):
        return _solution_text(value.tolist())
    if isinstance(value, str):
        return value
    if isinstance(value, list) and value:
        return _solution_text(value[0])
    return ""


def _strip_fence(solution: str) -> str:
    matches = CODE_FENCE_RE.findall(solution or "")
    if matches:
        return matches[0].strip()
    return (solution or "").strip()


def _problem_text(messages: list[dict[str, str]]) -> str:
    for message in messages:
        if message.get("role") == "user":
            return str(message.get("content") or "").strip()
    return ""


def _hash_text(*parts: str) -> str:
    h = hashlib.sha1()
    for part in parts:
        h.update(part.encode("utf-8", errors="ignore"))
        h.update(b"\0")
    return h.hexdigest()


def _source_family(data_source: str, source: str) -> str:
    value = (data_source or source or "").lower()
    if "lc2k" in value or "leetcode" in value:
        return "leetcode"
    if "kodcode" in value:
        return "kodcode"
    if "taco" in value:
        return "taco"
    if "apps" in value:
        return "apps"
    if "contest" in value or "codeforces" in value:
        return "contest"
    return value or "unknown"


def _build_api_prompt(problem: str, code: str, source_family: str) -> str:
    return (
        f"Source family: {source_family}\n\n"
        "Programming problem:\n"
        f"{problem[:9000]}\n\n"
        "Reference accepted Python solution:\n"
        f"```python\n{code[:9000]}\n```\n\n"
        "Return the JSON label object only."
    )


def _extract_json(text: str) -> dict[str, Any]:
    raw = (text or "").strip()
    if raw.startswith("```"):
        raw = re.sub(r"^```(?:json)?\s*", "", raw)
        raw = re.sub(r"\s*```$", "", raw).strip()
    match = JSON_OBJECT_RE.search(raw)
    if match:
        raw = match.group(0)
    data = json.loads(raw)
    if not isinstance(data, dict):
        raise ValueError("label response is not a JSON object")
    return data


def _clean_label(data: dict[str, Any]) -> dict[str, Any]:
    capability = str(data.get("capability") or "unknown").strip()
    difficulty = str(data.get("difficulty") or "medium").strip()
    io_contract = str(data.get("io_contract") or "unknown").strip()
    if capability not in CAPABILITIES:
        capability = "unknown"
    if difficulty not in Difficulties:
        difficulty = "medium"
    if io_contract not in IO_CONTRACTS:
        io_contract = "unknown"

    skills = data.get("reasoning_skills") or []
    if not isinstance(skills, list):
        skills = [str(skills)]
    skills = [re.sub(r"[^a-zA-Z0-9_+-]", "_", str(item).strip().lower()) for item in skills if str(item).strip()]
    skills = [item for item in skills if item and item != "unknown"][:8]

    flags = data.get("risk_flags") or []
    if not isinstance(flags, list):
        flags = [str(flags)]
    flags = [re.sub(r"[^a-zA-Z0-9_+-]", "_", str(item).strip().lower()) for item in flags if str(item).strip()]
    flags = [item for item in flags if item][:8]

    try:
        quality = int(data.get("quality_score", 3))
    except Exception:
        quality = 3
    quality = max(1, min(5, quality))

    rationale = str(data.get("rationale") or "").strip()
    rationale = re.sub(r"<\/?think>", "", rationale, flags=re.IGNORECASE)
    rationale = re.sub(r"<answer>.*?</answer>", "", rationale, flags=re.IGNORECASE | re.DOTALL)
    rationale = re.sub(r"```.*?```", "", rationale, flags=re.DOTALL).strip()
    rationale = re.sub(r"\s+", " ", rationale).strip()
    sentences = [item.strip(" ,;") for item in re.split(r"(?<=[.!?])\s+", rationale) if item.strip(" ,;")]
    meta_patterns = re.compile(
        r"demonstrat|valuable exercise|strong understanding|clear understanding|"
        r"fundamental algorithmic skills|suitable for beginners|this problem tests",
        re.IGNORECASE,
    )
    filtered = [sentence for sentence in sentences if not meta_patterns.search(sentence)]
    rationale = " ".join(filtered).strip()
    if len(rationale) > 1200:
        rationale = rationale[:1200].rsplit(" ", 1)[0].strip()
    if not rationale:
        raise ValueError("empty rationale")

    return {
        "keep": bool(data.get("keep", True)),
        "capability": capability,
        "difficulty": difficulty,
        "io_contract": io_contract,
        "reasoning_skills": skills,
        "quality_score": quality,
        "risk_flags": flags,
        "rationale": rationale,
    }


def _call_api(url: str, api_key: str, model: str, problem: str, code: str, source_family: str, args: argparse.Namespace) -> dict[str, Any]:
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": _build_api_prompt(problem, code, source_family)},
        ],
        "temperature": args.temperature,
        "max_tokens": args.max_tokens,
    }
    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
    response = requests.post(url, headers=headers, json=payload, timeout=args.timeout)
    response.raise_for_status()
    content = response.json()["choices"][0]["message"]["content"]
    return _clean_label(_extract_json(content))


def _append_suffix(messages: list[dict[str, str]], output_style: str) -> list[dict[str, str]]:
    patched = copy.deepcopy(messages)
    if output_style == "think_answer":
        system_prompt = THINK_ANSWER_SYSTEM_PROMPT
        user_suffix = THINK_ANSWER_USER_SUFFIX
    elif output_style == "lcb_code":
        system_prompt = LCB_CODE_SYSTEM_PROMPT
        user_suffix = LCB_CODE_USER_SUFFIX
    else:
        raise ValueError(f"unsupported output_style={output_style}")

    if not patched or patched[0].get("role") != "system":
        patched.insert(0, {"role": "system", "content": system_prompt})
    for message in reversed(patched):
        if message.get("role") == "user":
            content = str(message.get("content") or "").rstrip()
            if "Respond exactly in this format:" not in content and "Enclose your complete Python solution" not in content:
                message["content"] = content + "\n\n" + user_suffix
            return patched
    raise ValueError("no user message found")


def _assistant_response(code: str, rationale: str, output_style: str) -> str:
    if output_style == "think_answer":
        return f"<think>\n{rationale.strip()}\n</think>\n<answer>\n```python\n{code.strip()}\n```\n</answer>"
    if output_style == "lcb_code":
        return f"```python\n{code.strip()}\n```"
    raise ValueError(f"unsupported output_style={output_style}")


def _load_source(path: Path, source: str, source_limit: int, max_code_chars: int) -> list[dict[str, Any]]:
    df = pd.read_parquet(path)
    if source_limit > 0:
        df = df.sample(n=min(source_limit, len(df)), random_state=20260603)
    rows: list[dict[str, Any]] = []
    for idx, row in df.iterrows():
        try:
            messages = _messages_from_prompt(row["prompt"])
            problem = _problem_text(messages)
            code = _strip_fence(_solution_text(row["solutions"]))
        except Exception:
            continue
        if not problem or not code or "```" in code or len(code) > max_code_chars:
            continue
        data_source = str(row.get("data_source", source))
        family = _source_family(data_source, source)
        rows.append(
            {
                "key": _hash_text(problem, code),
                "source": source,
                "source_index": int(idx),
                "data_source": data_source,
                "source_family": family,
                "prompt_messages": messages,
                "problem": problem,
                "code": code,
            }
        )
    return rows


def _load_cache(path: Path) -> dict[str, dict[str, Any]]:
    cache: dict[str, dict[str, Any]] = {}
    if not path.exists():
        return cache
    with path.open() as f:
        for line in f:
            if not line.strip():
                continue
            row = json.loads(line)
            cache[str(row["key"])] = _clean_label(dict(row["label"]))
    return cache


def _append_cache(path: Path, key: str, label: dict[str, Any], lock: Lock) -> None:
    with lock:
        with path.open("a") as f:
            f.write(json.dumps({"key": key, "label": label}, ensure_ascii=False) + "\n")


def _label_one(row: dict[str, Any], cache: dict[str, dict[str, Any]], cache_path: Path, lock: Lock, args: argparse.Namespace, url: str, api_key: str, model: str) -> dict[str, Any]:
    label = cache.get(row["key"])
    if label is None and args.cache_only:
        raise RuntimeError(f"uncached sample {row['source']}:{row['source_index']}")
    if label is None:
        last_error: Exception | None = None
        for attempt in range(args.retries):
            try:
                label = _call_api(url, api_key, model, row["problem"], row["code"], row["source_family"], args)
                cache[row["key"]] = label
                _append_cache(cache_path, row["key"], label, lock)
                break
            except Exception as exc:
                last_error = exc
                time.sleep(args.sleep * (attempt + 1))
        if label is None:
            raise RuntimeError(f"failed to label {row['source']}:{row['source_index']}: {last_error}")
        time.sleep(args.sleep)
    out = dict(row)
    out["label"] = label
    return out


def _build_sft_row(row: dict[str, Any], output_style: str) -> dict[str, Any]:
    label = row["label"]
    messages = _append_suffix(row["prompt_messages"], output_style=output_style)
    messages = messages + [
        {"role": "assistant", "content": _assistant_response(row["code"], label["rationale"], output_style=output_style)}
    ]
    return {
        "messages": messages,
        "source": row["source"],
        "source_index": row["source_index"],
        "data_source": row["data_source"],
        "source_family": row["source_family"],
        "capability": label["capability"],
        "difficulty": label["difficulty"],
        "io_contract": label["io_contract"],
        "reasoning_skills": label["reasoning_skills"],
        "quality_score": label["quality_score"],
        "risk_flags": label["risk_flags"],
        "enable_thinking": output_style == "think_answer",
        "thinking_source": "api_label_rationale" if output_style == "think_answer" else "none",
        "output_style": output_style,
    }


def _review_row(row: dict[str, Any]) -> dict[str, Any]:
    label = row["label"]
    return {
        "source": row["source"],
        "source_index": row["source_index"],
        "data_source": row["data_source"],
        "source_family": row["source_family"],
        "problem_preview": row["problem"][:800],
        "code_preview": row["code"][:800],
        "label": label,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kodcode-train", type=Path, default=Path("data/kodcode_coder1_refined/train.parquet"))
    parser.add_argument("--code-rl-train", type=Path, default=Path("data/code_rl/train.parquet"))
    parser.add_argument("--output-dir", type=Path, default=Path("data/coderl_capability_sft_qwen35_v0"))
    parser.add_argument("--cache-path", type=Path, default=Path("outputs/coderl_capability_label_cache/qwen35_v0.jsonl"))
    parser.add_argument("--train-size", type=int, default=1000)
    parser.add_argument("--val-size", type=int, default=100)
    parser.add_argument("--source-limit", type=int, default=0)
    parser.add_argument("--oversample-factor", type=float, default=1.1)
    parser.add_argument("--min-quality", type=int, default=3)
    parser.add_argument("--max-code-chars", type=int, default=12000)
    parser.add_argument("--output-style", choices=["think_answer", "lcb_code"], default="think_answer")
    parser.add_argument("--seed", type=int, default=20260603)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--max-tokens", type=int, default=360)
    parser.add_argument("--temperature", type=float, default=0.1)
    parser.add_argument("--timeout", type=float, default=90.0)
    parser.add_argument("--retries", type=int, default=3)
    parser.add_argument("--sleep", type=float, default=0.1)
    parser.add_argument("--max-failures", type=int, default=50)
    parser.add_argument("--cache-only", action="store_true", help="Use existing label cache only; skip uncached rows.")
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    args.cache_path.parent.mkdir(parents=True, exist_ok=True)

    api_base = _env("LABEL_API_BASE_URL", "OPENAI_BASE_URL")
    api_key = _env("LABEL_API_KEY", "OPENAI_API_KEY")
    model = _env("LABEL_API_MODEL", "OPENAI_MODEL")
    if not args.dry_run and (not api_base or not api_key or not model):
        raise RuntimeError("Set LABEL_API_BASE_URL/LABEL_API_KEY/LABEL_API_MODEL or OPENAI_* equivalents.")
    url = _chat_url(api_base or "http://127.0.0.1:8000/v1")

    rows = []
    rows.extend(_load_source(args.kodcode_train, "kodcode_coder1_refined", args.source_limit, args.max_code_chars))
    rows.extend(_load_source(args.code_rl_train, "code_rl", args.source_limit, args.max_code_chars))
    dedup: dict[str, dict[str, Any]] = {}
    for row in rows:
        dedup.setdefault(row["key"], row)
    rows = list(dedup.values())
    random.Random(args.seed).shuffle(rows)

    target = args.train_size + args.val_size
    candidate_count = max(target, int(target * max(args.oversample_factor, 1.0)))
    rows = rows[:candidate_count]

    if args.dry_run:
        row = rows[0]
        print(_build_api_prompt(row["problem"], row["code"], row["source_family"])[:4000])
        return

    cache = _load_cache(args.cache_path)
    labeled: list[dict[str, Any]] = []
    lock = Lock()
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        futures = [
            executor.submit(_label_one, row, cache, args.cache_path, lock, args, url, api_key or "", model or "")
            for row in rows
        ]
        failures = 0
        for i, future in enumerate(as_completed(futures), start=1):
            try:
                item = future.result()
            except Exception as exc:
                failures += 1
                print(f"skip failed sample {failures}/{args.max_failures}: {exc}")
                if failures > args.max_failures:
                    raise
                continue
            label = item["label"]
            if label["keep"] and label["quality_score"] >= args.min_quality and label["capability"] != "unknown":
                labeled.append(item)
            if i % 25 == 0 or i == len(futures):
                print(f"labeled {i}/{len(futures)}; kept {len(labeled)}; failures {failures}")
            if len(labeled) >= target:
                break

    if len(labeled) < target:
        raise RuntimeError(f"Only kept {len(labeled)} rows, need {target}. Lower --min-quality or increase source size.")

    random.Random(args.seed + 1).shuffle(labeled)
    train_rows = labeled[: args.train_size]
    val_rows = labeled[args.train_size : args.train_size + args.val_size]

    train = pd.DataFrame([_build_sft_row(row, args.output_style) for row in train_rows])
    val = pd.DataFrame([_build_sft_row(row, args.output_style) for row in val_rows])
    train.to_parquet(args.output_dir / "train.parquet", index=False)
    val.to_parquet(args.output_dir / "validation.parquet", index=False)

    review_rows = [_review_row(row) for row in labeled[: min(50, len(labeled))]]
    with (args.output_dir / "review_sample.jsonl").open("w") as f:
        for row in review_rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    report = {
        "train_rows": len(train),
        "validation_rows": len(val),
        "model": model,
        "min_quality": args.min_quality,
        "output_style": args.output_style,
        "train_source_family": train["source_family"].value_counts().to_dict(),
        "train_capability": train["capability"].value_counts().to_dict(),
        "train_difficulty": train["difficulty"].value_counts().to_dict(),
        "train_io_contract": train["io_contract"].value_counts().to_dict(),
        "validation_source_family": val["source_family"].value_counts().to_dict(),
        "validation_capability": val["capability"].value_counts().to_dict(),
        "validation_difficulty": val["difficulty"].value_counts().to_dict(),
    }
    (args.output_dir / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
