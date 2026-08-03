#!/usr/bin/env python3
"""Build strict CodeRL protocol SFT data.

This builder is for isolating answer protocol from algorithmic ability. It does
not use Qwen SFTData anchors or rationale data. The codeonly mode trains a
neutral problem prompt to exactly one Python markdown code block.
"""

from __future__ import annotations

import argparse
import json
import random
import re
from pathlib import Path
from typing import Any, Iterable

import pandas as pd
import pyarrow.parquet as pq


SYSTEM_PROMPT_CODEONLY = (
    "You are a competitive programming assistant. Solve the problem and return exactly one complete Python "
    "solution in a single markdown code block. Do not include explanations, examples, tests, placeholders, "
    "or text after the code block."
)

USER_SUFFIX_CODEONLY = (
    "Solve the problem in Python. Return exactly one complete Python solution in a single markdown code block."
)

CODE_RE = re.compile(r"```(?:python|py)?\s*\n(.*?)\n```", re.DOTALL | re.IGNORECASE)
FORBIDDEN_RE = re.compile(
    r"###\s*(Question|Answer|Response|Format|Explanation)|#\s*YOUR CODE HERE|<answer>|</answer>",
    re.IGNORECASE,
)


def _to_py(value: Any) -> Any:
    if hasattr(value, "tolist"):
        return _to_py(value.tolist())
    if isinstance(value, tuple):
        return [_to_py(item) for item in value]
    if isinstance(value, list):
        return [_to_py(item) for item in value]
    return value


def _messages_from_any(value: Any) -> list[dict[str, str]]:
    value = _to_py(value)
    while isinstance(value, list) and len(value) == 1 and isinstance(value[0], list):
        value = value[0]
    if isinstance(value, dict):
        value = [value]
    if not isinstance(value, list):
        raise TypeError(f"Unsupported prompt value: {type(value)}")
    messages = []
    for item in value:
        if not isinstance(item, dict):
            continue
        role = str(item.get("role") or "")
        content = str(item.get("content") or "")
        if role in {"system", "user", "assistant"} and content.strip():
            messages.append({"role": role, "content": content})
    if not messages:
        raise ValueError("empty messages")
    return messages


def _first_scalar(value: Any) -> Any:
    value = _to_py(value)
    while isinstance(value, list) and len(value) == 1:
        value = value[0]
    return value


def _solution_text(value: Any) -> str:
    value = _first_scalar(value)
    if isinstance(value, str):
        return value
    if isinstance(value, list) and value:
        return _solution_text(value[0])
    return ""


def _strip_fence(solution: str) -> str:
    matches = CODE_RE.findall(solution or "")
    if matches:
        return matches[0].strip()
    return (solution or "").strip()


def _valid_code(code: str, max_code_chars: int) -> bool:
    if not code or len(code) > max_code_chars:
        return False
    lowered = code.lower()
    if "```" in code or "your code here" in lowered or "# todo" in lowered:
        return False
    if FORBIDDEN_RE.search(code):
        return False
    return True


def _clean_user_content(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"^\s*###\s*Question:\s*", "", text, flags=re.IGNORECASE)
    text = re.sub(
        r"\n\s*###\s*Format:.*?(?=\n\s*###\s*Answer:|\Z)",
        "",
        text,
        flags=re.IGNORECASE | re.DOTALL,
    )
    text = re.sub(r"\n\s*###\s*Answer:.*\Z", "", text, flags=re.IGNORECASE | re.DOTALL)
    text = re.sub(
        r"Enclose your (?:complete )?(?:Python )?solution.*?```(?:python)?\s*#.*?```",
        "",
        text,
        flags=re.IGNORECASE | re.DOTALL,
    )
    text = text.replace("# YOUR CODE HERE", "")
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _build_prompt(prompt_value: Any) -> list[dict[str, str]]:
    messages = _messages_from_any(prompt_value)
    user_parts = []
    for item in messages:
        if item["role"] == "user":
            cleaned = _clean_user_content(item["content"])
            if cleaned:
                user_parts.append(cleaned)
    if not user_parts:
        raise ValueError("no user prompt")
    user_content = "\n\n".join(user_parts).strip()
    if FORBIDDEN_RE.search(user_content):
        raise ValueError("forbidden marker in user prompt")
    user_content = f"{user_content}\n\n{USER_SUFFIX_CODEONLY}"
    return [
        {"role": "system", "content": SYSTEM_PROMPT_CODEONLY},
        {"role": "user", "content": user_content},
    ]


def _assistant_codeonly(code: str) -> str:
    return f"```python\n{code.strip()}\n```"


def _iter_parquet_rows(path: Path, columns: list[str]) -> Iterable[tuple[int, dict[str, Any]]]:
    pf = pq.ParquetFile(path)
    existing_columns = [col for col in columns if col in pf.schema_arrow.names]
    idx = 0
    for batch in pf.iter_batches(batch_size=512, columns=existing_columns):
        df = batch.to_pandas()
        for _, row in df.iterrows():
            yield idx, row.to_dict()
            idx += 1


def _sample_exec_source(path: Path, source: str, limit: int, seed: int, max_code_chars: int) -> pd.DataFrame:
    rng = random.Random(seed)
    rows: list[dict[str, Any]] = []
    seen = 0
    for idx, row in _iter_parquet_rows(path, ["prompt", "solutions", "data_source"]):
        try:
            prompt = _build_prompt(row["prompt"])
            code = _strip_fence(_solution_text(row["solutions"]))
        except Exception:
            continue
        if not _valid_code(code, max_code_chars=max_code_chars):
            continue
        assistant = _assistant_codeonly(code)
        if assistant.count("```") != 2 or FORBIDDEN_RE.search(assistant):
            continue
        seen += 1
        item = {
            "messages": prompt + [{"role": "assistant", "content": assistant}],
            "source": source,
            "source_index": int(idx),
            "lane": "protocol_v3_codeonly",
            "data_source": str(row.get("data_source", source)),
            "enable_thinking": None,
        }
        if len(rows) < limit:
            rows.append(item)
        else:
            j = rng.randrange(seen)
            if j < limit:
                rows[j] = item
    return pd.DataFrame(rows).sample(frac=1.0, random_state=seed).reset_index(drop=True)


def _audit_rows(df: pd.DataFrame) -> dict[str, Any]:
    stats = {
        "rows": int(len(df)),
        "assistant_not_single_code_block": 0,
        "forbidden_in_user": 0,
        "forbidden_in_assistant": 0,
        "assistant_text_after_code": 0,
    }
    for _, row in df.iterrows():
        messages = row["messages"]
        user_text = "\n".join(m["content"] for m in messages if m["role"] == "user")
        assistant = messages[-1]["content"]
        if assistant.count("```") != 2 or not assistant.startswith("```python\n") or not assistant.rstrip().endswith("```"):
            stats["assistant_not_single_code_block"] += 1
        if FORBIDDEN_RE.search(user_text):
            stats["forbidden_in_user"] += 1
        if FORBIDDEN_RE.search(assistant):
            stats["forbidden_in_assistant"] += 1
        end = assistant.rfind("```")
        if end >= 0 and assistant[end + 3 :].strip():
            stats["assistant_text_after_code"] += 1
    return stats


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("data/coderl_protocol_sft_v3_codeonly_n1k_v1"))
    parser.add_argument("--seed", type=int, default=20260604)
    parser.add_argument("--train-size", type=int, default=1000)
    parser.add_argument("--val-size", type=int, default=100)
    parser.add_argument("--code-rl-train", type=Path, default=Path("data/code_rl/train.parquet"))
    parser.add_argument("--kodcode-train", type=Path, default=Path("data/kodcode_coder1_refined/train.parquet"))
    parser.add_argument("--code-rl-ratio", type=float, default=0.5)
    parser.add_argument("--max-code-chars", type=int, default=12000)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    total = args.train_size + args.val_size
    n_code_rl = int(total * args.code_rl_ratio)
    n_kodcode = total - n_code_rl
    code_rl = _sample_exec_source(args.code_rl_train, "code_rl", n_code_rl, args.seed, args.max_code_chars)
    kodcode = _sample_exec_source(args.kodcode_train, "kodcode_coder1_refined", n_kodcode, args.seed + 1, args.max_code_chars)
    full = pd.concat([code_rl, kodcode], ignore_index=True)
    full = full.sample(frac=1.0, random_state=args.seed + 2).reset_index(drop=True)
    val = full.head(args.val_size).copy().reset_index(drop=True)
    train = full.iloc[args.val_size : args.val_size + args.train_size].copy().reset_index(drop=True)

    train_path = args.output_dir / "train.parquet"
    val_path = args.output_dir / "validation.parquet"
    report_path = args.output_dir / "report.json"
    review_path = args.output_dir / "review_sample.jsonl"
    train.to_parquet(train_path, index=False)
    val.to_parquet(val_path, index=False)

    report = {
        "train_rows": int(len(train)),
        "validation_rows": int(len(val)),
        "train_audit": _audit_rows(train),
        "validation_audit": _audit_rows(val),
        "lane_counts_train": train["lane"].value_counts().to_dict() if len(train) else {},
        "source_counts_train": train["source"].value_counts().to_dict() if len(train) else {},
        "args": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
    }
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    with review_path.open("w", encoding="utf-8") as f:
        for _, row in full.head(30).iterrows():
            f.write(json.dumps({"source": row["source"], "messages": row["messages"]}, ensure_ascii=False) + "\n")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
