#!/usr/bin/env python3
"""Build a larger Qwen-SFTData code-instruction mix for CodeRL cold start.

This is intentionally stronger than the n1k protocol pilots. It uses filtered
Python code-instruction rows from Qwen3 SFTData as the dominant lane, with a
smaller strict executable Python lane from local CodeRL/KodCode data.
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
FENCE_RE = re.compile(r"```")
FORBIDDEN_RE = re.compile(
    r"###|#\s*YOUR CODE HERE|YOUR CODE HERE|<think>|</think>|<answer>|</answer>|TODO",
    re.IGNORECASE,
)

TASK_MARKERS = (
    "python",
    "leetcode",
    "algorithm",
    "coding problem",
    "programming",
    "solve",
    "implement",
    "function",
    "class",
    "array",
    "string",
    "tree",
    "graph",
    "input",
    "output",
    "constraints",
)

WEAK_TOPICS = (
    "google cloud",
    "storage bucket",
    "sql query",
    "bash",
    "docker",
    "kubernetes",
)

BAD_QWEN_CODE_PATTERNS = re.compile(
    r"example usage|sample usage|示例用法|示例代码|测试代码|"
    r"if you want|you can call|this function|这个函数|下面是|以下是",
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


def _jsonable(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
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
    text = text.replace("# YOUR CODE HERE", "")
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _build_strict_prompt(prompt_value: Any) -> list[dict[str, str]]:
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
        raise ValueError("forbidden marker in strict user prompt")
    return [
        {"role": "system", "content": SYSTEM_PROMPT_CODEONLY},
        {"role": "user", "content": f"{user_content}\n\n{USER_SUFFIX_CODEONLY}"},
    ]


def _assistant_codeonly(code: str) -> str:
    return f"```python\n{code.strip()}\n```"


def _valid_code(code: str, max_code_chars: int) -> bool:
    if not code or len(code) > max_code_chars:
        return False
    if "```" in code or FORBIDDEN_RE.search(code):
        return False
    return True


def _extract_python_code(text: str) -> str:
    matches = CODE_RE.findall(text or "")
    if not matches:
        return ""
    # Qwen SFTData often appends explanations after the code block. Keep only
    # the code span that is most likely to be the actual solution.
    return max((match.strip() for match in matches), key=len, default="")


def _build_qwen_codeonly_messages(messages: list[dict[str, str]], max_code_chars: int) -> list[dict[str, str]] | None:
    user_parts = []
    for item in messages[:-1]:
        if item.get("role") == "user":
            cleaned = _clean_user_content(item["content"])
            if cleaned:
                user_parts.append(cleaned)
    if not user_parts:
        return None

    user_content = "\n\n".join(user_parts).strip()
    assistant = messages[-1]["content"]
    code = _extract_python_code(assistant)
    if not _valid_code(code, max_code_chars=max_code_chars):
        return None
    if BAD_QWEN_CODE_PATTERNS.search(code):
        return None
    if FORBIDDEN_RE.search(user_content):
        return None

    return [
        {"role": "system", "content": SYSTEM_PROMPT_CODEONLY},
        {"role": "user", "content": f"{user_content}\n\n{USER_SUFFIX_CODEONLY}"},
        {"role": "assistant", "content": _assistant_codeonly(code)},
    ]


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
            prompt = _build_strict_prompt(row["prompt"])
            code = _strip_fence(_solution_text(row["solutions"]))
        except Exception:
            continue
        if not _valid_code(code, max_code_chars=max_code_chars):
            continue
        assistant = _assistant_codeonly(code)
        seen += 1
        item = {
            "messages": prompt + [{"role": "assistant", "content": assistant}],
            "source": source,
            "source_index": int(idx),
            "lane": "strict_exec_code",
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


def _iter_jsonl(path: Path) -> Iterable[tuple[int, dict[str, Any]]]:
    with path.open("r", encoding="utf-8", errors="ignore") as f:
        for idx, line in enumerate(f):
            line = line.strip()
            if not line:
                continue
            try:
                yield idx, json.loads(line)
            except Exception:
                continue


def _session_to_messages(row: dict[str, Any]) -> list[dict[str, str]]:
    if isinstance(row.get("messages"), list):
        messages = [dict(item) for item in row["messages"] if isinstance(item, dict)]
    else:
        messages = []
        system = str(row.get("system") or "").strip()
        if system:
            messages.append({"role": "system", "content": system})
        for turn in row.get("session") or []:
            if not isinstance(turn, dict):
                continue
            query = str(turn.get("query") or "").strip()
            response = str(turn.get("response") or "").strip()
            if query:
                messages.append({"role": "user", "content": query})
            if response:
                messages.append({"role": "assistant", "content": response})
    return [
        {"role": str(item.get("role") or ""), "content": str(item.get("content") or "")}
        for item in messages
        if item.get("role") in {"system", "user", "assistant"} and str(item.get("content") or "").strip()
    ]


def _looks_like_qwen_python_code(messages: list[dict[str, str]], max_chars: int, max_fences: int) -> bool:
    if len(messages) < 2 or messages[-1].get("role") != "assistant":
        return False
    user_text = "\n".join(item["content"] for item in messages if item.get("role") == "user")
    assistant = messages[-1]["content"]
    text = f"{user_text}\n{assistant}"
    user_lower = user_text.lower()
    assistant_lower = assistant.lower()
    if len(text) > max_chars:
        return False
    if "```python" not in assistant_lower:
        return False
    if FENCE_RE.findall(assistant) and assistant.count("```") > max_fences:
        return False
    if FORBIDDEN_RE.search(user_text) or FORBIDDEN_RE.search(assistant):
        return False
    if not any(marker in user_lower for marker in TASK_MARKERS):
        return False
    if any(topic in user_lower for topic in WEAK_TOPICS):
        return False
    return True


def _sample_qwen_code(
    paths: list[Path],
    limit: int,
    seed: int,
    max_chars: int,
    max_fences: int,
    max_code_chars: int,
    normalize: bool,
) -> pd.DataFrame:
    rng = random.Random(seed)
    rows: list[dict[str, Any]] = []
    seen = 0
    accepted_by_file: dict[str, int] = {}
    for path in paths:
        if not path.exists():
            continue
        for idx, row in _iter_jsonl(path):
            messages = _session_to_messages(row)
            if not _looks_like_qwen_python_code(messages, max_chars=max_chars, max_fences=max_fences):
                continue
            if normalize:
                normalized = _build_qwen_codeonly_messages(messages, max_code_chars=max_code_chars)
                if normalized is None:
                    continue
                messages = normalized
            seen += 1
            accepted_by_file[path.name] = accepted_by_file.get(path.name, 0) + 1
            item = {
                "messages": messages,
                "source": f"qwen_sft:{path.name}",
                "source_index": int(idx),
                "lane": "qwen_python_code_normalized" if normalize else "qwen_python_code",
                "data_source": str(row.get("source") or f"qwen_sft:{path.stem}"),
                "enable_thinking": None,
            }
            if len(rows) < limit:
                rows.append(item)
            else:
                j = rng.randrange(seen)
                if j < limit:
                    rows[j] = item
    df = pd.DataFrame(rows)
    if not df.empty:
        df = df.sample(frac=1.0, random_state=seed).reset_index(drop=True)
    df.attrs["accepted_by_file"] = accepted_by_file
    df.attrs["accepted_total"] = seen
    return df


def _split_train_val(df: pd.DataFrame, val_size: int, seed: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    if df.empty:
        return df, df
    df = df.sample(frac=1.0, random_state=seed).reset_index(drop=True)
    val = df.head(min(val_size, len(df))).copy()
    train = df.iloc[len(val) :].copy()
    return train.reset_index(drop=True), val.reset_index(drop=True)


def _audit_rows(df: pd.DataFrame) -> dict[str, Any]:
    stats: dict[str, Any] = {
        "rows": int(len(df)),
        "forbidden_in_user": 0,
        "forbidden_in_assistant": 0,
        "assistant_has_python_fence": 0,
        "assistant_starts_with_python_fence": 0,
        "assistant_single_fence_block": 0,
        "assistant_fence_count_hist": {},
        "marker_counts": {},
    }
    markers = ["###", "# YOUR CODE HERE", "YOUR CODE HERE", "<think>", "<answer>", "### Response", "### Answer"]
    fence_hist: dict[str, int] = {}
    marker_counts = {marker: 0 for marker in markers}
    for _, row in df.iterrows():
        messages = row["messages"]
        user_text = "\n".join(m["content"] for m in messages if m["role"] == "user")
        assistant = messages[-1]["content"]
        if FORBIDDEN_RE.search(user_text):
            stats["forbidden_in_user"] += 1
        if FORBIDDEN_RE.search(assistant):
            stats["forbidden_in_assistant"] += 1
        if "```python" in assistant.lower():
            stats["assistant_has_python_fence"] += 1
        if assistant.lstrip().lower().startswith("```python"):
            stats["assistant_starts_with_python_fence"] += 1
        if assistant.count("```") == 2 and assistant.lstrip().lower().startswith("```python"):
            stats["assistant_single_fence_block"] += 1
        fence_count = str(assistant.count("```"))
        fence_hist[fence_count] = fence_hist.get(fence_count, 0) + 1
        for marker in markers:
            if marker in assistant or marker in user_text:
                marker_counts[marker] += 1
    stats["assistant_fence_count_hist"] = fence_hist
    stats["marker_counts"] = marker_counts
    return stats


def _default_qwen_files() -> list[Path]:
    root = Path("/sharedata/data/raw_corpus/Qwen3-repo/SFTData/data/sft/code")
    paths = sorted(root.glob("*.jsonl"))
    fries = Path("/sharedata/data/raw_corpus/Qwen3-repo/SFTData/data/sft/fries/code.en_session_data.jsonl")
    if fries.exists():
        paths.append(fries)
    return paths


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("data/coderl_qwen_code_sft_mix_n30k_v1"))
    parser.add_argument("--seed", type=int, default=20260604)
    parser.add_argument("--train-size", type=int, default=30000)
    parser.add_argument("--val-size", type=int, default=1000)
    parser.add_argument("--qwen-ratio", type=float, default=0.85)
    parser.add_argument("--code-rl-train", type=Path, default=Path("data/code_rl/train.parquet"))
    parser.add_argument("--kodcode-train", type=Path, default=Path("data/kodcode_coder1_refined/train.parquet"))
    parser.add_argument("--qwen-code-files", nargs="*", type=Path, default=None)
    parser.add_argument("--max-code-chars", type=int, default=12000)
    parser.add_argument("--max-qwen-chars", type=int, default=16000)
    parser.add_argument("--max-qwen-fences", type=int, default=4)
    parser.add_argument(
        "--normalize-qwen",
        action="store_true",
        help="Rewrite Qwen rows to exactly one Python code block. Use only for LCB/code-only diagnostics.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    total = args.train_size + args.val_size
    qwen_n = int(total * args.qwen_ratio)
    strict_n = total - qwen_n
    qwen_files = args.qwen_code_files if args.qwen_code_files else _default_qwen_files()

    qwen = _sample_qwen_code(
        qwen_files,
        qwen_n,
        args.seed,
        max_chars=args.max_qwen_chars,
        max_fences=args.max_qwen_fences,
        max_code_chars=args.max_code_chars,
        normalize=args.normalize_qwen,
    )
    strict_a = _sample_exec_source(args.code_rl_train, "code_rl", strict_n // 2, args.seed + 1, args.max_code_chars)
    strict_b = _sample_exec_source(
        args.kodcode_train,
        "kodcode_coder1_refined",
        strict_n - len(strict_a),
        args.seed + 2,
        args.max_code_chars,
    )

    full = pd.concat([qwen, strict_a, strict_b], ignore_index=True)
    full = full.sample(frac=1.0, random_state=args.seed + 3).reset_index(drop=True)
    train, val = _split_train_val(full, args.val_size, args.seed + 4)
    train = train.head(args.train_size).reset_index(drop=True)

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
        "lane_counts_validation": val["lane"].value_counts().to_dict() if len(val) else {},
        "source_counts_train": train["source"].value_counts().head(30).to_dict() if len(train) else {},
        "qwen_accepted_total": int(qwen.attrs.get("accepted_total", 0)),
        "qwen_accepted_by_file": qwen.attrs.get("accepted_by_file", {}),
        "args": _jsonable({**vars(args), "qwen_code_files": qwen_files}),
    }
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    with review_path.open("w", encoding="utf-8") as f:
        for _, row in full.head(30).iterrows():
            f.write(
                json.dumps(
                    {
                        "lane": row["lane"],
                        "source": row["source"],
                        "messages": row["messages"],
                        "enable_thinking": row.get("enable_thinking"),
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )

    print(f"Wrote {train_path}: {len(train)} rows")
    print(f"Wrote {val_path}: {len(val)} rows")
    print(f"Wrote {report_path}")
    print(f"Wrote {review_path}")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
