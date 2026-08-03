#!/usr/bin/env python3
"""Build a larger robust CodeRL cold-start SFT mix.

This builder is intentionally different from the tiny protocol-only SFT
attempts. It creates a three-lane mix:

1. strict_exec_code: executable coding problems with a single Python code block.
2. thinking_exec_code: existing <think>...</think><answer>...</answer> code data.
3. qwen_code_anchor: code-instruction data from the Qwen SFTData repository.

The goal is to push an unpredictable base model into a stable code-instruction
distribution while preserving an executable-code lane for CodeRL/LCB.
"""

from __future__ import annotations

import argparse
import copy
import json
import random
import re
from pathlib import Path
from typing import Any, Iterable

import pandas as pd
import pyarrow.parquet as pq


STRICT_CODE_SYSTEM_PROMPT = (
    "You are a competitive programming assistant. Return exactly one complete Python solution in a "
    "single markdown code block. Do not include explanations, examples, test calls, sample usage, "
    "or text after the code block."
)

STRICT_CODE_USER_SUFFIX = """\
Enclose your complete Python solution within delimiters as follows.
```python
# complete solution
```"""

THINKING_SYSTEM_PROMPT = (
    "You are a helpful programming assistant. First reason about the task in <think>...</think>, "
    "then provide the final answer in <answer>...</answer>. The <think> section should contain concise "
    "solver reasoning about the algorithm, edge cases, and complexity. The <answer> section must contain "
    "exactly one complete Python solution in one markdown code block. Do not include examples, test calls, "
    "sample usage, or text after </answer>."
)

CODE_RE = re.compile(r"```(?:python|py)?\s*\n(.*?)\n```", re.DOTALL | re.IGNORECASE)
FENCE_RE = re.compile(r"```")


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
        return [dict(value)]
    if isinstance(value, list) and all(isinstance(item, dict) for item in value):
        return [dict(item) for item in value]
    raise TypeError(f"Unsupported messages value: {type(value)}")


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


def _problem_messages(value: Any) -> list[dict[str, str]]:
    messages = _messages_from_any(value)
    patched = [dict(item) for item in messages if item.get("role") != "assistant"]
    if not patched or patched[0].get("role") != "system":
        patched.insert(0, {"role": "system", "content": STRICT_CODE_SYSTEM_PROMPT})
    else:
        patched[0]["content"] = STRICT_CODE_SYSTEM_PROMPT
    for message in reversed(patched):
        if message.get("role") == "user":
            content = str(message.get("content") or "").rstrip()
            if "Enclose your complete Python solution" not in content:
                message["content"] = content + "\n\n" + STRICT_CODE_USER_SUFFIX
            return patched
    raise ValueError("No user message found")


def _strict_assistant(code: str) -> str:
    return f"```python\n{code.strip()}\n```"


def _valid_code(code: str, max_code_chars: int) -> bool:
    if not code or len(code) > max_code_chars:
        return False
    if "```" in code:
        return False
    lowered = code.lower()
    if "your code here" in lowered or "todo" in lowered:
        return False
    return True


def _sample_df(df: pd.DataFrame, n: int, seed: int) -> pd.DataFrame:
    if n <= 0 or df.empty:
        return df.iloc[0:0].copy()
    if len(df) <= n:
        return df.sample(frac=1.0, random_state=seed).reset_index(drop=True)
    return df.sample(n=n, random_state=seed).reset_index(drop=True)


def _iter_parquet_rows(path: Path, columns: list[str]) -> Iterable[tuple[int, dict[str, Any]]]:
    pf = pq.ParquetFile(path)
    global_idx = 0
    existing_columns = [col for col in columns if col in pf.schema_arrow.names]
    for batch in pf.iter_batches(batch_size=512, columns=existing_columns):
        df = batch.to_pandas()
        for _, row in df.iterrows():
            yield global_idx, row.to_dict()
            global_idx += 1


def _load_exec_source(path: Path, source_name: str, limit: int, seed: int, max_code_chars: int) -> pd.DataFrame:
    if limit <= 0:
        return pd.DataFrame()
    rng = random.Random(seed)
    rows: list[dict[str, Any]] = []
    seen = 0
    for idx, row in _iter_parquet_rows(path, ["prompt", "solutions", "data_source"]):
        try:
            prompt = _problem_messages(row["prompt"])
            code = _strip_fence(_solution_text(row["solutions"]))
        except Exception:
            continue
        if not _valid_code(code, max_code_chars):
            continue
        seen += 1
        item = {
            "messages": prompt + [{"role": "assistant", "content": _strict_assistant(code)}],
            "source": source_name,
            "source_index": int(idx),
            "lane": "strict_exec_code",
            "data_source": str(row.get("data_source", source_name)),
            "enable_thinking": False,
        }
        if len(rows) < limit:
            rows.append(item)
        else:
            j = rng.randrange(seen)
            if j < limit:
                rows[j] = item
    return pd.DataFrame(rows).sample(frac=1.0, random_state=seed).reset_index(drop=True)


def _load_existing_thinking(path: Path, source_name: str, limit: int, seed: int, max_chars: int) -> pd.DataFrame:
    if limit <= 0 or not path.exists():
        return pd.DataFrame()
    df = pd.read_parquet(path)
    rows: list[dict[str, Any]] = []
    for idx, row in df.iterrows():
        try:
            messages = _messages_from_any(row["messages"])
        except Exception:
            continue
        if not messages or messages[-1].get("role") != "assistant":
            continue
        assistant = str(messages[-1].get("content") or "")
        if "<think>" not in assistant or "<answer>" not in assistant:
            continue
        if len(assistant) > max_chars:
            continue
        patched = copy.deepcopy(messages)
        if patched and patched[0].get("role") == "system":
            patched[0]["content"] = THINKING_SYSTEM_PROMPT
        else:
            patched.insert(0, {"role": "system", "content": THINKING_SYSTEM_PROMPT})
        rows.append(
            {
                "messages": patched,
                "source": source_name,
                "source_index": int(idx),
                "lane": "thinking_exec_code",
                "data_source": str(row.get("data_source", source_name)),
                "enable_thinking": True,
            }
        )
    return _sample_df(pd.DataFrame(rows), limit, seed)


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


def _looks_like_code_anchor(messages: list[dict[str, str]], max_chars: int, max_fences: int) -> bool:
    if len(messages) < 2 or messages[-1].get("role") != "assistant":
        return False
    text = "\n".join(item["content"] for item in messages)
    user_text = "\n".join(item["content"] for item in messages if item.get("role") == "user")
    assistant = messages[-1]["content"]
    assistant_lower = assistant.lower()
    user_lower = user_text.lower()
    if len(text) > max_chars:
        return False
    if "### Question" in assistant or "### Answer" in assistant:
        return False
    if assistant.count("```") > max_fences:
        return False
    if "```python" not in assistant_lower:
        return False
    task_markers = (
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
    if not any(marker in user_lower for marker in task_markers):
        return False
    weak_topics = ("google cloud", "storage bucket", "sql query", "bash", "docker", "kubernetes")
    if any(topic in user_lower for topic in weak_topics):
        return False
    return True


def _reservoir_sample_jsonl(
    paths: list[Path],
    limit: int,
    seed: int,
    max_chars: int,
    max_fences: int,
) -> pd.DataFrame:
    if limit <= 0:
        return pd.DataFrame()
    rng = random.Random(seed)
    sample: list[dict[str, Any]] = []
    seen = 0
    for path in paths:
        for idx, row in _iter_jsonl(path):
            messages = _session_to_messages(row)
            if not _looks_like_code_anchor(messages, max_chars=max_chars, max_fences=max_fences):
                continue
            seen += 1
            item = {
                "messages": messages,
                "source": f"qwen_sft:{path.name}",
                "source_index": int(idx),
                "lane": "qwen_code_anchor",
                "data_source": str(row.get("source") or f"qwen_sft:{path.stem}"),
                "enable_thinking": False,
            }
            if len(sample) < limit:
                sample.append(item)
            else:
                j = rng.randrange(seen)
                if j < limit:
                    sample[j] = item
    return pd.DataFrame(sample).sample(frac=1.0, random_state=seed).reset_index(drop=True)


def _split_train_val(df: pd.DataFrame, val_size: int, seed: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    if df.empty:
        return df, df
    df = df.sample(frac=1.0, random_state=seed).reset_index(drop=True)
    val_size = min(max(0, val_size), len(df) // 5 if len(df) >= 5 else 0)
    val = df.head(val_size).copy()
    train = df.iloc[val_size:].copy()
    return train.reset_index(drop=True), val.reset_index(drop=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("data/coderl_robust_sft_mix_n1k_v1"))
    parser.add_argument("--seed", type=int, default=20260604)
    parser.add_argument("--train-size", type=int, default=1000)
    parser.add_argument("--val-size", type=int, default=100)
    parser.add_argument("--strict-ratio", type=float, default=0.70)
    parser.add_argument("--thinking-ratio", type=float, default=0.10)
    parser.add_argument("--qwen-anchor-ratio", type=float, default=0.20)
    parser.add_argument("--code-rl-train", type=Path, default=Path("data/code_rl/train.parquet"))
    parser.add_argument("--kodcode-train", type=Path, default=Path("data/kodcode_coder1_refined/train.parquet"))
    parser.add_argument(
        "--thinking-train",
        type=Path,
        default=Path("data/coderl_capability_sft_qwen35_think_n120_v1/train.parquet"),
    )
    parser.add_argument(
        "--qwen-code-files",
        nargs="+",
        type=Path,
        default=[
            Path("/sharedata/data/raw_corpus/Qwen3-repo/SFTData/data/sft/code/en_leetcode_revised.jsonl"),
            Path("/sharedata/data/raw_corpus/Qwen3-repo/SFTData/data/sft/code/leetcode_curated.jsonl"),
            Path("/sharedata/data/raw_corpus/Qwen3-repo/SFTData/data/sft/code/evol_code_alpaca_v1.jsonl"),
            Path("/sharedata/data/raw_corpus/Qwen3-repo/SFTData/data/sft/fries/code.en_session_data.jsonl"),
        ],
    )
    parser.add_argument("--max-code-chars", type=int, default=12000)
    parser.add_argument("--max-thinking-assistant-chars", type=int, default=16000)
    parser.add_argument("--max-anchor-chars", type=int, default=12000)
    parser.add_argument("--max-anchor-fences", type=int, default=2)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    total = args.train_size + args.val_size
    strict_n = int(total * args.strict_ratio)
    thinking_n = int(total * args.thinking_ratio)
    anchor_n = total - strict_n - thinking_n

    strict_a = _load_exec_source(args.code_rl_train, "code_rl", strict_n // 2, args.seed, args.max_code_chars)
    strict_b = _load_exec_source(
        args.kodcode_train, "kodcode_coder1_refined", strict_n - len(strict_a), args.seed + 1, args.max_code_chars
    )
    thinking = _load_existing_thinking(
        args.thinking_train,
        "coderl_qwen35_solver_thinking",
        thinking_n,
        args.seed + 2,
        args.max_thinking_assistant_chars,
    )
    anchor = _reservoir_sample_jsonl(
        args.qwen_code_files,
        anchor_n,
        args.seed + 3,
        max_chars=args.max_anchor_chars,
        max_fences=args.max_anchor_fences,
    )

    full = pd.concat([strict_a, strict_b, thinking, anchor], ignore_index=True)
    full = full.sample(frac=1.0, random_state=args.seed + 4).reset_index(drop=True)
    train, val = _split_train_val(full, args.val_size, args.seed + 5)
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
        "lane_counts_train": train["lane"].value_counts().to_dict() if len(train) else {},
        "lane_counts_validation": val["lane"].value_counts().to_dict() if len(val) else {},
        "source_counts_train": train["source"].value_counts().head(20).to_dict() if len(train) else {},
        "args": _jsonable(vars(args)),
    }
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    with review_path.open("w", encoding="utf-8") as f:
        for _, row in full.head(20).iterrows():
            item = {
                "lane": row["lane"],
                "source": row["source"],
                "messages": row["messages"],
                "enable_thinking": bool(row["enable_thinking"]),
            }
            f.write(json.dumps(item, ensure_ascii=False) + "\n")

    print(f"Wrote {train_path}: {len(train)} rows")
    print(f"Wrote {val_path}: {len(val)} rows")
    print(f"Wrote {report_path}")
    print(f"Wrote {review_path}")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
