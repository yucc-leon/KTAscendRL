#!/usr/bin/env python3
"""Prepare a small CodeRL protocol cold-start SFT dataset.

The goal is not to teach new algorithms from scratch. It is to make a base
model reliably emit the protocol that the Code-R1-style reward expects:

<think>...</think>
<answer>
```python
...
```
</answer>
"""

from __future__ import annotations

import argparse
import copy
import re
from pathlib import Path
from typing import Any

import pandas as pd


SYSTEM_PROMPT = (
    "You are a helpful programming assistant. First reason about the task in <think>...</think>, "
    "then provide the final answer in <answer>...</answer>. The <answer> section must contain exactly "
    "one complete Python solution in one markdown code block. Do not include examples, test calls, "
    "sample usage, or text after </answer>."
)

USER_SUFFIX = """\
Respond exactly in this format:
<think>
Your concise reasoning and checks.
</think>
<answer>
```python
# complete solution
```
</answer>"""

FENCE_RE = re.compile(r"```[a-zA-Z0-9_+-]*\s*\n(.*?)```", re.DOTALL)


def _first_scalar(value: Any) -> Any:
    while hasattr(value, "__len__") and not isinstance(value, (str, bytes, dict)) and len(value) == 1:
        value = value[0]
    return value


def _messages_from_prompt(value: Any) -> list[dict[str, str]]:
    value = _first_scalar(value)
    if isinstance(value, dict):
        return [copy.deepcopy(value)]
    if isinstance(value, list):
        return [copy.deepcopy(item) for item in value]
    if hasattr(value, "tolist"):
        return _messages_from_prompt(value.tolist())
    raise TypeError(f"Unsupported prompt type: {type(value)}")


def _solution_text(value: Any) -> str:
    value = _first_scalar(value)
    if isinstance(value, str):
        return value
    if hasattr(value, "tolist"):
        return _solution_text(value.tolist())
    if isinstance(value, list) and value:
        return _solution_text(value[0])
    return ""


def _strip_fence(solution: str) -> str:
    matches = FENCE_RE.findall(solution or "")
    if matches:
        return matches[0].strip()
    return (solution or "").strip()


def _build_think_text(mode: str) -> str:
    if mode == "empty":
        return ""
    if mode == "minimal":
        return "Prepare the final Python solution."
    if mode == "none":
        return ""
    raise ValueError(f"Unsupported think mode: {mode}")


def _build_assistant(code: str, think_mode: str) -> str:
    if think_mode == "none":
        return f"<answer>\n```python\n{code.strip()}\n```\n</answer>"
    think_text = _build_think_text(think_mode)
    return f"<think>\n{think_text}\n</think>\n<answer>\n```python\n{code.strip()}\n```\n</answer>"


def _append_suffix(messages: list[dict[str, str]]) -> list[dict[str, str]]:
    patched = copy.deepcopy(messages)
    if not patched or patched[0].get("role") != "system":
        patched.insert(0, {"role": "system", "content": SYSTEM_PROMPT})
    for message in reversed(patched):
        if message.get("role") == "user":
            content = str(message.get("content") or "").rstrip()
            if "Respond exactly in this format:" not in content:
                message["content"] = content + "\n\n" + USER_SUFFIX
            return patched
    raise ValueError("No user message found")


def _load_source(path: Path, source_name: str, max_code_chars: int, think_mode: str) -> pd.DataFrame:
    df = pd.read_parquet(path)
    rows: list[dict[str, Any]] = []
    for idx, row in df.iterrows():
        try:
            prompt = _append_suffix(_messages_from_prompt(row["prompt"]))
            code = _strip_fence(_solution_text(row["solutions"]))
        except Exception:
            continue
        if not code or len(code) > max_code_chars:
            continue
        if "```" in code:
            continue
        messages = prompt + [{"role": "assistant", "content": _build_assistant(code, think_mode=think_mode)}]
        rows.append(
            {
                "messages": messages,
                "source": source_name,
                "source_index": int(idx),
                "data_source": str(row.get("data_source", source_name)),
                "enable_thinking": think_mode != "none",
            }
        )
    return pd.DataFrame(rows)


def _sample(df: pd.DataFrame, n: int, seed: int) -> pd.DataFrame:
    if n <= 0 or len(df) <= n:
        return df
    return df.sample(n=n, random_state=seed)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--code-rl-train", type=Path, default=Path("data/code_rl/train.parquet"))
    parser.add_argument("--kodcode-train", type=Path, default=Path("data/kodcode_coder1_refined/train.parquet"))
    parser.add_argument("--output-dir", type=Path, default=Path("data/coderl_cold_start_sft"))
    parser.add_argument("--train-size", type=int, default=2000)
    parser.add_argument("--val-size", type=int, default=200)
    parser.add_argument("--seed", type=int, default=20260602)
    parser.add_argument("--max-code-chars", type=int, default=12000)
    parser.add_argument(
        "--think-mode",
        choices=["empty", "minimal", "none"],
        default="empty",
        help="How to populate the assistant <think> block. Samples with a think block set enable_thinking=True.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    per_source_train = max(1, args.train_size // 2)
    per_source_val = max(1, args.val_size // 2)

    code_rl = _load_source(
        args.code_rl_train,
        "code_rl",
        max_code_chars=args.max_code_chars,
        think_mode=args.think_mode,
    )
    kodcode = _load_source(
        args.kodcode_train,
        "kodcode_coder1_refined",
        max_code_chars=args.max_code_chars,
        think_mode=args.think_mode,
    )

    code_rl = code_rl.sample(frac=1.0, random_state=args.seed).reset_index(drop=True)
    kodcode = kodcode.sample(frac=1.0, random_state=args.seed + 1).reset_index(drop=True)

    train = pd.concat(
        [
            _sample(code_rl.iloc[args.val_size :], per_source_train, args.seed),
            _sample(kodcode.iloc[args.val_size :], per_source_train, args.seed + 1),
        ],
        ignore_index=True,
    ).sample(frac=1.0, random_state=args.seed + 2)
    train = train.head(args.train_size).reset_index(drop=True)

    val = pd.concat(
        [
            code_rl.head(per_source_val),
            kodcode.head(per_source_val),
        ],
        ignore_index=True,
    ).sample(frac=1.0, random_state=args.seed + 3)
    val = val.head(args.val_size).reset_index(drop=True)

    train_path = args.output_dir / "train.parquet"
    val_path = args.output_dir / "validation.parquet"
    train.to_parquet(train_path, index=False)
    val.to_parquet(val_path, index=False)

    print(f"Wrote {train_path}: {len(train)} rows")
    print(f"Wrote {val_path}: {len(val)} rows")
    print("source counts train:", train["source"].value_counts().to_dict())
    print("source counts val:", val["source"].value_counts().to_dict())
    print("example assistant:")
    print(train.iloc[0]["messages"][-1]["content"][:1000])


if __name__ == "__main__":
    main()
