#!/usr/bin/env python3
"""Build a small CodeRL parquet dataset from EvalScope LiveCodeBench jsonl."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import pandas as pd
from evalscope.benchmarks.live_code_bench.load_utils import transform


PROMPT_TEMPLATE = """### Question:
{question_content}

{format_prompt} ### Answer: (use the provided format with backticks)

"""


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open() as f:
        return [json.loads(line) for line in f if line.strip()]


def normalize_ground_truth(evaluation_sample: str) -> dict[str, Any]:
    sample = json.loads(evaluation_sample)
    inputs = sample.get("inputs")
    outputs = sample.get("outputs")
    fn_name = sample.get("fn_name")
    if not isinstance(inputs, list) or not isinstance(outputs, list):
        raise ValueError(f"unexpected LCB evaluation_sample schema: {sample.keys()}")
    return {
        "input": inputs,
        "output": outputs,
        "type": "function_call" if fn_name else "stdin_stdout",
        "fn_name": fn_name,
    }


def convert_row(row: dict[str, Any], index: int) -> dict[str, Any]:
    row = transform(row)
    prompt = PROMPT_TEMPLATE.format(
        question_content=row["question_content"],
        format_prompt=row["format_prompt"],
    )
    ground_truth = normalize_ground_truth(row["evaluation_sample"])
    return {
        "prompt": [{"role": "user", "content": prompt}],
        "solutions": [""],
        "reward_model": {"ground_truth": json.dumps(ground_truth, ensure_ascii=False)},
        "data_source": "live_code_bench",
        "extra_info": {
            "index": index,
            "question_id": row.get("question_id"),
            "platform": row.get("platform"),
            "difficulty": row.get("difficulty"),
            "contest_date": row.get("contest_date"),
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-jsonl", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--validation-copy", action="store_true", help="write the same rows to validation.parquet")
    args = parser.parse_args()

    rows = [convert_row(row, index=i) for i, row in enumerate(read_jsonl(args.input_jsonl))]
    args.output_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_parquet(args.output_dir / "train.parquet", index=False)
    if args.validation_copy:
        pd.DataFrame(rows).to_parquet(args.output_dir / "validation.parquet", index=False)
    else:
        pd.DataFrame(rows[: max(1, min(20, len(rows)))]).to_parquet(args.output_dir / "validation.parquet", index=False)

    print(f"Wrote {len(rows)} train rows to {args.output_dir / 'train.parquet'}")
    print(f"Wrote validation rows to {args.output_dir / 'validation.parquet'}")


if __name__ == "__main__":
    main()
