#!/usr/bin/env python3
"""Prepare Leon-Leee/codegen_kodcode_lc2k_taco_merged for local CodeRL.

The source dataset is already in a CodeR1/coder1-like schema: prompt text,
starter code, optional helper prefix, and reward_model.ground_truth with
functional or stdin/stdout tests. This script converts it to the local verl
RLHFDataset parquet schema while keeping the tests intact.
"""

from __future__ import annotations

import argparse
import itertools
from pathlib import Path
from typing import Any, Iterable

from datasets import Dataset, IterableDataset, load_dataset


DEFAULT_DATASET = "Leon-Leee/codegen_kodcode_lc2k_taco_merged"


def _clean(value: Any) -> str:
    if value is None:
        return ""
    return str(value).strip()


def _build_prompt(row: dict[str, Any]) -> list[dict[str, str]]:
    prompt = _clean(row.get("prompt"))
    starter_code = _clean(row.get("starter_code"))

    parts = [
        "Solve the following coding problem in Python.",
        prompt,
    ]
    if starter_code:
        parts.extend(
            [
                "Use this starter code or class signature:",
                f"```python\n{starter_code}\n```",
            ]
        )
    parts.append("Return a complete Python solution.")

    return [{"role": "user", "content": "\n\n".join(part for part in parts if part)}]


def _convert_row(row: dict[str, Any], idx: int) -> dict[str, Any]:
    extra_info = dict(row.get("extra_info") or {})
    extra_info.update(
        {
            "index": int(extra_info.get("index") or idx),
            "prompt": _clean(row.get("prompt")),
            "starter_code": _clean(row.get("starter_code")),
            "source": _clean(row.get("source")),
        }
    )

    reference = _clean(extra_info.get("reference"))
    return {
        "prompt": _build_prompt(row),
        "solutions": [reference] if reference else [""],
        "reward_model": row["reward_model"],
        "data_source": _clean(row.get("source")) or "code",
        "extra_info": extra_info,
    }


def _convert_split(ds: Dataset | IterableDataset | Iterable[dict[str, Any]], limit: int | None = None) -> Dataset:
    if isinstance(ds, IterableDataset):
        if limit is None or limit <= 0:
            raise ValueError("--streaming requires a positive split limit")
        rows = [_convert_row(row, idx) for idx, row in enumerate(itertools.islice(ds, limit))]
        return Dataset.from_list(rows)
    if limit is not None and limit > 0:
        ds = ds.select(range(min(limit, len(ds))))
    rows = [_convert_row(row, idx) for idx, row in enumerate(ds)]
    return Dataset.from_list(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default=DEFAULT_DATASET)
    parser.add_argument("--output-dir", default="data/kodcode_coder1_refined")
    parser.add_argument("--train-split", default="train")
    parser.add_argument("--test-split", default="test")
    parser.add_argument("--train-limit", type=int, default=0)
    parser.add_argument("--test-limit", type=int, default=0)
    parser.add_argument("--streaming", action="store_true", help="Use streaming mode, useful for tiny schema smokes.")
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    source = load_dataset(args.dataset, streaming=args.streaming)
    train = _convert_split(source[args.train_split], args.train_limit or None)
    test = _convert_split(source[args.test_split], args.test_limit or None)

    train_path = output_dir / "train.parquet"
    val_path = output_dir / "validation.parquet"
    train.to_parquet(str(train_path))
    test.to_parquet(str(val_path))

    print(f"Wrote {len(train)} train rows -> {train_path}")
    print(f"Wrote {len(test)} validation rows -> {val_path}")
    print("Use CODE_RL_DATA_DIR=%s with scripts/submit_code_rl_megatron.sh" % output_dir)


if __name__ == "__main__":
    main()
