#!/usr/bin/env python3
"""Convert local search tasks into the Search-R1-like parquet schema used by verl."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import pandas as pd


DEFAULT_SYSTEM_CONTENT = "You are a helpful and harmless assistant."
DEFAULT_USER_CONTENT_PREFIX = (
    "Answer the given question. You must conduct reasoning inside <think> and </think> first every time you get new "
    "information. After reasoning, if you find you lack some knowledge, call the search tool with a fully-formed "
    "query. The tool will return top searched results between <tool_response> and </tool_response>. You can search "
    "multiple times. If no further external knowledge is needed, provide the answer inside <answer> and </answer>, "
    "without detailed illustrations. For example, <answer> Beijing </answer>. Question: "
)


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def build_row(task: dict[str, Any], split: str, index: int, data_source: str) -> dict[str, Any]:
    answers = [task["answer"], *(task.get("answer_aliases") or [])]
    question = task["question"]
    ground_truth = {"target": answers}
    prompt = [
        {"role": "system", "content": DEFAULT_SYSTEM_CONTENT},
        {"role": "user", "content": DEFAULT_USER_CONTENT_PREFIX + question},
    ]
    extra_info = {
        "index": index,
        "qid": task.get("qid", str(index)),
        "question": question,
        "split": split,
        "need_tools_kwargs": True,
        "tools_kwargs": {
            "search": {
                "create_kwargs": {
                    "ground_truth": ground_truth,
                    "question": question,
                    "data_source": data_source,
                }
            }
        },
        "gold_docs": task.get("gold_docs", []),
        "task_type": task.get("task_type", ""),
    }
    return {
        "data_source": data_source,
        "prompt": prompt,
        "ability": "fact-reasoning",
        "reward_model": {"style": "rule", "ground_truth": ground_truth},
        "extra_info": extra_info,
        "metadata": {
            "qid": task.get("qid", str(index)),
            "gold_docs": task.get("gold_docs", []),
            "task_type": task.get("task_type", ""),
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Build a tiny Search-R1-like dataset from local JSONL tasks.")
    parser.add_argument("--tasks", type=Path, default=Path("data/local_search_smoke/tasks.jsonl"))
    parser.add_argument("--output-dir", type=Path, default=Path("data/deepresearch_local_search"))
    parser.add_argument(
        "--data-source",
        default="searchR1_nq",
        help="Must be a data_source supported by verl.utils.reward_score.default_compute_score.",
    )
    parser.add_argument("--val-size", type=int, default=1)
    args = parser.parse_args()

    tasks = load_jsonl(args.tasks)
    if not tasks:
        raise SystemExit(f"No tasks found in {args.tasks}")

    val_size = min(max(args.val_size, 1), len(tasks))
    train_tasks = tasks if len(tasks) == 1 else tasks[:-val_size]
    val_tasks = tasks[-val_size:]
    if not train_tasks:
        train_tasks = tasks

    args.output_dir.mkdir(parents=True, exist_ok=True)
    train_rows = [build_row(task, "train", idx, args.data_source) for idx, task in enumerate(train_tasks)]
    val_rows = [build_row(task, "test", idx, args.data_source) for idx, task in enumerate(val_tasks)]

    train_path = args.output_dir / "train.parquet"
    val_path = args.output_dir / "test.parquet"
    pd.DataFrame(train_rows).to_parquet(train_path, index=False)
    pd.DataFrame(val_rows).to_parquet(val_path, index=False)
    print(f"Wrote {len(train_rows)} train rows to {train_path}")
    print(f"Wrote {len(val_rows)} test rows to {val_path}")


if __name__ == "__main__":
    main()
