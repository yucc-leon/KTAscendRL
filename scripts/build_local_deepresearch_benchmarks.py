#!/usr/bin/env python3
"""Build small local DeepResearch benchmark splits from checked-in tasks/docs."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any


COMPARISON_PATTERNS = (
    " older ",
    "same nationality",
    "founded first",
    "come out first",
    "different countries",
    "both ",
    "which tennis player",
    "which actor and film director",
    "fought earlier",
)


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def is_comparison(task: dict[str, Any]) -> bool:
    question = f" {task.get('question', '')} ".lower()
    answer = str(task.get("answer", "")).strip().lower()
    return answer in {"yes", "no"} or any(pattern in question for pattern in COMPARISON_PATTERNS)


def docs_for_tasks(tasks: list[dict[str, Any]], docs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    qid_prefixes = {re.sub(r"_react_", "_", str(task["qid"])).rsplit("_", 1)[0] for task in tasks}
    gold_docs = {doc_id for task in tasks for doc_id in (task.get("gold_docs") or [])}
    selected = []
    for doc in docs:
        doc_id = str(doc.get("doc_id", ""))
        prefix = doc_id.rsplit("_", 2)[0]
        if doc_id in gold_docs or prefix in qid_prefixes:
            selected.append(doc)
    return selected


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Build local DeepResearch benchmark splits.")
    parser.add_argument("--hotpot-tasks", default="data/deepresearch_search_train/tasks.jsonl")
    parser.add_argument("--hotpot-docs", default="data/deepresearch_search_train/docs.jsonl")
    parser.add_argument("--handcrafted-tasks", default="data/local_search_smoke/tasks.jsonl")
    parser.add_argument("--handcrafted-docs", default="data/local_search_smoke/docs.jsonl")
    parser.add_argument("--output-root", default="data/local_deepresearch_benchmarks")
    return parser


def main() -> int:
    args = build_parser().parse_args()
    output_root = Path(args.output_root)

    hotpot_tasks = load_jsonl(Path(args.hotpot_tasks))
    hotpot_docs = load_jsonl(Path(args.hotpot_docs))
    handcrafted_tasks = load_jsonl(Path(args.handcrafted_tasks))
    handcrafted_docs = load_jsonl(Path(args.handcrafted_docs))

    splits = {
        "hotpotqa_local_all": (hotpot_tasks, hotpot_docs),
        "hotpotqa_local_bridge": ([task for task in hotpot_tasks if not is_comparison(task)], hotpot_docs),
        "hotpotqa_local_comparison": ([task for task in hotpot_tasks if is_comparison(task)], hotpot_docs),
        "handcrafted_local_mixed": (handcrafted_tasks, handcrafted_docs),
    }

    manifest = []
    for name, (tasks, docs) in splits.items():
        split_docs = docs_for_tasks(tasks, docs) if name.startswith("hotpotqa_") else docs
        split_dir = output_root / name
        write_jsonl(split_dir / "tasks.jsonl", tasks)
        write_jsonl(split_dir / "docs.jsonl", split_docs)
        manifest.append(
            {
                "name": name,
                "tasks": len(tasks),
                "docs": len(split_docs),
                "tasks_file": str(split_dir / "tasks.jsonl"),
                "docs_file": str(split_dir / "docs.jsonl"),
            }
        )

    (output_root / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n")
    for item in manifest:
        print(f"{item['name']}: {item['tasks']} tasks, {item['docs']} docs")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
