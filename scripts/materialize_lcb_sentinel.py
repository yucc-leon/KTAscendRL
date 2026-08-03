#!/usr/bin/env python3
"""Build metadata and local EvalScope subsets for LCB sentinel selections."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open() as f:
        return [json.loads(line) for line in f if line.strip()]


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")


def row_protocol(row: dict[str, Any]) -> str:
    return "call" if str(row.get("starter_code") or "").strip() else "stdin"


def metadata_for_row(index: int, row: dict[str, Any]) -> dict[str, Any]:
    platform = str(row.get("platform") or "unknown")
    difficulty = str(row.get("difficulty") or "unknown")
    protocol = row_protocol(row)
    return {
        "sample_id": str(index),
        "item_id": str(index),
        "source_index": index,
        "question_id": row.get("question_id"),
        "question_title": row.get("question_title"),
        "platform": platform,
        "difficulty": difficulty,
        "protocol": protocol,
        "domain_level": f"{platform}:{difficulty}",
        "task_type": protocol,
        "source_window": row.get("contest_date"),
        "contest_id": row.get("contest_id"),
    }


def write_metadata(source: Path, output: Path) -> int:
    count = 0
    output.parent.mkdir(parents=True, exist_ok=True)
    with source.open() as src, output.open("w") as dst:
        for index, line in enumerate(src):
            if not line.strip():
                continue
            row = json.loads(line)
            dst.write(json.dumps(metadata_for_row(index, row), ensure_ascii=False) + "\n")
            count += 1
    return count


def read_selected_indices(selection: Path) -> list[int]:
    payload = json.loads(selection.read_text())
    raw_ids = payload.get("selected_item_ids")
    if raw_ids is None:
        raw_ids = payload.get("selected_source_indices")
    if raw_ids is None:
        raise ValueError(f"selection lacks selected_item_ids/selected_source_indices: {selection}")
    return [int(item_id) for item_id in raw_ids]


def materialize_subset(source: Path, selection: Path, output: Path) -> list[int]:
    selected = read_selected_indices(selection)
    selected_set = set(selected)
    found: list[int] = []
    output.parent.mkdir(parents=True, exist_ok=True)
    with source.open() as src, output.open("w") as dst:
        for index, line in enumerate(src):
            if index not in selected_set:
                continue
            row = json.loads(line)
            row["_sentinel_source_index"] = index
            dst.write(json.dumps(row, ensure_ascii=False) + "\n")
            found.append(index)
    missing = sorted(selected_set - set(found))
    if missing:
        raise ValueError(f"source is missing selected indices: {missing[:10]}")
    return selected


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True, help="Source EvalScope LCB JSONL.")
    parser.add_argument("--metadata-output", type=Path, default=None, help="Write per-item metadata JSONL.")
    parser.add_argument("--selection", type=Path, default=None, help="Sentinel selection JSON.")
    parser.add_argument("--subset-output", type=Path, default=None, help="Write selected EvalScope JSONL.")
    parser.add_argument("--manifest-output", type=Path, default=None)
    parser.add_argument("--name", default="lcb_sentinel")
    parser.add_argument("--purpose", default="internal fast checkpoint monitor; not training data")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    result: dict[str, Any] = {"source": str(args.source)}
    if args.metadata_output is not None:
        result["metadata_items"] = write_metadata(args.source, args.metadata_output)
        result["metadata_output"] = str(args.metadata_output)
    if args.selection is not None or args.subset_output is not None:
        if args.selection is None or args.subset_output is None:
            raise ValueError("--selection and --subset-output must be provided together")
        selected = materialize_subset(args.source, args.selection, args.subset_output)
        result.update(
            {
                "name": args.name,
                "purpose": args.purpose,
                "selection_output": str(args.selection),
                "subset_output": str(args.subset_output),
                "num_items": len(selected),
                "selected_source_indices": selected,
            }
        )
        if args.manifest_output is not None:
            manifest = {
                "name": args.name,
                "purpose": args.purpose,
                "source": str(args.source),
                "selection_output": str(args.selection),
                "num_items": len(selected),
                "selected_source_indices": selected,
                "caveats": [
                    "Internal checkpoint monitor only; not a formal LCB score.",
                    "Do not train on selected items or use item-level failures as repair data.",
                    "Refresh requires re-running calibration and holdout validation.",
                ],
            }
            write_json(args.manifest_output, manifest)
            result["manifest_output"] = str(args.manifest_output)
    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
