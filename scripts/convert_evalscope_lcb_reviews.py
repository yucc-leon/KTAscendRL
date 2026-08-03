#!/usr/bin/env python3
"""Convert EvalScope LiveCodeBench review JSONL files into sentinel score details."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open() as f:
        return [json.loads(line) for line in f if line.strip()]


def extract_acc(sample_score: Any) -> float:
    if isinstance(sample_score, (int, float)):
        return float(sample_score)
    if not isinstance(sample_score, dict):
        return 0.0
    value = sample_score
    for key in ("score", "value", "acc"):
        if not isinstance(value, dict) or key not in value:
            return 0.0
        value = value[key]
    return float(value)


def extract_error_code(sample_score: Any) -> int | None:
    if not isinstance(sample_score, dict):
        return None
    metadata = sample_score.get("score", {}).get("metadata", {})
    final_metadata = metadata.get("final_metadata")
    if not final_metadata:
        return None
    try:
        first = final_metadata[0][0]
        payload = json.loads(first)
        value = payload.get("error_code")
        return int(value) if value is not None else None
    except (IndexError, TypeError, ValueError, json.JSONDecodeError):
        return None


def extract_prediction_text(sample_score: Any) -> str:
    if not isinstance(sample_score, dict):
        return ""
    score = sample_score.get("score", {})
    for key in ("extracted_prediction", "prediction"):
        value = score.get(key)
        if isinstance(value, str):
            return value
    return ""


def convert_rows(rows: list[dict[str, Any]], model_id: str) -> list[dict[str, Any]]:
    converted: list[dict[str, Any]] = []
    for row in rows:
        index = row.get("index")
        sample_score = row.get("sample_score")
        answer = extract_prediction_text(sample_score)
        converted.append(
            {
                "sample_id": str(index),
                "item_id": str(index),
                "score": extract_acc(sample_score),
                "passed": extract_acc(sample_score) >= 1.0,
                "model_id": model_id,
                "index": index,
                "error_code": extract_error_code(sample_score),
                "answer_chars": len(answer),
            }
        )
    return converted


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--review", type=Path, required=True)
    parser.add_argument("--model-id", required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    rows = convert_rows(read_jsonl(args.review), args.model_id)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(json.dumps({"model_id": args.model_id, "num_samples": len(rows), "mean_score": sum(r["score"] for r in rows) / len(rows) if rows else 0.0}))


if __name__ == "__main__":
    main()
