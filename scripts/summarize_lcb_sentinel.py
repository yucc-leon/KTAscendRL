#!/usr/bin/env python3
"""Summarize LCB sentinel runs into a gate verdict and diagnostic buckets."""

from __future__ import annotations

import argparse
import json
import math
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class ReviewItem:
    index: int
    score: float
    error_code: int | None
    answer_chars: int


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open() as f:
        return [json.loads(line) for line in f if line.strip()]


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")


def review_arg(value: str) -> tuple[str, Path]:
    if "=" not in value:
        raise argparse.ArgumentTypeError("expected MODEL=PATH")
    model, path = value.split("=", 1)
    if not model:
        raise argparse.ArgumentTypeError("model cannot be empty")
    return model, Path(path)


def read_eval_report(path: Path) -> dict[str, Any]:
    obj = json.loads(path.read_text())
    summary = obj.get("perf_metrics", {}).get("summary", {})
    usage = summary.get("usage", {})
    return {
        "score": obj.get("score"),
        "num": obj.get("num"),
        "latency_mean": summary.get("latency", {}).get("mean"),
        "output_tokens": usage.get("output_tokens", {}),
        "input_tokens": usage.get("input_tokens", {}),
    }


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


def extract_prediction_text(sample_score: Any) -> str:
    if not isinstance(sample_score, dict):
        return ""
    score = sample_score.get("score", {})
    for key in ("extracted_prediction", "prediction"):
        value = score.get(key)
        if isinstance(value, str):
            return value
    return ""


def extract_error_code(sample_score: Any) -> int | None:
    if not isinstance(sample_score, dict):
        return None
    metadata = sample_score.get("score", {}).get("metadata", {})
    final_metadata = metadata.get("final_metadata")
    if not final_metadata:
        return None
    try:
        payload = json.loads(final_metadata[0][0])
        value = payload.get("error_code")
        return int(value) if value is not None else None
    except (IndexError, TypeError, ValueError, json.JSONDecodeError):
        return None


def read_review(path: Path) -> dict[int, ReviewItem]:
    items: dict[int, ReviewItem] = {}
    for row in read_jsonl(path):
        index = int(row["index"])
        sample_score = row.get("sample_score")
        answer = extract_prediction_text(sample_score)
        items[index] = ReviewItem(
            index=index,
            score=extract_acc(sample_score),
            error_code=extract_error_code(sample_score),
            answer_chars=len(answer),
        )
    return items


def protocol_for_row(row: dict[str, Any]) -> str:
    return "call" if str(row.get("starter_code") or "").strip() else "stdin"


TAG_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("graph", re.compile(r"\b(graph|vertex|vertices|edge|edges|path|cycle|tree|connected|dfs|bfs)\b", re.I)),
    ("grid", re.compile(r"\b(grid|cell|row|column|matrix)\b", re.I)),
    ("string", re.compile(r"\b(string|substring|subsequence|character|palindrome)\b", re.I)),
    ("bit", re.compile(r"\b(xor|bit|binary representation|bitwise)\b", re.I)),
    ("combinatorics", re.compile(r"\b(combination|permutation|binomial|choose|distinct elements)\b", re.I)),
    ("math", re.compile(r"\b(integer|prime|gcd|lcm|divisor|modulo|remainder|factor|sum)\b", re.I)),
    ("search", re.compile(r"\b(maximum possible|min(?:imum)? possible|at most|at least|budget|limit)\b", re.I)),
    ("simulation", re.compile(r"\b(operation|query|time|moves?|turn|repeat|after|before)\b", re.I)),
    ("data_structure", re.compile(r"\b(query|update|stack|queue|heap|priority queue|set|map)\b", re.I)),
    ("geometry", re.compile(r"\b(coordinate|point|rectangle|distance|area|circle)\b", re.I)),
]


def heuristic_tags(row: dict[str, Any]) -> list[str]:
    text = f"{row.get('question_title', '')}\n{row.get('question_content', '')}"
    tags = [name for name, pattern in TAG_PATTERNS if pattern.search(text)]
    return tags or ["implementation"]


def item_metadata(row: dict[str, Any], index: int) -> dict[str, Any]:
    platform = str(row.get("platform") or "unknown")
    difficulty = str(row.get("difficulty") or "unknown")
    protocol = protocol_for_row(row)
    return {
        "index": index,
        "source_index": row.get("_sentinel_source_index", index),
        "question_id": row.get("question_id"),
        "question_title": row.get("question_title"),
        "platform": platform,
        "difficulty": difficulty,
        "protocol": protocol,
        "bucket": f"{platform}:{difficulty}:{protocol}",
        "tags": heuristic_tags(row),
    }


def read_dataset_metadata(path: Path) -> dict[int, dict[str, Any]]:
    metadata: dict[int, dict[str, Any]] = {}
    for index, row in enumerate(read_jsonl(path)):
        metadata[index] = item_metadata(row, index)
    return metadata


def wilson_ci(successes: float, n: int, z: float = 1.96) -> tuple[float, float]:
    if n <= 0:
        return (0.0, 0.0)
    p = successes / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt((p * (1 - p) + z * z / (4 * n)) / n) / denom
    return (max(0.0, center - half), min(1.0, center + half))


def bucket_summary(
    model_items: dict[str, dict[int, ReviewItem]],
    metadata: dict[int, dict[str, Any]],
    key: str,
) -> list[dict[str, Any]]:
    bucket_indices: dict[str, list[int]] = defaultdict(list)
    for index, meta in metadata.items():
        values = meta.get(key)
        if isinstance(values, list):
            for value in values:
                bucket_indices[str(value)].append(index)
        else:
            bucket_indices[str(values)].append(index)

    rows: list[dict[str, Any]] = []
    for bucket, indices in sorted(bucket_indices.items()):
        row: dict[str, Any] = {"bucket": bucket, "n": len(indices), "models": {}}
        for model, items in model_items.items():
            scores = [items[index].score for index in indices if index in items]
            row["models"][model] = {
                "n": len(scores),
                "pass": sum(1 for score in scores if score >= 1.0),
                "score": sum(scores) / len(scores) if scores else 0.0,
            }
        rows.append(row)
    return rows


def compare_rows(rows: list[dict[str, Any]], models: list[str], min_n: int) -> list[dict[str, Any]]:
    if len(models) != 2:
        return []
    left, right = models
    compared: list[dict[str, Any]] = []
    for row in rows:
        left_score = row["models"][left]["score"]
        right_score = row["models"][right]["score"]
        n = min(row["models"][left]["n"], row["models"][right]["n"])
        if n < min_n:
            continue
        compared.append(
            {
                "bucket": row["bucket"],
                "n": n,
                left: left_score,
                right: right_score,
                "delta": right_score - left_score,
            }
        )
    return sorted(compared, key=lambda item: (abs(item["delta"]), item["n"]), reverse=True)


def error_summary(items: dict[int, ReviewItem]) -> dict[str, int]:
    counter = Counter("none" if item.error_code is None else str(item.error_code) for item in items.values())
    return dict(sorted(counter.items()))


def build_summary(
    dataset: Path,
    reviews: list[tuple[str, Path]],
    eval_reports: list[tuple[str, Path]],
    gate_margin_items: int,
    min_bucket_n: int,
) -> dict[str, Any]:
    metadata = read_dataset_metadata(dataset)
    model_items = {model: read_review(path) for model, path in reviews}
    report_summaries = {model: read_eval_report(path) for model, path in eval_reports}
    models = list(model_items)
    model_summary: dict[str, Any] = {}
    for model, items in model_items.items():
        scores = [item.score for item in items.values()]
        successes = sum(1 for score in scores if score >= 1.0)
        lo, hi = wilson_ci(successes, len(scores))
        model_summary[model] = {
            "n": len(scores),
            "pass": successes,
            "score": sum(scores) / len(scores) if scores else 0.0,
            "wilson_95": [lo, hi],
            "error_codes": error_summary(items),
        }
        if model in report_summaries:
            report = report_summaries[model]
            out = report.get("output_tokens", {})
            max_out = out.get("max")
            p50_out = out.get("50%")
            model_summary[model]["perf"] = report
            model_summary[model]["truncation_risk"] = bool(
                isinstance(max_out, (int, float))
                and isinstance(p50_out, (int, float))
                and max_out > 0
                and p50_out >= max_out
            )

    pairwise: dict[str, Any] | None = None
    if len(models) == 2:
        left, right = models
        left_pass = model_summary[left]["pass"]
        right_pass = model_summary[right]["pass"]
        diff_items = right_pass - left_pass
        if abs(diff_items) < gate_margin_items:
            verdict = "uncertain"
        else:
            verdict = f"{right}_better" if diff_items > 0 else f"{left}_better"
        pairwise = {
            "left": left,
            "right": right,
            "diff_items_right_minus_left": diff_items,
            "diff_score_right_minus_left": model_summary[right]["score"] - model_summary[left]["score"],
            "gate_margin_items": gate_margin_items,
            "verdict": verdict,
        }

    bucket_rows = bucket_summary(model_items, metadata, "bucket")
    difficulty_rows = bucket_summary(model_items, metadata, "difficulty")
    protocol_rows = bucket_summary(model_items, metadata, "protocol")
    tag_rows = bucket_summary(model_items, metadata, "tags")
    return {
        "dataset": str(dataset),
        "num_items": len(metadata),
        "models": model_summary,
        "pairwise": pairwise,
        "diagnostics": {
            "bucket": bucket_rows,
            "difficulty": difficulty_rows,
            "protocol": protocol_rows,
            "tag": tag_rows,
            "largest_bucket_deltas": compare_rows(bucket_rows, models, min_bucket_n),
            "largest_tag_deltas": compare_rows(tag_rows, models, min_bucket_n),
        },
    }


def format_score(value: float) -> str:
    return f"{value:.4f}"


def markdown_table(headers: list[str], rows: list[list[str]]) -> list[str]:
    lines = ["| " + " | ".join(headers) + " |", "|" + "|".join("---" for _ in headers) + "|"]
    lines.extend("| " + " | ".join(row) + " |" for row in rows)
    return lines


def write_markdown(path: Path, summary: dict[str, Any]) -> None:
    models = list(summary["models"])
    lines = [
        "# LCB Sentinel Diagnostic Report",
        "",
        f"Dataset: `{summary['dataset']}`",
        f"Items: {summary['num_items']}",
        "",
        "## Gate",
        "",
    ]
    if summary["pairwise"]:
        pair = summary["pairwise"]
        lines.extend(
            [
                f"Compared `{pair['left']}` vs `{pair['right']}`.",
                f"Verdict: `{pair['verdict']}`.",
                f"Delta: {pair['diff_items_right_minus_left']} items "
                f"({pair['diff_score_right_minus_left']:.4f}); margin = {pair['gate_margin_items']} items.",
                "",
            ]
        )
    else:
        lines.append("Single-model summary; no pairwise gate verdict.")
        lines.append("")

    model_rows = []
    for model, row in summary["models"].items():
        perf = row.get("perf", {})
        out_tokens = perf.get("output_tokens", {})
        model_rows.append(
            [
                f"`{model}`",
                str(row["n"]),
                str(row["pass"]),
                format_score(row["score"]),
                f"{row['wilson_95'][0]:.4f}..{row['wilson_95'][1]:.4f}",
                str(out_tokens.get("mean", "")),
                str(out_tokens.get("50%", "")),
                str(row.get("truncation_risk", "")),
                ", ".join(f"{k}:{v}" for k, v in row["error_codes"].items()),
            ]
        )
    lines.extend(
        markdown_table(
            ["model", "n", "pass", "score", "wilson95", "out_mean", "out_p50", "trunc_risk", "error_codes"],
            model_rows,
        )
    )
    lines.extend(["", "## Bucket Scores", ""])

    for section_name, key in [
        ("Difficulty", "difficulty"),
        ("Protocol", "protocol"),
        ("Platform/Difficulty/Protocol", "bucket"),
        ("Heuristic Tags", "tag"),
    ]:
        lines.extend([f"### {section_name}", ""])
        rows = []
        for row in summary["diagnostics"][key]:
            cells = [f"`{row['bucket']}`", str(row["n"])]
            for model in models:
                cells.append(format_score(row["models"][model]["score"]))
            rows.append(cells)
        lines.extend(markdown_table(["bucket", "n", *[f"`{m}`" for m in models]], rows))
        lines.append("")

    if summary["pairwise"]:
        lines.extend(["## Largest Deltas", ""])
        for title, key in [("Buckets", "largest_bucket_deltas"), ("Tags", "largest_tag_deltas")]:
            lines.extend([f"### {title}", ""])
            rows = []
            for row in summary["diagnostics"][key][:12]:
                cells = [f"`{row['bucket']}`", str(row["n"])]
                for model in models:
                    cells.append(format_score(row[model]))
                cells.append(format_score(row["delta"]))
                rows.append(cells)
            lines.extend(markdown_table(["bucket", "n", *[f"`{m}`" for m in models], "delta"], rows))
            lines.append("")

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--review", type=review_arg, action="append", required=True, metavar="MODEL=PATH")
    parser.add_argument("--eval-report", type=review_arg, action="append", default=[], metavar="MODEL=PATH")
    parser.add_argument("--gate-margin-items", type=int, default=3)
    parser.add_argument("--min-bucket-n", type=int, default=4)
    parser.add_argument("--output-json", type=Path, required=True)
    parser.add_argument("--output-md", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    summary = build_summary(
        dataset=args.dataset,
        reviews=args.review,
        eval_reports=args.eval_report,
        gate_margin_items=args.gate_margin_items,
        min_bucket_n=args.min_bucket_n,
    )
    write_json(args.output_json, summary)
    write_markdown(args.output_md, summary)
    print(json.dumps({"models": summary["models"], "pairwise": summary["pairwise"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
