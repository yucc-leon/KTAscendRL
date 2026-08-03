#!/usr/bin/env python3
"""Summarize budget-aware code eval scores into trend and diagnosis reports."""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean
from typing import Any


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open() as f:
        return [json.loads(line) for line in f if line.strip()]


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")


def score_arg(value: str) -> tuple[str, Path]:
    if "=" not in value:
        raise argparse.ArgumentTypeError("expected NAME=PATH")
    name, path = value.split("=", 1)
    if not name:
        raise argparse.ArgumentTypeError("name cannot be empty")
    return name, Path(path)


def pass_rate(rows: list[dict[str, Any]]) -> float:
    return mean([float(bool(row.get("passed"))) for row in rows]) if rows else 0.0


def mean_field(rows: list[dict[str, Any]], field: str) -> float | None:
    values = [row.get(field) for row in rows if isinstance(row.get(field), (int, float))]
    return mean(values) if values else None


def group_rows(rows: list[dict[str, Any]], key: str) -> dict[str, list[dict[str, Any]]]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        value = row.get(key)
        if isinstance(value, list):
            for item in value:
                grouped[str(item)].append(row)
        else:
            grouped[str(value)].append(row)
    return dict(grouped)


def summarize_groups(rows: list[dict[str, Any]], key: str) -> dict[str, dict[str, Any]]:
    return {
        bucket: {"n": len(items), "pass_rate": pass_rate(items)}
        for bucket, items in sorted(group_rows(rows, key).items())
    }


def summarize_run(rows: list[dict[str, Any]]) -> dict[str, Any]:
    failures = Counter(str(row.get("failure_type")) for row in rows)
    generation_errors = [row for row in rows if row.get("generation_error") is not None]
    truncated = [row for row in rows if row.get("finish_reason") == "length"]
    return {
        "num_samples": len(rows),
        "pass": sum(1 for row in rows if row.get("passed")),
        "pass_rate": pass_rate(rows),
        "mean_partial_score": mean_field(rows, "score"),
        "mean_output_chars": mean_field(rows, "output_chars"),
        "mean_output_tokens": mean_field(rows, "output_tokens"),
        "truncation_rate": len(truncated) / len(rows) if rows else 0.0,
        "generation_error_rate": len(generation_errors) / len(rows) if rows else 0.0,
        "think_prefix_rate": mean([float(bool(row.get("has_think_prefix"))) for row in rows])
        if rows and "has_think_prefix" in rows[0]
        else None,
        "unclosed_think_rate": mean([float(bool(row.get("unclosed_think"))) for row in rows])
        if rows and "unclosed_think" in rows[0]
        else None,
        "failure_types": dict(sorted(failures.items())),
        "by_budget": summarize_groups(rows, "max_tokens"),
        "by_task_type": summarize_groups(rows, "task_type"),
        "by_protocol": summarize_groups(rows, "protocol"),
        "by_difficulty": summarize_groups(rows, "difficulty"),
        "by_domain_tag": summarize_groups(rows, "domain_tags"),
        "by_transfer_tag": summarize_groups(rows, "transfer_tags"),
    }


def compare_runs(left_rows: list[dict[str, Any]], right_rows: list[dict[str, Any]], margin_items: int) -> dict[str, Any]:
    left = {(str(row.get("sample_id")), str(row.get("max_tokens"))): row for row in left_rows}
    right = {(str(row.get("sample_id")), str(row.get("max_tokens"))): row for row in right_rows}
    keys = sorted(set(left) & set(right))
    left_pass = sum(1 for key in keys if left[key].get("passed"))
    right_pass = sum(1 for key in keys if right[key].get("passed"))
    diff = right_pass - left_pass
    if abs(diff) < margin_items:
        verdict = "uncertain"
    elif diff > 0:
        verdict = "right_better"
    else:
        verdict = "left_better"
    changed = [
        {
            "sample_id": key[0],
            "max_tokens": key[1],
            "left_passed": bool(left[key].get("passed")),
            "right_passed": bool(right[key].get("passed")),
            "left_failure": left[key].get("failure_type"),
            "right_failure": right[key].get("failure_type"),
        }
        for key in keys
        if bool(left[key].get("passed")) != bool(right[key].get("passed"))
    ]
    return {
        "matched_items": len(keys),
        "left_pass": left_pass,
        "right_pass": right_pass,
        "diff_items_right_minus_left": diff,
        "diff_score_right_minus_left": diff / len(keys) if keys else 0.0,
        "margin_items": margin_items,
        "verdict": verdict,
        "changed_items": changed,
    }


def group_delta(
    left_summary: dict[str, Any],
    right_summary: dict[str, Any],
    group_key: str,
    min_n: int,
) -> list[dict[str, Any]]:
    left = left_summary.get(group_key, {})
    right = right_summary.get(group_key, {})
    rows: list[dict[str, Any]] = []
    for bucket in sorted(set(left) & set(right)):
        n = min(int(left[bucket]["n"]), int(right[bucket]["n"]))
        if n < min_n:
            continue
        left_score = float(left[bucket]["pass_rate"])
        right_score = float(right[bucket]["pass_rate"])
        rows.append(
            {
                "bucket": bucket,
                "n": n,
                "left": left_score,
                "right": right_score,
                "delta_right_minus_left": right_score - left_score,
            }
        )
    return sorted(rows, key=lambda row: (abs(row["delta_right_minus_left"]), row["n"]), reverse=True)


def build_summary(
    score_files: list[tuple[str, Path]],
    margin_items: int,
    min_bucket_n: int,
) -> dict[str, Any]:
    runs = {name: read_jsonl(path) for name, path in score_files}
    summaries = {name: summarize_run(rows) for name, rows in runs.items()}
    models = list(runs)
    pairwise = None
    deltas: dict[str, Any] = {}
    if len(models) == 2:
        left, right = models
        pairwise = compare_runs(runs[left], runs[right], margin_items)
        for key in ("by_budget", "by_task_type", "by_protocol", "by_difficulty", "by_domain_tag", "by_transfer_tag"):
            deltas[key] = group_delta(summaries[left], summaries[right], key, min_bucket_n)
    return {
        "runs": summaries,
        "pairwise": pairwise,
        "deltas": deltas,
        "notes": [
            "Correctness is deterministic execution only; no LLM judge.",
            "Use this for internal short-budget trend and diagnosis, not public benchmark claims.",
        ],
    }


def fmt_float(value: Any) -> str:
    if isinstance(value, float):
        return f"{value:.4f}"
    if value is None:
        return ""
    return str(value)


def write_markdown(path: Path, summary: dict[str, Any]) -> None:
    lines: list[str] = ["# Budget Code Eval Report", ""]
    pairwise = summary.get("pairwise")
    if pairwise:
        lines.extend(
            [
                "## Gate",
                "",
                f"Verdict: `{pairwise['verdict']}`.",
                (
                    f"Delta: {pairwise['diff_items_right_minus_left']} items "
                    f"({pairwise['diff_score_right_minus_left']:.4f}); "
                    f"margin = {pairwise['margin_items']} items."
                ),
                "",
            ]
        )
    lines.extend(
        [
            "## Runs",
            "",
            "| run | n | pass | pass_rate | partial | out_tok | trunc | think | unclosed | failures |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---|",
        ]
    )
    for name, run in summary["runs"].items():
        failures = ", ".join(f"{k}:{v}" for k, v in run["failure_types"].items())
        lines.append(
            "| `{}` | {} | {} | {} | {} | {} | {} | {} | {} | {} |".format(
                name,
                run["num_samples"],
                run["pass"],
                fmt_float(run["pass_rate"]),
                fmt_float(run["mean_partial_score"]),
                fmt_float(run["mean_output_tokens"]),
                fmt_float(run["truncation_rate"]),
                fmt_float(run.get("think_prefix_rate")),
                fmt_float(run.get("unclosed_think_rate")),
                failures,
            )
        )
    lines.append("")
    for group_key, title in (
        ("by_budget", "Budget Curve"),
        ("by_task_type", "Task Type"),
        ("by_protocol", "Protocol"),
        ("by_domain_tag", "Domain Tags"),
        ("by_transfer_tag", "Transfer Tags"),
    ):
        lines.extend([f"## {title}", "", "| bucket | run | n | pass_rate |", "|---|---|---:|---:|"])
        for name, run in summary["runs"].items():
            for bucket, row in run[group_key].items():
                lines.append(f"| `{bucket}` | `{name}` | {row['n']} | {row['pass_rate']:.4f} |")
        lines.append("")
    if summary.get("deltas"):
        lines.extend(["## Largest Deltas", ""])
        for key in ("by_budget", "by_task_type", "by_protocol", "by_domain_tag", "by_transfer_tag"):
            rows = summary["deltas"].get(key, [])[:8]
            if not rows:
                continue
            lines.extend([f"### {key}", "", "| bucket | n | left | right | delta |", "|---|---:|---:|---:|---:|"])
            for row in rows:
                lines.append(
                    f"| `{row['bucket']}` | {row['n']} | {row['left']:.4f} | "
                    f"{row['right']:.4f} | {row['delta_right_minus_left']:.4f} |"
                )
            lines.append("")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines).rstrip() + "\n")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--score", action="append", type=score_arg, required=True, help="NAME=score.jsonl")
    parser.add_argument("--gate-margin-items", type=int, default=2)
    parser.add_argument("--min-bucket-n", type=int, default=2)
    parser.add_argument("--output-json", type=Path, default=None)
    parser.add_argument("--output-md", type=Path, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    summary = build_summary(args.score, args.gate_margin_items, args.min_bucket_n)
    if args.output_json:
        write_json(args.output_json, summary)
    if args.output_md:
        write_markdown(args.output_md, summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
