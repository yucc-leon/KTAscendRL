#!/usr/bin/env python3
"""Summarize internal code-eval panel runs and optional LCB correlations."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from statistics import mean
from typing import Any


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text())


def run_arg(value: str) -> tuple[str, Path]:
    if "=" not in value:
        raise argparse.ArgumentTypeError("expected NAME=DIR")
    name, path = value.split("=", 1)
    if not name:
        raise argparse.ArgumentTypeError("run name cannot be empty")
    return name, Path(path)


def score_arg(value: str) -> tuple[str, float]:
    if "=" not in value:
        raise argparse.ArgumentTypeError("expected NAME=SCORE")
    name, score = value.split("=", 1)
    if not name:
        raise argparse.ArgumentTypeError("run name cannot be empty")
    try:
        return name, float(score)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("score must be numeric") from exc


def fmt_float(value: Any, digits: int = 4) -> str:
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    if isinstance(value, int):
        return str(value)
    if value is None:
        return ""
    return str(value)


def list_budget_summaries(panel_dir: Path, split: str) -> dict[int, dict[str, Any]]:
    split_dir = panel_dir / split
    if not split_dir.exists():
        return {}
    out: dict[int, dict[str, Any]] = {}
    for path in sorted(split_dir.glob("budget*.summary.json")):
        text = path.name.removeprefix("budget").removesuffix(".summary.json")
        if not text.isdigit():
            continue
        out[int(text)] = read_json(path)
    return out


def weakest_tags(summary: dict[str, Any] | None, limit: int = 4) -> list[dict[str, Any]]:
    if not summary:
        return []
    tags = summary.get("by_transfer_tag") or {}
    rows = [{"tag": str(tag), "pass_rate": float(score)} for tag, score in tags.items()]
    return sorted(rows, key=lambda row: (row["pass_rate"], row["tag"]))[:limit]


def extract_metrics(name: str, panel_dir: Path, lcb_score: float | None) -> dict[str, Any]:
    v1 = list_budget_summaries(panel_dir, "v1")
    hard = list_budget_summaries(panel_dir, "hard_v1")
    metrics: dict[str, Any] = {
        "run": name,
        "panel_dir": str(panel_dir),
        "lcb_score": lcb_score,
        "v1": v1,
        "hard_v1": hard,
        "weakest_hard_v1_2048_tags": weakest_tags(hard.get(2048)),
    }
    for split_name, summaries in (("v1", v1), ("hard_v1", hard)):
        for budget, summary in summaries.items():
            prefix = f"{split_name}_{budget}"
            metrics[f"{prefix}_pass"] = int(summary.get("pass", 0))
            metrics[f"{prefix}_num_samples"] = int(summary.get("num_samples", 0))
            for key in (
                "pass_rate",
                "mean_partial_score",
                "mean_output_tokens",
                "truncation_rate",
                "think_prefix_rate",
                "unclosed_think_rate",
                "generation_error_rate",
            ):
                value = summary.get(key)
                metrics[f"{prefix}_{key}"] = float(value) if isinstance(value, (int, float)) else None
    return metrics


def pearson(xs: list[float], ys: list[float]) -> float | None:
    if len(xs) < 2 or len(xs) != len(ys):
        return None
    mx, my = mean(xs), mean(ys)
    dx = [x - mx for x in xs]
    dy = [y - my for y in ys]
    sx = math.sqrt(sum(x * x for x in dx))
    sy = math.sqrt(sum(y * y for y in dy))
    if sx == 0 or sy == 0:
        return None
    return sum(x * y for x, y in zip(dx, dy)) / (sx * sy)


def ranks(values: list[float]) -> list[float]:
    indexed = sorted(enumerate(values), key=lambda item: item[1])
    out = [0.0] * len(values)
    i = 0
    while i < len(indexed):
        j = i + 1
        while j < len(indexed) and indexed[j][1] == indexed[i][1]:
            j += 1
        rank = (i + 1 + j) / 2.0
        for k in range(i, j):
            out[indexed[k][0]] = rank
        i = j
    return out


def spearman(xs: list[float], ys: list[float]) -> float | None:
    if len(xs) < 2 or len(xs) != len(ys):
        return None
    return pearson(ranks(xs), ranks(ys))


def numeric_metric_names(rows: list[dict[str, Any]]) -> list[str]:
    blocked = {"lcb_score"}
    names: set[str] = set()
    for row in rows:
        for key, value in row.items():
            if key in blocked:
                continue
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                names.add(key)
    return sorted(names)


def build_correlations(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for metric in numeric_metric_names(rows):
        pairs = [
            (float(row[metric]), float(row["lcb_score"]))
            for row in rows
            if isinstance(row.get(metric), (int, float)) and isinstance(row.get("lcb_score"), (int, float))
        ]
        if len(pairs) < 2:
            continue
        xs = [x for x, _ in pairs]
        ys = [y for _, y in pairs]
        out.append(
            {
                "metric": metric,
                "n": len(pairs),
                "pearson": pearson(xs, ys),
                "spearman": spearman(xs, ys),
            }
        )
    return sorted(
        out,
        key=lambda row: (
            -1 if row["spearman"] is None else -abs(float(row["spearman"])),
            -1 if row["pearson"] is None else -abs(float(row["pearson"])),
            row["metric"],
        ),
    )


def diagnose(row: dict[str, Any]) -> list[str]:
    notes: list[str] = []
    hard_2048 = row.get("hard_v1_2048_pass_rate")
    hard_1024 = row.get("hard_v1_1024_pass_rate")
    v1_2048_unclosed = row.get("v1_2048_unclosed_think_rate")
    hard_2048_unclosed = row.get("hard_v1_2048_unclosed_think_rate")
    hard_2048_trunc = row.get("hard_v1_2048_truncation_rate")
    hard_2048_think = row.get("hard_v1_2048_think_prefix_rate")
    v1_2048_think = row.get("v1_2048_think_prefix_rate")
    if (
        isinstance(hard_2048_think, float)
        and isinstance(v1_2048_think, float)
        and hard_2048_think < 0.5
        and v1_2048_think < 0.5
    ):
        notes.append("does not enter thinking; compare as a separate inference mode")
    if isinstance(v1_2048_unclosed, float) and v1_2048_unclosed >= 0.15:
        notes.append("v1 indicates answer-emission pressure at 2048")
    if isinstance(hard_2048_unclosed, float) and hard_2048_unclosed >= 0.15:
        notes.append("hard_v1 still has unclosed thinking at 2048")
    if isinstance(hard_2048_trunc, float) and hard_2048_trunc >= 0.15:
        notes.append("hard_v1 still truncates at 2048")
    if isinstance(hard_1024, float) and isinstance(hard_2048, float) and hard_2048 - hard_1024 >= 0.15:
        notes.append("hard_v1 is budget-sensitive between 1024 and 2048")
    if isinstance(hard_2048, float) and hard_2048 < 0.6:
        notes.append("hard_v1 capability score is low")
    if not notes:
        notes.append("no major panel-level warning")
    return notes


def build_summary(runs: list[tuple[str, Path]], lcb_scores: dict[str, float]) -> dict[str, Any]:
    rows = [extract_metrics(name, path, lcb_scores.get(name)) for name, path in runs]
    for row in rows:
        row["diagnosis"] = diagnose(row)
    return {
        "runs": rows,
        "correlations": build_correlations(rows),
        "notes": [
            "Correctness is deterministic execution only; no LLM judge.",
            "Use v1 as a budget/answer-emission diagnostic and hard_v1@2048 as the short-output capability point.",
            "Correlation rows are only meaningful after enough checkpoints have LCB scores.",
        ],
    }


def write_markdown(path: Path, summary: dict[str, Any]) -> None:
    rows = summary["runs"]
    lines = [
        "# Internal Code Eval Panel Summary",
        "",
        "## Runs",
        "",
        (
            "| run | LCB | v1 512 | v1 1024 | v1 2048 | hard 1024 | hard 2048 | "
            "hard out_tok | hard trunc | hard unclosed | diagnosis |"
        ),
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for row in rows:
        diagnosis = "; ".join(row.get("diagnosis", []))
        lines.append(
            "| `{}` | {} | {} | {} | {} | {} | {} | {} | {} | {} | {} |".format(
                row["run"],
                fmt_float(row.get("lcb_score")),
                fmt_float(row.get("v1_512_pass_rate")),
                fmt_float(row.get("v1_1024_pass_rate")),
                fmt_float(row.get("v1_2048_pass_rate")),
                fmt_float(row.get("hard_v1_1024_pass_rate")),
                fmt_float(row.get("hard_v1_2048_pass_rate")),
                fmt_float(row.get("hard_v1_2048_mean_output_tokens"), 1),
                fmt_float(row.get("hard_v1_2048_truncation_rate")),
                fmt_float(row.get("hard_v1_2048_unclosed_think_rate")),
                diagnosis,
            )
        )

    lines.extend(["", "## Weakest hard_v1@2048 Transfer Tags", ""])
    for row in rows:
        tags = row.get("weakest_hard_v1_2048_tags") or []
        rendered = ", ".join(f"{item['tag']}={item['pass_rate']:.4f}" for item in tags) or "n/a"
        lines.append(f"- `{row['run']}`: {rendered}")

    correlations = summary.get("correlations", [])
    if correlations:
        lines.extend(
            [
                "",
                "## LCB Correlations",
                "",
                "| metric | n | Pearson | Spearman |",
                "|---|---:|---:|---:|",
            ]
        )
        for row in correlations[:20]:
            lines.append(
                "| `{}` | {} | {} | {} |".format(
                    row["metric"],
                    row["n"],
                    fmt_float(row.get("pearson")),
                    fmt_float(row.get("spearman")),
                )
            )

    lines.extend(["", "## Notes", ""])
    for note in summary.get("notes", []):
        lines.append(f"- {note}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines).rstrip() + "\n")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", action="append", type=run_arg, required=True, help="NAME=panel_dir")
    parser.add_argument("--lcb-score", action="append", type=score_arg, default=[], help="NAME=SCORE")
    parser.add_argument("--output-json", type=Path, default=None)
    parser.add_argument("--output-md", type=Path, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    lcb_scores = dict(args.lcb_score)
    summary = build_summary(args.run, lcb_scores)
    if args.output_json:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n")
    if args.output_md:
        write_markdown(args.output_md, summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
