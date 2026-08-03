#!/usr/bin/env python3
"""Analyze CodeRL rollout reward density by prompt and step.

This is intended for full-pass-only CodeRL runs. It does not change rewards;
it reports whether each prompt has useful within-group reward variance:

- all 0: no policy-gradient signal for that prompt group
- all 1: no policy-gradient signal for that prompt group
- mixed: useful signal under GRPO-style grouped advantages
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any


ROLE_PREFIX_RE = re.compile(r"^(user|assistant|system)\n", re.IGNORECASE)


def normalize_prompt(text: str) -> str:
    text = ROLE_PREFIX_RE.sub("", text or "").strip()
    text = re.sub(r"\s+", " ", text)
    return text


def prompt_key(text: str) -> str:
    return hashlib.sha256(normalize_prompt(text).encode("utf-8")).hexdigest()[:16]


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open(encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            if not line.strip():
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON in {path}:{line_no}: {exc}") from exc
    return rows


def iter_rollouts(rollout_dir: Path, steps: set[int] | None) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for path in sorted(rollout_dir.glob("*.jsonl"), key=lambda p: int(p.stem) if p.stem.isdigit() else p.stem):
        for row in read_jsonl(path):
            step = int(row.get("step", path.stem))
            if steps is not None and step not in steps:
                continue
            row["_path"] = str(path)
            row["_step"] = step
            row["_prompt_key"] = prompt_key(str(row.get("input", "")))
            rows.append(row)
    return rows


def score_is_pass(row: dict[str, Any], pass_score: float) -> bool:
    try:
        score = float(row.get("score", 0.0) or 0.0)
    except (TypeError, ValueError):
        score = 0.0
    return score >= pass_score


def write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rollout-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--steps", default="", help="Optional comma-separated step list, e.g. 1,2,40")
    parser.add_argument("--min-step", type=int, default=None)
    parser.add_argument("--max-step", type=int, default=None)
    parser.add_argument("--pass-score", type=float, default=1.0)
    args = parser.parse_args()

    explicit_steps = {int(x) for x in args.steps.split(",") if x.strip()} if args.steps.strip() else None
    rows = iter_rollouts(args.rollout_dir, explicit_steps)
    if args.min_step is not None:
        rows = [r for r in rows if int(r["_step"]) >= args.min_step]
    if args.max_step is not None:
        rows = [r for r in rows if int(r["_step"]) <= args.max_step]
    if not rows:
        raise SystemExit(f"No rollout rows found in {args.rollout_dir}")

    by_prompt: dict[str, list[dict[str, Any]]] = defaultdict(list)
    by_step_prompt: dict[tuple[int, str], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        by_prompt[row["_prompt_key"]].append(row)
        by_step_prompt[(int(row["_step"]), row["_prompt_key"])].append(row)

    prompt_rows: list[dict[str, Any]] = []
    for key, group in sorted(by_prompt.items()):
        pass_count = sum(score_is_pass(row, args.pass_score) for row in group)
        total_count = len(group)
        reason_counts = Counter(str(row.get("reason", "")) for row in group)
        steps = sorted({int(row["_step"]) for row in group})
        raw_scores = [float(row.get("raw_score", 0.0) or 0.0) for row in group]
        passed_cases = [int(row.get("passed", 0) or 0) for row in group]
        total_cases = [int(row.get("total", 0) or 0) for row in group]
        first_input = str(group[0].get("input", ""))
        prompt_rows.append(
            {
                "prompt_key": key,
                "attempts": total_count,
                "pass_count": pass_count,
                "pass_rate": f"{pass_count / total_count:.6f}",
                "mixed": int(0 < pass_count < total_count),
                "all_zero": int(pass_count == 0),
                "all_one": int(pass_count == total_count),
                "first_step": steps[0],
                "last_step": steps[-1],
                "step_count": len(steps),
                "mean_raw_score": f"{sum(raw_scores) / len(raw_scores):.6f}",
                "mean_cases_passed": f"{sum(passed_cases) / len(passed_cases):.3f}",
                "mean_cases_total": f"{sum(total_cases) / len(total_cases):.3f}",
                "top_reasons": json.dumps(reason_counts.most_common(5), ensure_ascii=False),
                "input_head": normalize_prompt(first_input)[:240],
            }
        )

    step_group_rows: list[dict[str, Any]] = []
    step_summary: dict[int, Counter[str]] = defaultdict(Counter)
    for (step, key), group in sorted(by_step_prompt.items()):
        pass_count = sum(score_is_pass(row, args.pass_score) for row in group)
        attempts = len(group)
        status = "mixed" if 0 < pass_count < attempts else ("all_one" if pass_count == attempts else "all_zero")
        step_summary[step][status] += 1
        step_summary[step]["groups"] += 1
        step_summary[step]["attempts"] += attempts
        step_summary[step]["passes"] += pass_count
        step_group_rows.append(
            {
                "step": step,
                "prompt_key": key,
                "attempts": attempts,
                "pass_count": pass_count,
                "pass_rate": f"{pass_count / attempts:.6f}",
                "status": status,
            }
        )

    step_rows = []
    for step, counts in sorted(step_summary.items()):
        groups = counts["groups"]
        attempts = counts["attempts"]
        passes = counts["passes"]
        step_rows.append(
            {
                "step": step,
                "groups": groups,
                "attempts": attempts,
                "passes": passes,
                "pass_rate": f"{passes / attempts:.6f}" if attempts else "0.000000",
                "mixed_groups": counts["mixed"],
                "all_zero_groups": counts["all_zero"],
                "all_one_groups": counts["all_one"],
                "mixed_group_rate": f"{counts['mixed'] / groups:.6f}" if groups else "0.000000",
            }
        )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_csv(
        args.output_dir / "prompt_density.csv",
        prompt_rows,
        [
            "prompt_key",
            "attempts",
            "pass_count",
            "pass_rate",
            "mixed",
            "all_zero",
            "all_one",
            "first_step",
            "last_step",
            "step_count",
            "mean_raw_score",
            "mean_cases_passed",
            "mean_cases_total",
            "top_reasons",
            "input_head",
        ],
    )
    write_csv(args.output_dir / "step_group_density.csv", step_group_rows, ["step", "prompt_key", "attempts", "pass_count", "pass_rate", "status"])
    write_csv(
        args.output_dir / "step_summary.csv",
        step_rows,
        ["step", "groups", "attempts", "passes", "pass_rate", "mixed_groups", "all_zero_groups", "all_one_groups", "mixed_group_rate"],
    )

    total_groups = len(step_group_rows)
    mixed_groups = sum(1 for row in step_group_rows if row["status"] == "mixed")
    summary = {
        "rollout_dir": str(args.rollout_dir),
        "rows": len(rows),
        "prompt_count": len(prompt_rows),
        "step_group_count": total_groups,
        "mixed_step_groups": mixed_groups,
        "mixed_step_group_rate": mixed_groups / total_groups if total_groups else 0.0,
        "pass_rate": sum(score_is_pass(row, args.pass_score) for row in rows) / len(rows),
        "outputs": {
            "prompt_density": str(args.output_dir / "prompt_density.csv"),
            "step_group_density": str(args.output_dir / "step_group_density.csv"),
            "step_summary": str(args.output_dir / "step_summary.csv"),
        },
    }
    (args.output_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
