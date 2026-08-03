#!/usr/bin/env python3
"""Build a CodeRL parquet subset from rollout-density diagnostics.

The rollout log prompt is not always byte-identical to the source parquet
prompt. This tool first tries exact normalized hashes, then a conservative
unique-prefix fallback so density probes can be joined back to the training
rows without hand editing parquet files.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
from pathlib import Path
from typing import Any

import pandas as pd


ROLE_PREFIX_RE = re.compile(r"^(user|assistant|system)\n", re.IGNORECASE)


def normalize_prompt(text: str) -> str:
    text = ROLE_PREFIX_RE.sub("", text or "").strip()
    text = re.sub(r"\s+", " ", text)
    return text


def prompt_key(text: str) -> str:
    return hashlib.sha256(normalize_prompt(text).encode("utf-8")).hexdigest()[:16]


def prompt_content(value: Any) -> str:
    if hasattr(value, "tolist"):
        value = value.tolist()
    if isinstance(value, list) and value:
        first = value[0]
        if isinstance(first, dict):
            return str(first.get("content", ""))
    if isinstance(value, tuple) and value:
        first = value[0]
        if isinstance(first, dict):
            return str(first.get("content", ""))
    return str(value)


def normalized_head(text: str, chars: int) -> str:
    return normalize_prompt(text)[:chars]


def read_density(path: Path) -> dict[str, dict[str, str]]:
    rows: dict[str, dict[str, str]] = {}
    with path.open(encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            rows[row["prompt_key"]] = row
    return rows


def find_density_row(
    source_key: str,
    source_text: str,
    density: dict[str, dict[str, str]],
    fuzzy_prefix_chars: int,
) -> tuple[dict[str, str] | None, str]:
    exact = density.get(source_key)
    if exact is not None:
        return exact, "exact"

    if fuzzy_prefix_chars <= 0:
        return None, "unmatched"

    source_head = normalized_head(source_text, fuzzy_prefix_chars)
    if not source_head:
        return None, "unmatched"

    matches: list[dict[str, str]] = []
    for row in density.values():
        density_head = normalize_prompt(row.get("input_head", ""))
        if source_head in density_head or density_head[:fuzzy_prefix_chars] in source_head:
            matches.append(row)

    if len(matches) == 1:
        return matches[0], "prefix"
    if len(matches) > 1:
        return None, "ambiguous_prefix"
    return None, "unmatched"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", type=Path, required=True, help="Directory containing train.parquet")
    parser.add_argument("--density-csv", type=Path, required=True, help="prompt_density.csv from analyze_coderl_rollout_density.py")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--min-attempts", type=int, default=4)
    parser.add_argument("--min-pass-rate", type=float, default=0.01)
    parser.add_argument("--max-pass-rate", type=float, default=0.99)
    parser.add_argument("--max-rows", type=int, default=0, help="0 means no cap")
    parser.add_argument("--fuzzy-prefix-chars", type=int, default=160, help="0 disables prefix fallback")
    parser.add_argument(
        "--rank-by",
        choices=["variance", "pass_rate"],
        default="variance",
        help="variance ranks p*(1-p) first; pass_rate ranks harder selected rows first",
    )
    parser.add_argument("--validation-copy", action="store_true", help="Write selected rows to validation.parquet too")
    args = parser.parse_args()

    source_train = args.source_dir / "train.parquet"
    if not source_train.is_file():
        raise SystemExit(f"Missing source parquet: {source_train}")

    density = read_density(args.density_csv)
    df = pd.read_parquet(source_train).copy()
    df["_prompt_text"] = df["prompt"].map(prompt_content)
    df["_prompt_key"] = df["_prompt_text"].map(prompt_key)

    annotations: dict[int, dict[str, Any]] = {}
    match_status_counts: dict[str, int] = {}
    for idx, source_row in df.iterrows():
        row, match_status = find_density_row(
            str(source_row["_prompt_key"]),
            str(source_row["_prompt_text"]),
            density,
            args.fuzzy_prefix_chars,
        )
        match_status_counts[match_status] = match_status_counts.get(match_status, 0) + 1
        if row is None:
            continue

        attempts = int(row["attempts"])
        pass_rate = float(row["pass_rate"])
        if attempts < args.min_attempts:
            continue
        if not (args.min_pass_rate <= pass_rate <= args.max_pass_rate):
            continue
        annotations[int(idx)] = {
            "density_prompt_key": row["prompt_key"],
            "attempts": attempts,
            "pass_count": int(row["pass_count"]),
            "pass_rate": pass_rate,
            "match_status": match_status,
            "variance": pass_rate * (1.0 - pass_rate),
        }

    selected = df.loc[list(annotations)].copy() if annotations else df.head(0).copy()
    selected["_density_prompt_key"] = [annotations[int(idx)]["density_prompt_key"] for idx in selected.index]
    selected["_density_attempts"] = [annotations[int(idx)]["attempts"] for idx in selected.index]
    selected["_density_pass_count"] = [annotations[int(idx)]["pass_count"] for idx in selected.index]
    selected["_density_pass_rate"] = [annotations[int(idx)]["pass_rate"] for idx in selected.index]
    selected["_density_match_status"] = [annotations[int(idx)]["match_status"] for idx in selected.index]
    selected["_density_variance"] = [annotations[int(idx)]["variance"] for idx in selected.index]
    if args.rank_by == "variance":
        selected = selected.sort_values(
            ["_density_variance", "_density_attempts", "_density_pass_rate"],
            ascending=[False, False, True],
        )
    else:
        selected = selected.sort_values(["_density_pass_rate", "_density_attempts"], ascending=[True, False])
    if args.max_rows and len(selected) > args.max_rows:
        selected = selected.head(args.max_rows)

    output_cols = [c for c in selected.columns if not c.startswith("_")]
    args.output_dir.mkdir(parents=True, exist_ok=True)
    selected[output_cols].to_parquet(args.output_dir / "train.parquet", index=False)
    if args.validation_copy:
        selected[output_cols].to_parquet(args.output_dir / "validation.parquet", index=False)
    else:
        selected[output_cols].head(max(1, min(20, len(selected)))).to_parquet(args.output_dir / "validation.parquet", index=False)

    report_rows = []
    for _, row in selected.iterrows():
        extra = row.get("extra_info")
        if hasattr(extra, "tolist"):
            extra = extra.tolist()
        report_rows.append(
            {
                "source_prompt_key": row["_prompt_key"],
                "density_prompt_key": row["_density_prompt_key"],
                "match_status": row["_density_match_status"],
                "extra_info": extra,
                "attempts": int(row["_density_attempts"]),
                "pass_count": int(row["_density_pass_count"]),
                "pass_rate": float(row["_density_pass_rate"]),
                "variance": float(row["_density_variance"]),
                "prompt_head": normalize_prompt(row["_prompt_text"])[:240],
            }
        )
    report = {
        "source_dir": str(args.source_dir),
        "density_csv": str(args.density_csv),
        "output_dir": str(args.output_dir),
        "criteria": {
            "min_attempts": args.min_attempts,
            "min_pass_rate": args.min_pass_rate,
            "max_pass_rate": args.max_pass_rate,
            "max_rows": args.max_rows,
            "fuzzy_prefix_chars": args.fuzzy_prefix_chars,
            "rank_by": args.rank_by,
        },
        "match_status_counts": match_status_counts,
        "source_rows": len(df),
        "selected_rows": len(selected),
        "rows": report_rows,
    }
    (args.output_dir / "density_subset_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({k: report[k] for k in ["source_rows", "selected_rows", "output_dir", "criteria"]}, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
