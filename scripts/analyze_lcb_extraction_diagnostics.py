#!/usr/bin/env python3
"""Diagnose LiveCodeBench markdown code-block extraction issues.

The local EvalScope LiveCodeBench adapter extracts the last complete fenced
code block from each model response. This script reads existing EvalScope
prediction/review JSONL files and reports cases where that policy likely
extracts examples or placeholders instead of the intended solution.
"""

from __future__ import annotations

import argparse
import json
import re
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from statistics import mean
from typing import Any


FENCE_RE = re.compile(r"```[^\n`]*\n(.*?)```", re.DOTALL)
LCB_DIR_RE = re.compile(r"lcb_(?P<model>.+?)_(?P<subset>official_v[56]_[^_]+_[^_]+)_(?P<stamp>.+)$")


@dataclass
class RunSummary:
    run_dir: str
    model: str
    subset: str
    n: int
    score: float
    pass_indices: list[int]
    avg_output_tokens: float
    max_output_tokens: int
    avg_chars: float
    max_chars: int
    no_extracted: int
    no_fenced_block: int
    multi_block: int
    placeholder_outputs: int
    long_outputs: int
    likely_last_block_example_failures: list[int]
    likely_placeholder_failures: list[int]
    likely_no_extraction_failures: list[int]
    potential_format_fixed_score_upper_bound: float


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open() as f:
        return [json.loads(line) for line in f if line.strip()]


def read_json(path: Path) -> dict[str, Any]:
    with path.open() as f:
        return json.load(f)


def prediction_text(row: dict[str, Any]) -> str:
    model_output = row.get("model_output") or {}
    choices = model_output.get("choices") or []
    if choices:
        message = choices[0].get("message") or {}
        content = message.get("content")
        if isinstance(content, str):
            return content
    if isinstance(model_output.get("text"), str):
        return model_output["text"]
    if isinstance(row.get("prediction"), str):
        return row["prediction"]
    return ""


def output_tokens(row: dict[str, Any]) -> int:
    usage = (row.get("model_output") or {}).get("usage") or {}
    for key in ("output_tokens", "completion_tokens"):
        value = usage.get(key)
        if isinstance(value, int):
            return value
    return 0


def review_score(row: dict[str, Any]) -> float:
    score = (((row.get("sample_score") or {}).get("score") or {}).get("value") or {}).get("acc")
    try:
        return float(score)
    except (TypeError, ValueError):
        return 0.0


def extracted_prediction(row: dict[str, Any]) -> str:
    value = ((row.get("sample_score") or {}).get("score") or {}).get("extracted_prediction")
    return value if isinstance(value, str) else ""


def first_existing(paths: list[Path]) -> Path:
    for path in paths:
        if path.exists():
            return path
    raise FileNotFoundError("none of these paths exist: " + ", ".join(str(path) for path in paths))


def find_single_file(root: Path, pattern: str) -> Path:
    matches = sorted(root.glob(pattern))
    if not matches:
        raise FileNotFoundError(f"no match under {root}: {pattern}")
    if len(matches) > 1:
        raise RuntimeError(f"multiple matches under {root}: {pattern}: {matches}")
    return matches[0]


def infer_run_name(run_dir: Path, report: dict[str, Any]) -> tuple[str, str]:
    match = LCB_DIR_RE.match(run_dir.name)
    if match:
        return match.group("model"), match.group("subset")
    name = str(report.get("name") or "")
    model = str(report.get("model_name") or name.split("@")[0] or run_dir.name)
    subset = "unknown"
    metrics = report.get("metrics") or []
    try:
        subset = metrics[0]["categories"][0]["subsets"][0]["name"]
    except (IndexError, KeyError, TypeError):
        pass
    return model, subset


def has_solution_shape(text: str) -> bool:
    return bool(re.search(r"\b(class\s+Solution|def\s+\w+\s*\(|import\s+\w+|from\s+\w+\s+import)\b", text))


def has_example_shape(text: str) -> bool:
    lowered = text.lower()
    return any(token in lowered for token in ("example", "usage", "test", "print(", "solution = solution("))


def has_placeholder(text: str) -> bool:
    lowered = text.lower()
    return any(token in lowered for token in ("# your code here", "todo", "pass"))


def summarize_run(run_dir: Path, long_token_threshold: int) -> RunSummary:
    prediction_file = find_single_file(run_dir, "predictions/*/live_code_bench_*.jsonl")
    review_file = find_single_file(run_dir, "reviews/*/live_code_bench_*.jsonl")
    report_file = find_single_file(run_dir, "reports/*/live_code_bench.json")

    predictions = read_jsonl(prediction_file)
    reviews = read_jsonl(review_file)
    report = read_json(report_file)
    model, subset = infer_run_name(run_dir, report)

    pred_by_index = {int(row["index"]): row for row in predictions}
    review_by_index = {int(row["index"]): row for row in reviews}
    indices = sorted(set(pred_by_index) & set(review_by_index))

    pass_indices: list[int] = []
    token_counts: list[int] = []
    char_counts: list[int] = []
    no_extracted = 0
    no_fenced_block = 0
    multi_block = 0
    placeholder_outputs = 0
    long_outputs = 0
    likely_last_block_example_failures: list[int] = []
    likely_placeholder_failures: list[int] = []
    likely_no_extraction_failures: list[int] = []

    for index in indices:
        pred = pred_by_index[index]
        review = review_by_index[index]
        text = prediction_text(pred)
        blocks = FENCE_RE.findall(text)
        extracted = extracted_prediction(review)
        score = review_score(review)
        tokens = output_tokens(pred)

        token_counts.append(tokens)
        char_counts.append(len(text))
        if score > 0:
            pass_indices.append(index)
        if not extracted.strip():
            no_extracted += 1
        if not blocks:
            no_fenced_block += 1
        if len(blocks) > 1:
            multi_block += 1
        if has_placeholder(text):
            placeholder_outputs += 1
        if tokens > long_token_threshold:
            long_outputs += 1

        if score <= 0:
            if not extracted.strip():
                likely_no_extraction_failures.append(index)
            if has_placeholder(text):
                likely_placeholder_failures.append(index)
            if len(blocks) > 1:
                first_block = blocks[0].strip()
                last_block = blocks[-1].strip()
                if has_solution_shape(first_block) and (has_example_shape(last_block) or not has_solution_shape(last_block)):
                    likely_last_block_example_failures.append(index)

    format_fix_candidates = set(likely_last_block_example_failures) | set(likely_no_extraction_failures)
    upper_bound = (len(pass_indices) + len(format_fix_candidates)) / len(indices) if indices else 0.0
    score = float(report.get("score") or 0.0)

    return RunSummary(
        run_dir=str(run_dir),
        model=model,
        subset=subset,
        n=len(indices),
        score=score,
        pass_indices=pass_indices,
        avg_output_tokens=round(mean(token_counts), 2) if token_counts else 0.0,
        max_output_tokens=max(token_counts) if token_counts else 0,
        avg_chars=round(mean(char_counts), 2) if char_counts else 0.0,
        max_chars=max(char_counts) if char_counts else 0,
        no_extracted=no_extracted,
        no_fenced_block=no_fenced_block,
        multi_block=multi_block,
        placeholder_outputs=placeholder_outputs,
        long_outputs=long_outputs,
        likely_last_block_example_failures=likely_last_block_example_failures,
        likely_placeholder_failures=likely_placeholder_failures,
        likely_no_extraction_failures=likely_no_extraction_failures,
        potential_format_fixed_score_upper_bound=round(upper_bound, 4),
    )


def default_run_dirs(eval_results: Path) -> list[Path]:
    return sorted(
        path
        for path in eval_results.glob("lcb_*_0602_*")
        if path.is_dir() and (path / "reports").exists() and (path / "predictions").exists() and (path / "reviews").exists()
    )


def render_markdown(summaries: list[RunSummary]) -> str:
    lines = [
        "# LCB Extraction Diagnostics",
        "",
        f"Generated: {datetime.utcnow().isoformat(timespec='seconds')}Z",
        "",
        "EvalScope LiveCodeBench extracts the last complete fenced code block. "
        "The `format_upper` column is a heuristic upper bound: official passes plus failures where extraction likely "
        "picked the wrong block or extracted nothing. It is not a replacement for re-judging candidates.",
        "",
        "| model | subset | n | score | format_upper | pass | no_extract | multi_block | placeholder | long | likely_wrong_last |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for item in summaries:
        likely = ",".join(map(str, item.likely_last_block_example_failures)) or "-"
        lines.append(
            "| {model} | {subset} | {n} | {score:.4f} | {upper:.4f} | {passes} | {no_extract} | "
            "{multi} | {placeholder} | {long} | {likely} |".format(
                model=item.model,
                subset=item.subset.replace("official_", ""),
                n=item.n,
                score=item.score,
                upper=item.potential_format_fixed_score_upper_bound,
                passes=len(item.pass_indices),
                no_extract=item.no_extracted,
                multi=item.multi_block,
                placeholder=item.placeholder_outputs,
                long=item.long_outputs,
                likely=likely,
            )
        )

    lines.extend(["", "## Per-Run Details", ""])
    for item in summaries:
        lines.extend(
            [
                f"### {item.model} / {item.subset}",
                "",
                f"- passes: {item.pass_indices or []}",
                f"- likely wrong-last-block failures: {item.likely_last_block_example_failures or []}",
                f"- likely no-extraction failures: {item.likely_no_extraction_failures or []}",
                f"- likely placeholder failures: {item.likely_placeholder_failures or []}",
                f"- avg/max output tokens: {item.avg_output_tokens} / {item.max_output_tokens}",
                f"- run dir: `{item.run_dir}`",
                "",
            ]
        )
    return "\n".join(lines)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dirs", nargs="*", type=Path, help="EvalScope LCB result directories.")
    parser.add_argument("--eval-results", type=Path, default=Path("eval_results"))
    parser.add_argument("--output-prefix", type=Path, default=None)
    parser.add_argument("--long-token-threshold", type=int, default=1000)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    run_dirs = args.run_dirs or default_run_dirs(args.eval_results)
    if not run_dirs:
        raise SystemExit("No LCB result directories found.")

    summaries = [summarize_run(path, args.long_token_threshold) for path in run_dirs]
    prefix = args.output_prefix
    if prefix is None:
        stamp = datetime.utcnow().strftime("%Y%m%d_%H%M%S")
        prefix = args.eval_results / f"lcb_extraction_diagnostics_{stamp}"
    prefix.parent.mkdir(parents=True, exist_ok=True)

    json_path = prefix.with_suffix(".json")
    md_path = prefix.with_suffix(".md")
    json_path.write_text(json.dumps([asdict(item) for item in summaries], indent=2, ensure_ascii=False) + "\n")
    md_path.write_text(render_markdown(summaries) + "\n")
    print(f"Wrote {md_path}")
    print(f"Wrote {json_path}")


if __name__ == "__main__":
    main()
