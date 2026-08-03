#!/usr/bin/env python3
"""Re-score existing EvalScope LiveCodeBench outputs with extraction variants."""

from __future__ import annotations

import argparse
import json
import re
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import yaml
from evalscope.benchmarks.live_code_bench.evaluate_utils import codegen_metrics
from evalscope.benchmarks.live_code_bench.load_utils import transform


FENCE_RE = re.compile(r"```[^\n`]*\n(.*?)```", re.DOTALL)


@dataclass
class VariantScore:
    score: float
    pass_indices: list[int]


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open() as f:
        return [json.loads(line) for line in f if line.strip()]


def find_single_file(root: Path, pattern: str) -> Path:
    matches = sorted(root.glob(pattern))
    if not matches:
        raise FileNotFoundError(f"no match under {root}: {pattern}")
    if len(matches) > 1:
        raise RuntimeError(f"multiple matches under {root}: {pattern}: {matches}")
    return matches[0]


def prediction_text(row: dict[str, Any]) -> str:
    choices = ((row.get("model_output") or {}).get("choices") or [])
    if choices:
        message = choices[0].get("message") or {}
        content = message.get("content")
        if isinstance(content, str):
            return content
    return ""


def official_extracted(row: dict[str, Any]) -> str:
    value = ((row.get("sample_score") or {}).get("score") or {}).get("extracted_prediction")
    return value if isinstance(value, str) else ""


def official_acc(row: dict[str, Any]) -> float:
    value = (((row.get("sample_score") or {}).get("score") or {}).get("value") or {}).get("acc")
    try:
        return float(value)
    except (TypeError, ValueError):
        return 0.0


def solution_like(block: str) -> bool:
    return bool(re.search(r"\b(class\s+Solution|def\s+\w+\s*\(|import\s+\w+|from\s+\w+\s+import)\b", block))


def example_like(block: str) -> bool:
    lowered = block.lower()
    return "example" in lowered or "usage" in lowered or "print(" in lowered or "solution = solution(" in lowered


def first_solution_block(blocks: list[str]) -> str:
    for block in blocks:
        if solution_like(block) and not example_like(block):
            return block.strip()
    for block in blocks:
        if solution_like(block):
            return block.strip()
    return blocks[0].strip() if blocks else ""


def load_dataset_samples(run_dir: Path, indices: list[int]) -> dict[int, str]:
    config = yaml.safe_load(find_single_file(run_dir, "configs/task_config.yaml").read_text())
    dataset_cfg = config["dataset_args"]["live_code_bench"]
    dataset_dir = Path(dataset_cfg["dataset_id"])
    subset = dataset_cfg["subset_list"][0]
    rows = [transform(row) for row in read_jsonl(dataset_dir / f"{subset}.jsonl")]
    return {index: rows[index]["evaluation_sample"] for index in indices}


def evaluate_variant(indices: list[int], references_by_index: dict[int, str], predictions_by_index: dict[int, str],
                     timeout: int, debug: bool) -> VariantScore:
    references = [{"input_output": references_by_index[index]} for index in indices]
    predictions = [[predictions_by_index.get(index, "")] for index in indices]
    metrics, eval_results, _ = codegen_metrics(
        references,
        predictions,
        k_list=[1],
        num_process_evaluate=1,
        timeout=timeout,
        debug=debug,
    )
    pass_indices: list[int] = []
    for position, index in enumerate(indices):
        result = eval_results.get(position) or eval_results.get(str(position))
        value = None
        try:
            value = result[0][0]
        except (TypeError, IndexError):
            pass
        if value is True or value == 1:
            pass_indices.append(index)
    score = float(metrics["pass@1"]) / 100.0
    return VariantScore(score=round(score, 4), pass_indices=pass_indices)


def rescore_run(run_dir: Path, include_oracle: bool, selected_indices: set[int] | None = None) -> dict[str, Any]:
    pred_rows = read_jsonl(find_single_file(run_dir, "predictions/*/live_code_bench_*.jsonl"))
    review_rows = read_jsonl(find_single_file(run_dir, "reviews/*/live_code_bench_*.jsonl"))
    config = yaml.safe_load(find_single_file(run_dir, "configs/task_config.yaml").read_text())
    dataset_cfg = config["dataset_args"]["live_code_bench"]
    timeout = int(dataset_cfg.get("review_timeout") or 30)
    debug = bool((dataset_cfg.get("extra_params") or {}).get("debug", False))

    pred_by_index = {int(row["index"]): row for row in pred_rows}
    review_by_index = {int(row["index"]): row for row in review_rows}
    indices = sorted(set(pred_by_index) & set(review_by_index))
    if selected_indices is not None:
        indices = [index for index in indices if index in selected_indices]
    references = load_dataset_samples(run_dir, indices)

    variants: dict[str, dict[int, str]] = {
        "official_extracted": {},
        "first_block": {},
        "last_block": {},
        "first_solution_block": {},
    }
    all_blocks: dict[int, list[str]] = {}
    for index in indices:
        text = prediction_text(pred_by_index[index])
        blocks = [block.strip() for block in FENCE_RE.findall(text)]
        all_blocks[index] = blocks
        variants["official_extracted"][index] = official_extracted(review_by_index[index])
        variants["first_block"][index] = blocks[0] if blocks else ""
        variants["last_block"][index] = blocks[-1] if blocks else ""
        variants["first_solution_block"][index] = first_solution_block(blocks)

    scores = {
        name: evaluate_variant(indices, references, predictions, timeout=timeout, debug=debug)
        for name, predictions in variants.items()
    }

    oracle_pass: set[int] = set(scores["official_extracted"].pass_indices)
    block_outcomes: dict[int, list[int]] = {}
    if include_oracle:
        max_blocks = max((len(blocks) for blocks in all_blocks.values()), default=0)
        for block_idx in range(max_blocks):
            predictions = {
                index: blocks[block_idx] if block_idx < len(blocks) else ""
                for index, blocks in all_blocks.items()
            }
            block_score = evaluate_variant(indices, references, predictions, timeout=timeout, debug=debug)
            for index in block_score.pass_indices:
                oracle_pass.add(index)
                block_outcomes.setdefault(index, []).append(block_idx)

    official_pass = [index for index in indices if official_acc(review_by_index[index]) > 0]
    return {
        "run_dir": str(run_dir),
        "dataset_id": str(dataset_cfg["dataset_id"]),
        "subset": dataset_cfg["subset_list"][0],
        "n": len(indices),
        "official_review": {
            "score": round(len(official_pass) / len(indices), 4) if indices else 0.0,
            "pass_indices": official_pass,
        },
        "variants": {name: score.__dict__ for name, score in scores.items()},
        "any_code_block_oracle": {
            "score": round(len(oracle_pass) / len(indices), 4) if indices else 0.0,
            "pass_indices": sorted(oracle_pass),
            "new_pass_indices": sorted(oracle_pass - set(official_pass)),
            "passing_block_indices": {str(key): value for key, value in sorted(block_outcomes.items())},
            "enabled": include_oracle,
        },
    }


def render_markdown(results: list[dict[str, Any]]) -> str:
    lines = [
        "# LCB Extraction Variant Re-Score",
        "",
        f"Generated: {datetime.utcnow().isoformat(timespec='seconds')}Z",
        "",
        "| run | subset | official | first | last | first_solution | any_block_oracle | oracle_new |",
        "|---|---:|---:|---:|---:|---:|---:|---|",
    ]
    for result in results:
        run = Path(result["run_dir"]).name
        variants = result["variants"]
        oracle = result["any_code_block_oracle"]
        oracle_score = f"{oracle['score']:.4f}" if oracle.get("enabled") else "disabled"
        lines.append(
            "| {run} | {subset} | {official:.4f} | {first:.4f} | {last:.4f} | {first_solution:.4f} | "
            "{oracle} | {new} |".format(
                run=run,
                subset=result["subset"].replace("official_", ""),
                official=result["official_review"]["score"],
                first=variants["first_block"]["score"],
                last=variants["last_block"]["score"],
                first_solution=variants["first_solution_block"]["score"],
                oracle=oracle_score,
                new=",".join(map(str, oracle["new_pass_indices"])) or "-",
            )
        )

    lines.extend(["", "## Details", ""])
    for result in results:
        lines.extend(
            [
                f"### {Path(result['run_dir']).name}",
                "",
                f"- official pass: {result['official_review']['pass_indices']}",
                f"- first_block pass: {result['variants']['first_block']['pass_indices']}",
                f"- first_solution_block pass: {result['variants']['first_solution_block']['pass_indices']}",
                f"- any_code_block_oracle new pass: {result['any_code_block_oracle']['new_pass_indices']}",
                "",
            ]
        )
    return "\n".join(lines)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dirs", nargs="+", type=Path)
    parser.add_argument("--output-prefix", type=Path, required=True)
    parser.add_argument("--indices", default=None, help="Comma-separated sample indices to re-score, e.g. 15,17.")
    parser.add_argument(
        "--include-oracle",
        action="store_true",
        help="Also score every fenced code block and report any-block pass upper bound. This can be slow.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    selected_indices = None
    if args.indices:
        selected_indices = {int(item) for item in args.indices.split(",") if item.strip()}
    results = [
        rescore_run(run_dir, include_oracle=args.include_oracle, selected_indices=selected_indices)
        for run_dir in args.run_dirs
    ]
    args.output_prefix.parent.mkdir(parents=True, exist_ok=True)
    json_path = args.output_prefix.with_suffix(".json")
    md_path = args.output_prefix.with_suffix(".md")
    json_path.write_text(json.dumps(results, indent=2, ensure_ascii=False) + "\n")
    md_path.write_text(render_markdown(results) + "\n")
    print(f"Wrote {md_path}")
    print(f"Wrote {json_path}")


if __name__ == "__main__":
    main()
