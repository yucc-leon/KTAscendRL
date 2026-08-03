#!/usr/bin/env python3
"""Select a small LCB sentinel set from per-item checkpoint scores.

The sentinel set is a fast correlated monitor, not a replacement for formal LCB
and not a diagnostic capability spectrum. It selects deterministic execution
items whose per-checkpoint pass scores track fixed target-eval scores.
"""

from __future__ import annotations

import argparse
import json
import random
import statistics
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class ItemMetric:
    item_id: str
    n_models: int
    mean_score: float
    variance: float
    spearman: float
    kendall: float
    pairwise_order_accuracy: float
    selection_score: float
    bucket: str


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open() as f:
        return [json.loads(line) for line in f if line.strip()]


def read_target_scores(path: Path) -> dict[str, float]:
    text = path.read_text().strip()
    if not text:
        raise ValueError(f"empty target score file: {path}")
    if text.startswith("{"):
        payload = json.loads(text)
        if "scores" in payload:
            payload = payload["scores"]
        if isinstance(payload, dict):
            return {str(model): float(score) for model, score in payload.items()}
    scores: dict[str, float] = {}
    for row in read_jsonl(path):
        model = row.get("model_id") or row.get("model") or row.get("checkpoint")
        score = row.get("target_score")
        if score is None:
            score = row.get("score")
        if model is None or score is None:
            raise ValueError(f"target rows need model_id/model/checkpoint and target_score/score: {row}")
        scores[str(model)] = float(score)
    return scores


def parse_score_file_arg(value: str) -> tuple[str, Path]:
    if "=" not in value:
        raise argparse.ArgumentTypeError("--score-file must be MODEL=PATH")
    model, path = value.split("=", 1)
    if not model:
        raise argparse.ArgumentTypeError("--score-file model id cannot be empty")
    return model, Path(path)


def row_item_id(row: dict[str, Any]) -> str:
    value = row.get("sample_id") or row.get("item_id") or row.get("id")
    if value is None:
        raise ValueError(f"score row lacks sample_id/item_id/id: {row}")
    return str(value)


def row_score(row: dict[str, Any]) -> float:
    if "score" not in row:
        raise ValueError(f"score row lacks score: {row}")
    return float(row["score"])


def read_score_matrix(score_files: list[tuple[str, Path]]) -> dict[str, dict[str, float]]:
    matrix: dict[str, dict[str, float]] = {}
    for model, path in score_files:
        rows = read_jsonl(path)
        model_scores: dict[str, float] = {}
        for row in rows:
            model_scores[row_item_id(row)] = row_score(row)
        matrix[model] = model_scores
    return matrix


def read_metadata(path: Path | None) -> dict[str, dict[str, Any]]:
    if path is None:
        return {}
    return {row_item_id(row): row for row in read_jsonl(path)}


def average_ranks(values: list[float]) -> list[float]:
    indexed = sorted(enumerate(values), key=lambda pair: pair[1])
    ranks = [0.0] * len(values)
    start = 0
    while start < len(indexed):
        end = start + 1
        while end < len(indexed) and indexed[end][1] == indexed[start][1]:
            end += 1
        rank = (start + 1 + end) / 2.0
        for idx in range(start, end):
            ranks[indexed[idx][0]] = rank
        start = end
    return ranks


def pearson(xs: list[float], ys: list[float]) -> float:
    if len(xs) != len(ys) or len(xs) < 2:
        return 0.0
    mean_x = statistics.fmean(xs)
    mean_y = statistics.fmean(ys)
    num = sum((x - mean_x) * (y - mean_y) for x, y in zip(xs, ys))
    den_x = sum((x - mean_x) ** 2 for x in xs)
    den_y = sum((y - mean_y) ** 2 for y in ys)
    if den_x <= 0.0 or den_y <= 0.0:
        return 0.0
    return num / (den_x * den_y) ** 0.5


def spearman(xs: list[float], ys: list[float]) -> float:
    return pearson(average_ranks(xs), average_ranks(ys))


def kendall_tau_b(xs: list[float], ys: list[float]) -> float:
    concordant = 0
    discordant = 0
    ties_x = 0
    ties_y = 0
    for i in range(len(xs)):
        for j in range(i + 1, len(xs)):
            dx = (xs[i] > xs[j]) - (xs[i] < xs[j])
            dy = (ys[i] > ys[j]) - (ys[i] < ys[j])
            if dx == 0 and dy == 0:
                continue
            if dx == 0:
                ties_x += 1
            elif dy == 0:
                ties_y += 1
            elif dx == dy:
                concordant += 1
            else:
                discordant += 1
    den = ((concordant + discordant + ties_x) * (concordant + discordant + ties_y)) ** 0.5
    if den == 0.0:
        return 0.0
    return (concordant - discordant) / den


def pairwise_order_accuracy(xs: list[float], ys: list[float]) -> float:
    total = 0
    correct = 0.0
    for i in range(len(xs)):
        for j in range(i + 1, len(xs)):
            target_order = (ys[i] > ys[j]) - (ys[i] < ys[j])
            if target_order == 0:
                continue
            pred_order = (xs[i] > xs[j]) - (xs[i] < xs[j])
            total += 1
            if pred_order == target_order:
                correct += 1.0
            elif pred_order == 0:
                correct += 0.5
    return correct / total if total else 0.0


def percentile(values: list[float], q: float) -> float:
    if not values:
        return 0.0
    if len(values) == 1:
        return values[0]
    ordered = sorted(values)
    pos = (len(ordered) - 1) * q
    lo = int(pos)
    hi = min(lo + 1, len(ordered) - 1)
    frac = pos - lo
    return ordered[lo] * (1.0 - frac) + ordered[hi] * frac


def item_bucket(item_id: str, metadata: dict[str, dict[str, Any]]) -> str:
    row = metadata.get(item_id, {})
    probe_type = row.get("probe_type") or row.get("task_type") or "unknown"
    domain = row.get("domain_level") or row.get("source") or "unknown"
    return f"{domain}:{probe_type}"


def compute_item_metrics(
    matrix: dict[str, dict[str, float]],
    target_scores: dict[str, float],
    metadata: dict[str, dict[str, Any]],
    min_models: int,
    min_variance: float,
    min_mean: float,
    max_mean: float,
) -> list[ItemMetric]:
    models = sorted(set(matrix) & set(target_scores))
    if len(models) < min_models:
        raise ValueError(f"need at least {min_models} models with both sentinel and target scores, got {len(models)}")
    item_ids = sorted(set().union(*(set(scores) for scores in matrix.values())))
    metrics: list[ItemMetric] = []
    for item_id in item_ids:
        used_models = [model for model in models if item_id in matrix[model]]
        if len(used_models) < min_models:
            continue
        xs = [matrix[model][item_id] for model in used_models]
        ys = [target_scores[model] for model in used_models]
        mean_score = statistics.fmean(xs)
        variance = statistics.pvariance(xs) if len(xs) > 1 else 0.0
        if variance < min_variance or mean_score < min_mean or mean_score > max_mean:
            continue
        rho = spearman(xs, ys)
        tau = kendall_tau_b(xs, ys)
        pair_acc = pairwise_order_accuracy(xs, ys)
        selection_score = 0.65 * max(0.0, rho) + 0.35 * pair_acc
        metrics.append(
            ItemMetric(
                item_id=item_id,
                n_models=len(used_models),
                mean_score=mean_score,
                variance=variance,
                spearman=rho,
                kendall=tau,
                pairwise_order_accuracy=pair_acc,
                selection_score=selection_score,
                bucket=item_bucket(item_id, metadata),
            )
        )
    return sorted(metrics, key=lambda item: (item.selection_score, item.variance, -item.mean_score), reverse=True)


def select_items(metrics: list[ItemMetric], max_items: int, max_per_bucket: int) -> list[ItemMetric]:
    selected: list[ItemMetric] = []
    bucket_counts: dict[str, int] = {}
    for item in metrics:
        if len(selected) >= max_items:
            break
        if max_per_bucket > 0 and bucket_counts.get(item.bucket, 0) >= max_per_bucket:
            continue
        selected.append(item)
        bucket_counts[item.bucket] = bucket_counts.get(item.bucket, 0) + 1
    return selected


def aggregate_model_scores(
    matrix: dict[str, dict[str, float]],
    target_scores: dict[str, float],
    item_ids: list[str],
) -> dict[str, dict[str, float]]:
    rows: dict[str, dict[str, float]] = {}
    for model, scores in matrix.items():
        if model not in target_scores:
            continue
        values = [scores[item_id] for item_id in item_ids if item_id in scores]
        if not values:
            continue
        rows[model] = {
            "sentinel_score": statistics.fmean(values),
            "target_score": target_scores[model],
            "n_items": len(values),
        }
    return rows


def correlation_summary(aggregate: dict[str, dict[str, float]]) -> dict[str, float]:
    models = sorted(aggregate)
    xs = [aggregate[model]["sentinel_score"] for model in models]
    ys = [aggregate[model]["target_score"] for model in models]
    return {
        "n_models": float(len(models)),
        "spearman": spearman(xs, ys),
        "kendall": kendall_tau_b(xs, ys),
        "pairwise_order_accuracy": pairwise_order_accuracy(xs, ys),
    }


def bootstrap_spearman_ci(
    matrix: dict[str, dict[str, float]],
    target_scores: dict[str, float],
    item_ids: list[str],
    n_samples: int,
    seed: int,
) -> dict[str, float]:
    if not item_ids or n_samples <= 0:
        return {"samples": 0.0, "p05": 0.0, "p50": 0.0, "p95": 0.0}
    rng = random.Random(seed)
    values: list[float] = []
    for _ in range(n_samples):
        sampled = [rng.choice(item_ids) for _ in item_ids]
        aggregate = aggregate_model_scores(matrix, target_scores, sampled)
        values.append(correlation_summary(aggregate)["spearman"])
    return {
        "samples": float(n_samples),
        "p05": percentile(values, 0.05),
        "p50": percentile(values, 0.50),
        "p95": percentile(values, 0.95),
    }


def metric_to_dict(item: ItemMetric) -> dict[str, Any]:
    return {
        "item_id": item.item_id,
        "n_models": item.n_models,
        "mean_score": item.mean_score,
        "variance": item.variance,
        "spearman": item.spearman,
        "kendall": item.kendall,
        "pairwise_order_accuracy": item.pairwise_order_accuracy,
        "selection_score": item.selection_score,
        "bucket": item.bucket,
    }


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")


def write_markdown(path: Path, payload: dict[str, Any]) -> None:
    lines = [
        "# LCB Sentinel Selection Report",
        "",
        "## Aggregate Correlation",
        "",
        "| metric | value |",
        "|---|---:|",
    ]
    for key, value in payload["aggregate_correlation"].items():
        lines.append(f"| {key} | {value:.4f} |")
    lines.extend(
        [
            "",
            "## Bootstrap Spearman",
            "",
            "| metric | value |",
            "|---|---:|",
        ]
    )
    for key, value in payload["bootstrap_spearman"].items():
        lines.append(f"| {key} | {value:.4f} |")
    lines.extend(
        [
            "",
            "## Selected Items",
            "",
            "| item | bucket | select | rho | tau | pair acc | mean | var |",
            "|---|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for item in payload["selected_items"]:
        lines.append(
            "| {item_id} | {bucket} | {selection_score:.4f} | {spearman:.4f} | {kendall:.4f} | "
            "{pairwise_order_accuracy:.4f} | {mean_score:.4f} | {variance:.4f} |".format(**item)
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target-scores", type=Path, required=True)
    parser.add_argument("--score-file", type=parse_score_file_arg, action="append", required=True, metavar="MODEL=PATH")
    parser.add_argument("--metadata", type=Path, default=None, help="Optional candidate JSONL with item metadata.")
    parser.add_argument("--max-items", type=int, default=30)
    parser.add_argument("--max-per-bucket", type=int, default=0, help="0 disables bucket caps.")
    parser.add_argument("--min-models", type=int, default=4)
    parser.add_argument("--min-variance", type=float, default=0.0)
    parser.add_argument("--min-mean", type=float, default=0.02)
    parser.add_argument("--max-mean", type=float, default=0.98)
    parser.add_argument("--bootstrap-samples", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--report", type=Path, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    target_scores = read_target_scores(args.target_scores)
    matrix = read_score_matrix(args.score_file)
    metadata = read_metadata(args.metadata)
    metrics = compute_item_metrics(
        matrix=matrix,
        target_scores=target_scores,
        metadata=metadata,
        min_models=args.min_models,
        min_variance=args.min_variance,
        min_mean=args.min_mean,
        max_mean=args.max_mean,
    )
    selected = select_items(metrics, args.max_items, args.max_per_bucket)
    selected_ids = [item.item_id for item in selected]
    aggregate = aggregate_model_scores(matrix, target_scores, selected_ids)
    payload = {
        "target_scores": target_scores,
        "num_candidates": len(metrics),
        "num_selected": len(selected),
        "selected_item_ids": selected_ids,
        "selected_items": [metric_to_dict(item) for item in selected],
        "aggregate_by_model": aggregate,
        "aggregate_correlation": correlation_summary(aggregate),
        "bootstrap_spearman": bootstrap_spearman_ci(
            matrix, target_scores, selected_ids, args.bootstrap_samples, args.seed
        ),
    }
    write_json(args.output, payload)
    if args.report is not None:
        write_markdown(args.report, payload)
    print(json.dumps(payload["aggregate_correlation"], ensure_ascii=False))


if __name__ == "__main__":
    main()
