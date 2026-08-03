from __future__ import annotations

import importlib.util
import sys
from pathlib import Path


SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "select_lcb_sentinel.py"
SPEC = importlib.util.spec_from_file_location("select_lcb_sentinel", SCRIPT)
assert SPEC is not None and SPEC.loader is not None
sentinel = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = sentinel
SPEC.loader.exec_module(sentinel)

CONVERTER_SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "convert_evalscope_lcb_reviews.py"
CONVERTER_SPEC = importlib.util.spec_from_file_location("convert_evalscope_lcb_reviews", CONVERTER_SCRIPT)
assert CONVERTER_SPEC is not None and CONVERTER_SPEC.loader is not None
converter = importlib.util.module_from_spec(CONVERTER_SPEC)
sys.modules[CONVERTER_SPEC.name] = converter
CONVERTER_SPEC.loader.exec_module(converter)

MATERIALIZE_SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "materialize_lcb_sentinel.py"
MATERIALIZE_SPEC = importlib.util.spec_from_file_location("materialize_lcb_sentinel", MATERIALIZE_SCRIPT)
assert MATERIALIZE_SPEC is not None and MATERIALIZE_SPEC.loader is not None
materialize = importlib.util.module_from_spec(MATERIALIZE_SPEC)
sys.modules[MATERIALIZE_SPEC.name] = materialize
MATERIALIZE_SPEC.loader.exec_module(materialize)

SUMMARY_SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "summarize_lcb_sentinel.py"
SUMMARY_SPEC = importlib.util.spec_from_file_location("summarize_lcb_sentinel", SUMMARY_SCRIPT)
assert SUMMARY_SPEC is not None and SUMMARY_SPEC.loader is not None
summarizer = importlib.util.module_from_spec(SUMMARY_SPEC)
sys.modules[SUMMARY_SPEC.name] = summarizer
SUMMARY_SPEC.loader.exec_module(summarizer)


def test_rank_metrics_perfect_order() -> None:
    xs = [0.1, 0.4, 0.8, 1.0]
    ys = [0.2, 0.5, 0.7, 0.9]
    assert round(sentinel.spearman(xs, ys), 6) == 1.0
    assert round(sentinel.kendall_tau_b(xs, ys), 6) == 1.0
    assert sentinel.pairwise_order_accuracy(xs, ys) == 1.0


def test_rank_metrics_reverse_order() -> None:
    xs = [1.0, 0.8, 0.4, 0.1]
    ys = [0.2, 0.5, 0.7, 0.9]
    assert round(sentinel.spearman(xs, ys), 6) == -1.0
    assert round(sentinel.kendall_tau_b(xs, ys), 6) == -1.0
    assert sentinel.pairwise_order_accuracy(xs, ys) == 0.0


def test_compute_item_metrics_prefers_correlated_items() -> None:
    matrix = {
        "base": {"good": 0.0, "bad": 1.0, "flat": 1.0},
        "sft": {"good": 0.5, "bad": 0.5, "flat": 1.0},
        "rl": {"good": 1.0, "bad": 0.0, "flat": 1.0},
    }
    target = {"base": 0.2, "sft": 0.4, "rl": 0.8}
    metrics = sentinel.compute_item_metrics(
        matrix=matrix,
        target_scores=target,
        metadata={},
        min_models=3,
        min_variance=0.0,
        min_mean=0.0,
        max_mean=1.0,
    )
    by_id = {item.item_id: item for item in metrics}
    assert by_id["good"].spearman == 1.0
    assert by_id["bad"].spearman == -1.0
    assert "flat" in by_id
    selected = sentinel.select_items(metrics, max_items=1, max_per_bucket=0)
    assert selected[0].item_id == "good"


def test_aggregate_correlation_uses_selected_items() -> None:
    matrix = {
        "base": {"a": 0.0, "b": 0.0},
        "sft": {"a": 0.5, "b": 0.0},
        "rl": {"a": 1.0, "b": 1.0},
    }
    target = {"base": 0.2, "sft": 0.4, "rl": 0.8}
    aggregate = sentinel.aggregate_model_scores(matrix, target, ["a", "b"])
    assert aggregate["base"]["sentinel_score"] == 0.0
    assert aggregate["sft"]["sentinel_score"] == 0.25
    assert aggregate["rl"]["sentinel_score"] == 1.0
    summary = sentinel.correlation_summary(aggregate)
    assert summary["spearman"] == 1.0
    assert summary["pairwise_order_accuracy"] == 1.0


def test_convert_evalscope_review_score() -> None:
    rows = [
        {
            "index": 7,
            "sample_score": {
                "score": {
                    "value": {"acc": 1.0},
                    "extracted_prediction": "def solve(): pass",
                    "metadata": {"final_metadata": [['{"execution time": 0.1}']]},
                }
            },
        },
        {
            "index": 8,
            "sample_score": {
                "score": {
                    "value": {"acc": 0.0},
                    "prediction": "bad",
                    "metadata": {"final_metadata": [['{"error_code": -4}']]},
                }
            },
        },
    ]
    converted = converter.convert_rows(rows, "model-x")
    assert converted[0]["item_id"] == "7"
    assert converted[0]["score"] == 1.0
    assert converted[0]["passed"] is True
    assert converted[0]["answer_chars"] == len("def solve(): pass")
    assert converted[1]["score"] == 0.0
    assert converted[1]["error_code"] == -4


def test_materialize_metadata_fields() -> None:
    row = {
        "question_title": "Two Sum",
        "question_id": "two-sum",
        "platform": "leetcode",
        "difficulty": "easy",
        "starter_code": "class Solution:",
        "contest_date": "2024-08-01T00:00:00",
        "contest_id": "weekly",
    }
    metadata = materialize.metadata_for_row(12, row)
    assert metadata["item_id"] == "12"
    assert metadata["domain_level"] == "leetcode:easy"
    assert metadata["task_type"] == "call"
    assert materialize.row_protocol({"starter_code": ""}) == "stdin"


def test_sentinel_summary_gate_and_tags() -> None:
    dataset_rows = {
        0: {
            "question_title": "Shortest Cycle",
            "question_content": "Given a graph with vertices and edges, find a cycle.",
            "platform": "atcoder",
            "difficulty": "medium",
            "starter_code": "",
        },
        1: {
            "question_title": "Palindrome",
            "question_content": "Given a string, check a palindrome.",
            "platform": "leetcode",
            "difficulty": "easy",
            "starter_code": "class Solution:",
        },
    }
    metadata = {i: summarizer.item_metadata(row, i) for i, row in dataset_rows.items()}
    assert "graph" in metadata[0]["tags"]
    assert "string" in metadata[1]["tags"]

    model_items = {
        "a": {
            0: summarizer.ReviewItem(index=0, score=1.0, error_code=None, answer_chars=10),
            1: summarizer.ReviewItem(index=1, score=0.0, error_code=-4, answer_chars=20),
        },
        "b": {
            0: summarizer.ReviewItem(index=0, score=1.0, error_code=None, answer_chars=10),
            1: summarizer.ReviewItem(index=1, score=1.0, error_code=None, answer_chars=20),
        },
    }
    rows = summarizer.bucket_summary(model_items, metadata, "tags")
    compared = summarizer.compare_rows(rows, ["a", "b"], min_n=1)
    assert compared[0]["bucket"] == "string"
    assert compared[0]["delta"] == 1.0
