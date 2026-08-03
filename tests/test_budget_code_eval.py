from __future__ import annotations

import importlib.util
import sys
import tempfile
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def load_script(name: str):
    script = ROOT / "scripts" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, script)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


builder = load_script("build_budget_code_eval")
builder_v1 = load_script("build_budget_code_eval_v1")
builder_hard_v1 = load_script("build_budget_code_eval_hard_v1")
scorer = load_script("score_budget_code_eval")
summarizer = load_script("summarize_budget_code_eval")
panel_summarizer = load_script("summarize_internal_code_eval_panel")


def test_manifest_has_execution_only_policy() -> None:
    manifest = builder.build_manifest(builder.SAMPLES)
    assert manifest["num_samples"] == 12
    assert manifest["correctness"].startswith("deterministic execution")
    assert manifest["do_not_use_for_training"] is True
    assert manifest["protocols"]["function"] == 10
    assert manifest["protocols"]["stdin"] == 2


def test_v1_manifest_and_reference_solutions() -> None:
    rows = builder_v1.build_v1_rows(20260707, include_reference=True)
    manifest = builder_v1.build_manifest(rows, seed=20260707)
    assert manifest["num_samples"] == 56
    assert manifest["correctness"].startswith("deterministic execution")
    assert manifest["do_not_use_for_training"] is True
    assert manifest["protocols"]["function"] == 52
    assert manifest["protocols"]["stdin"] == 4

    for row in rows:
        pred = {
            "sample_id": row["id"],
            "max_tokens": 512,
            "answer": row["_reference_solution"],
            "usage": {"completion_tokens": 1},
            "finish_reason": "stop",
            "error": None,
        }
        score = scorer.score_sample(row, pred)
        assert score.passed is True, (row["id"], score.failure_type, score.deterministic_evidence)


def test_hard_v1_manifest_and_reference_solutions() -> None:
    rows = builder_hard_v1.build_rows(20260707, include_reference=True)
    manifest = builder_hard_v1.build_manifest(rows, seed=20260707)
    assert manifest["num_samples"] == 28
    assert manifest["correctness"].startswith("deterministic execution")
    assert manifest["do_not_use_for_training"] is True
    assert manifest["protocols"]["function"] == 28
    assert manifest["difficulties"]["hard"] == 28

    for row in rows:
        pred = {
            "sample_id": row["id"],
            "max_tokens": 512,
            "answer": row["_reference_solution"],
            "usage": {"completion_tokens": 1},
            "finish_reason": "stop",
            "error": None,
        }
        score = scorer.score_sample(row, pred)
        assert score.passed is True, (row["id"], score.failure_type, score.deterministic_evidence)


def test_function_score_pass_and_fail() -> None:
    sample = next(row for row in builder.SAMPLES if row["id"] == "bce_v0_fn_0004")
    good = {
        "sample_id": sample["id"],
        "max_tokens": 512,
        "answer": "def first_ge(nums, target):\n    lo, hi = 0, len(nums)\n    while lo < hi:\n        mid = (lo + hi) // 2\n        if nums[mid] >= target:\n            hi = mid\n        else:\n            lo = mid + 1\n    return lo\n",
        "usage": {"completion_tokens": 40},
        "finish_reason": "stop",
        "error": None,
    }
    bad = {**good, "answer": "def first_ge(nums, target):\n    return nums.index(target)\n"}
    good_score = scorer.score_sample(sample, good)
    bad_score = scorer.score_sample(sample, bad)
    assert good_score.passed is True
    assert good_score.score == 1.0
    assert bad_score.passed is False
    assert bad_score.failure_type in {"wrong_answer", "runtime_error"}


def test_stdin_score() -> None:
    sample = next(row for row in builder.SAMPLES if row["id"] == "bce_v0_io_0011")
    pred = {
        "sample_id": sample["id"],
        "max_tokens": 512,
        "answer": "import sys\nn=int(sys.stdin.readline() or 0)\narr=list(map(int, sys.stdin.readline().split())) if n else []\nprint(sum(x*x for x in arr if x % 2 == 0))\n",
        "usage": {"completion_tokens": 35},
        "finish_reason": "stop",
        "error": None,
    }
    score = scorer.score_sample(sample, pred)
    assert score.passed is True
    assert score.protocol == "stdin"


def test_summary_pairwise_gate() -> None:
    left = [
        {
            "sample_id": "a",
            "max_tokens": 512,
            "passed": True,
            "failure_type": "none",
            "task_type": "function_completion",
            "protocol": "function",
            "difficulty": "easy",
            "domain_tags": ["array"],
            "transfer_tags": ["implementation_precision"],
            "score": 1.0,
            "output_chars": 20,
            "output_tokens": 10,
            "finish_reason": "stop",
            "generation_error": None,
        },
        {
            "sample_id": "b",
            "max_tokens": 512,
            "passed": False,
            "failure_type": "wrong_answer",
            "task_type": "function_completion",
            "protocol": "function",
            "difficulty": "easy",
            "domain_tags": ["array"],
            "transfer_tags": ["implementation_precision"],
            "score": 0.0,
            "output_chars": 20,
            "output_tokens": 10,
            "finish_reason": "stop",
            "generation_error": None,
        },
    ]
    right = [{**row, "passed": True, "failure_type": "none", "score": 1.0} for row in left]
    pairwise = summarizer.compare_runs(left, right, margin_items=2)
    assert pairwise["diff_items_right_minus_left"] == 1
    assert pairwise["verdict"] == "uncertain"
    pairwise = summarizer.compare_runs(left, right, margin_items=1)
    assert pairwise["verdict"] == "right_better"


def test_internal_panel_summary_and_correlation() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        for name, hard_score, lcb in (("left", 0.5, 0.2), ("right", 0.8, 0.4)):
            panel = root / name
            (panel / "v1").mkdir(parents=True)
            (panel / "hard_v1").mkdir(parents=True)
            for budget, score in ((512, 0.4), (1024, 0.5), (2048, 0.6)):
                (panel / "v1" / f"budget{budget}.summary.json").write_text(
                    (
                        "{"
                        f'"num_samples": 10, "pass": {int(score * 10)}, "pass_rate": {score}, '
                        '"mean_partial_score": 0.5, "mean_output_tokens": 100, '
                        '"truncation_rate": 0.0, "think_prefix_rate": 1.0, '
                        '"unclosed_think_rate": 0.0, "generation_error_rate": 0.0, '
                        '"by_transfer_tag": {"state_tracking": 0.5}'
                        "}"
                    )
                )
            (panel / "hard_v1" / "budget2048.summary.json").write_text(
                (
                    "{"
                    f'"num_samples": 10, "pass": {int(hard_score * 10)}, "pass_rate": {hard_score}, '
                    '"mean_partial_score": 0.7, "mean_output_tokens": 200, '
                    '"truncation_rate": 0.0, "think_prefix_rate": 1.0, '
                    '"unclosed_think_rate": 0.0, "generation_error_rate": 0.0, '
                    '"by_transfer_tag": {"state_tracking": 0.8, "multi_step_reasoning": 0.2}'
                    "}"
                )
            )
        summary = panel_summarizer.build_summary(
            [("left", root / "left"), ("right", root / "right")],
            {"left": 0.2, "right": 0.4},
        )
        assert len(summary["runs"]) == 2
        metric_names = {row["metric"] for row in summary["correlations"]}
        assert "hard_v1_2048_pass_rate" in metric_names
