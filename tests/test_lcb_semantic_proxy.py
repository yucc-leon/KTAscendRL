from __future__ import annotations

import importlib.util
import sys
from pathlib import Path


SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "score_lcb_semantic_proxy.py"
SPEC = importlib.util.spec_from_file_location("score_lcb_semantic_proxy", SCRIPT)
assert SPEC is not None and SPEC.loader is not None
scorer = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = scorer
SPEC.loader.exec_module(scorer)


def test_label_set_f1_partial_credit() -> None:
    score, evidence = scorer.score_label_field(["array", "target"], ["array", "target", "pair"])
    assert round(score, 4) == 0.8
    assert evidence["overlap"] == 2


def test_label_accepted_groups_score_by_concepts() -> None:
    score, evidence = scorer.score_label_field(
        ["bfs_expansion", "budget_consumption"],
        {
            "accepted_groups": [
                ["shortest_path", "bfs_expansion"],
                ["resource_budget", "budget_consumption"],
                ["dominance_pruning"],
            ]
        },
    )
    assert round(score, 4) == 0.8
    assert evidence["matched_groups"] == 2


def test_principle_label_accepted_alias() -> None:
    score, _ = scorer.score_label_field("hashing", {"accepted": ["hash_set", "hashing"]})
    assert score == 1.0


def test_parse_fenced_json_answer() -> None:
    parsed = scorer.parse_answer('```json\n{"algorithm_schema": "bfs"}\n```')
    assert parsed == {"algorithm_schema": "bfs"}


def test_parse_answer_strips_qwen3_think_block() -> None:
    parsed = scorer.parse_answer('<think>{"algorithm_schema": "dp"}</think>\n{"algorithm_schema": "bfs"}')
    assert parsed == {"algorithm_schema": "bfs"}


def test_parse_answer_accepts_trailing_fence_noise() -> None:
    parsed = scorer.parse_answer('{"algorithm_schema": "bfs"}\n```')
    assert parsed == {"algorithm_schema": "bfs"}


def test_core_implementation_unit_tests_pass() -> None:
    code = """
def has_pair_sum(nums, target):
    seen = set()
    for x in nums:
        if target - x in seen:
            return True
        seen.add(x)
    return False
"""
    tests = [
        {"input": [[2, 7, 11], 9], "output": True},
        {"input": [[1, 2, 3], 8], "output": False},
    ]
    passed, total, results = scorer.run_function_tests(code, "has_pair_sum", tests)
    assert passed == total == 2
    assert all(row["passed"] for row in results)


def test_core_implementation_accepts_fenced_code() -> None:
    sample = {
        "id": "x",
        "probe_type": "core_implementation",
        "scoring": {
            "function_name": "add_one",
            "tests": [{"input": [1], "output": 2}],
        },
    }
    prediction = {"answer": "```python\ndef add_one(x):\n    return x + 1\n```"}
    result = scorer.score_core_implementation(sample, prediction)
    assert result.passed is True
    assert result.score == 1.0


def test_core_implementation_strips_qwen3_think_block() -> None:
    sample = {
        "id": "x",
        "probe_type": "core_implementation",
        "scoring": {
            "function_name": "add_one",
            "tests": [{"input": [1], "output": 2}],
        },
    }
    prediction = {"answer": "<think>We need code.</think>\ndef add_one(x):\n    return x + 1\n"}
    result = scorer.score_core_implementation(sample, prediction)
    assert result.passed is True
    assert result.score == 1.0


def test_hard_tail_core_uses_sample_capability_tags() -> None:
    sample = {
        "id": "x",
        "probe_type": "hard_tail_core",
        "capability_tags": ["implementation_core", "state_modeling"],
        "scoring": {
            "function_name": "add_one",
            "tests": [{"input": [1], "output": 2}],
        },
    }
    prediction = {"answer": "def add_one(x):\n    return x + 1\n"}
    result = scorer.score_sample(sample, prediction)
    assert result.passed is True
    assert result.capability_scores == {"implementation_core": 1.0, "state_modeling": 1.0}


def test_algorithm_reconstruction_uses_label_scoring() -> None:
    sample = {
        "id": "x",
        "probe_type": "algorithm_reconstruction",
        "scoring": {
            "gold": {
                "state_model": {"accepted": ["pair_state"]},
                "critical_edge_cases": ["unreachable", "self_zero"],
            },
            "field_capabilities": {
                "state_model": ["state_modeling"],
                "critical_edge_cases": ["semantic_understanding"],
            },
        },
    }
    prediction = {"answer": {"state_model": "pair_state", "critical_edge_cases": ["unreachable", "self_zero"]}}
    result = scorer.score_sample(sample, prediction)
    assert result.score == 1.0
    assert result.capability_scores == {"semantic_understanding": 1.0, "state_modeling": 1.0}



def test_core_implementation_unit_tests_fail() -> None:
    code = """
def has_pair_sum(nums, target):
    return nums[0] + nums[0] == target
"""
    tests = [
        {"input": [[1], 2], "output": False},
        {"input": [[2, 7], 9], "output": True},
    ]
    passed, total, _ = scorer.run_function_tests(code, "has_pair_sum", tests)
    assert passed == 0
    assert total == 2


def test_counterexample_debug_validates_by_execution() -> None:
    reference = """
def has_pair_sum(nums, target):
    seen = set()
    for x in nums:
        if target - x in seen:
            return True
        seen.add(x)
    return False
"""
    flawed = """
def has_pair_sum(nums, target):
    values = set(nums)
    return any((target - x) in values for x in nums)
"""
    result = scorer.validate_counterexample(reference, flawed, "has_pair_sum", [[1], 2])
    assert result["valid"] is True
    assert result["reference"] is False
    assert result["flawed"] is True
