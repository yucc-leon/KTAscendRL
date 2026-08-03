#!/usr/bin/env python3
"""Score deterministic semantic-proxy probes for LiveCodeBench diagnosis.

The scorer intentionally does not use an LLM judge. It supports:

- semantic/principle/reconstruction/repair label matching
- core implementation unit tests
- counterexample validation against reference and flawed solutions
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import tempfile
from collections import defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from statistics import mean
from typing import Any


LABEL_PROBES = {"semantic_labels", "principle_labels", "algorithm_reconstruction", "repair_choice"}
FENCE_RE = re.compile(r"```(?:json|python|py)?\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)
THINK_RE = re.compile(r"<think>.*?</think>\s*", re.DOTALL | re.IGNORECASE)


@dataclass
class SampleScore:
    sample_id: str
    probe_type: str
    score: float
    passed: bool
    deterministic_evidence: dict[str, Any]
    capability_scores: dict[str, float]


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open() as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def parse_answer(value: Any) -> Any:
    if isinstance(value, str):
        stripped = THINK_RE.sub("", value).strip()
        fence_match = FENCE_RE.search(stripped)
        if fence_match:
            stripped = fence_match.group(1).strip()
        if stripped.startswith("{") or stripped.startswith("["):
            try:
                return json.loads(stripped)
            except json.JSONDecodeError:
                try:
                    parsed, end = json.JSONDecoder().raw_decode(stripped)
                except json.JSONDecodeError:
                    return value
                trailing = stripped[end:].strip()
                if not trailing or set(trailing) <= {"`"}:
                    return parsed
    return value


def normalize_scalar(value: Any) -> str:
    return str(value).strip().lower()


def normalize_set(value: Any) -> set[str]:
    if value is None:
        return set()
    if isinstance(value, str):
        return {normalize_scalar(value)}
    if isinstance(value, list):
        return {normalize_scalar(item) for item in value}
    return {normalize_scalar(value)}


def score_label_field(predicted: Any, gold: Any) -> tuple[float, dict[str, Any]]:
    if isinstance(gold, dict) and "accepted_groups" in gold:
        pred_set = normalize_set(predicted)
        groups = [normalize_set(group) for group in gold["accepted_groups"]]
        if not groups:
            return (1.0 if not pred_set else 0.0), {"predicted": sorted(pred_set), "accepted_groups": []}
        matched = [group for group in groups if pred_set & group]
        matched_predictions = set().union(*(pred_set & group for group in groups)) if groups else set()
        precision = len(matched_predictions) / len(pred_set) if pred_set else 0.0
        recall = len(matched) / len(groups)
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        return (
            f1,
            {
                "predicted": sorted(pred_set),
                "accepted_groups": [sorted(group) for group in groups],
                "matched_groups": len(matched),
            },
        )

    if isinstance(gold, list):
        pred_set = normalize_set(predicted)
        gold_set = normalize_set(gold)
        if not gold_set:
            return (1.0 if not pred_set else 0.0), {"predicted": sorted(pred_set), "gold": sorted(gold_set)}
        overlap = len(pred_set & gold_set)
        precision = overlap / len(pred_set) if pred_set else 0.0
        recall = overlap / len(gold_set)
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        return f1, {"predicted": sorted(pred_set), "gold": sorted(gold_set), "overlap": overlap}

    if isinstance(gold, dict) and "accepted" in gold:
        accepted = normalize_set(gold["accepted"])
        pred = normalize_scalar(predicted)
        return (1.0 if pred in accepted else 0.0), {"predicted": pred, "accepted": sorted(accepted)}

    pred = normalize_scalar(predicted)
    expected = normalize_scalar(gold)
    return (1.0 if pred == expected else 0.0), {"predicted": pred, "gold": expected}


def capability_scores_from_fields(
    field_scores: dict[str, float], field_capabilities: dict[str, list[str]]
) -> dict[str, float]:
    grouped: dict[str, list[float]] = defaultdict(list)
    for field, score in field_scores.items():
        for capability in field_capabilities.get(field, []):
            grouped[capability].append(score)
    return {capability: mean(scores) for capability, scores in sorted(grouped.items()) if scores}


def capability_scores_from_sample_tags(sample: dict[str, Any], score: float, default_tags: list[str]) -> dict[str, float]:
    tags = sample.get("capability_tags") or default_tags
    return {str(tag): score for tag in tags}


def score_label_probe(sample: dict[str, Any], prediction: dict[str, Any]) -> SampleScore:
    answer = parse_answer(prediction.get("answer"))
    if not isinstance(answer, dict):
        answer = {}
    scoring = sample.get("scoring") or {}
    gold = scoring.get("gold") or {}
    field_capabilities = scoring.get("field_capabilities") or {}
    field_scores: dict[str, float] = {}
    failed_fields: list[str] = []
    field_evidence: dict[str, Any] = {}
    for field, expected in gold.items():
        score, evidence = score_label_field(answer.get(field), expected)
        field_scores[field] = score
        field_evidence[field] = evidence
        if score < 1.0:
            failed_fields.append(field)

    score = mean(field_scores.values()) if field_scores else 0.0
    return SampleScore(
        sample_id=str(sample["id"]),
        probe_type=str(sample["probe_type"]),
        score=score,
        passed=score >= float(scoring.get("pass_threshold", 1.0)),
        deterministic_evidence={
            "method": "label_match",
            "failed_fields": failed_fields,
            "field_scores": field_scores,
            "field_evidence": field_evidence,
        },
        capability_scores=capability_scores_from_fields(field_scores, field_capabilities),
    )


def run_function_tests(
    code: str,
    function_name: str,
    tests: list[dict[str, Any]],
    timeout_seconds: float = 2.0,
) -> tuple[int, int, list[dict[str, Any]]]:
    tests_json = json.dumps(tests, ensure_ascii=True)
    driver = f"""
import contextlib
import io
import json
import sys
from typing import *

{code}

_tests = json.loads({tests_json!r})
_fn = globals().get({function_name!r})
if _fn is None and "Solution" in globals():
    _fn = getattr(Solution(), {function_name!r}, None)
if _fn is None:
    raise NameError("missing function: " + {function_name!r})

def _call(fn, args):
    if isinstance(args, dict):
        return fn(**args)
    if isinstance(args, list):
        return fn(*args)
    return fn(args)

_results = []
for _i, _case in enumerate(_tests):
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            _actual = _call(_fn, _case.get("input"))
        _expected = _case.get("output")
        _ok = _actual == _expected
        _results.append({{"index": _i, "passed": _ok, "actual": _actual, "expected": _expected}})
    except Exception as _exc:
        _results.append({{"index": _i, "passed": False, "error": repr(_exc)}})
print(json.dumps(_results, ensure_ascii=False))
"""
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as f:
        f.write(driver)
        path = Path(f.name)
    try:
        proc = subprocess.run(
            [sys.executable, str(path)],
            text=True,
            capture_output=True,
            timeout=timeout_seconds,
            check=False,
        )
    except subprocess.TimeoutExpired:
        return 0, len(tests), [{"index": None, "passed": False, "error": "timeout"}]
    finally:
        path.unlink(missing_ok=True)

    if proc.returncode != 0:
        return 0, len(tests), [{"index": None, "passed": False, "error": proc.stderr.strip()}]
    try:
        results = json.loads(proc.stdout)
    except json.JSONDecodeError:
        return 0, len(tests), [{"index": None, "passed": False, "error": "invalid_runner_output", "stdout": proc.stdout}]
    passed = sum(1 for row in results if row.get("passed"))
    return passed, len(tests), results


def score_core_implementation(sample: dict[str, Any], prediction: dict[str, Any]) -> SampleScore:
    scoring = sample.get("scoring") or {}
    answer = prediction.get("answer")
    code = answer if isinstance(answer, str) else ""
    code = THINK_RE.sub("", code).strip()
    fence_match = FENCE_RE.search(code)
    if fence_match:
        code = fence_match.group(1).strip()
    function_name = str(scoring.get("function_name") or "")
    tests = scoring.get("tests") or []
    passed, total, results = run_function_tests(
        code=code,
        function_name=function_name,
        tests=tests,
        timeout_seconds=float(scoring.get("timeout_seconds", 2.0)),
    )
    score = passed / total if total else 0.0
    return SampleScore(
        sample_id=str(sample["id"]),
        probe_type=str(sample["probe_type"]),
        score=score,
        passed=total > 0 and passed == total,
        deterministic_evidence={
            "method": "unit_tests",
            "passed_tests": passed,
            "total_tests": total,
            "test_results": results,
        },
        capability_scores=capability_scores_from_sample_tags(sample, score, ["implementation_core"]),
    )


def build_counterexample_driver(
    reference_code: str,
    flawed_code: str,
    function_name: str,
    counterexample: Any,
) -> str:
    counterexample_json = json.dumps(counterexample, ensure_ascii=True)
    return f"""
import contextlib
import io
import json
from typing import *

_counterexample = json.loads({counterexample_json!r})

_ref_ns = {{}}
exec({reference_code!r}, _ref_ns)
_bad_ns = {{}}
exec({flawed_code!r}, _bad_ns)

def _get(ns):
    if {function_name!r} in ns:
        return ns[{function_name!r}]
    if "Solution" in ns:
        return getattr(ns["Solution"](), {function_name!r}, None)
    return None

def _call(fn, args):
    if isinstance(args, dict):
        return fn(**args)
    if isinstance(args, list):
        return fn(*args)
    return fn(args)

_ref = _get(_ref_ns)
_bad = _get(_bad_ns)
if _ref is None or _bad is None:
    raise NameError("missing reference or flawed function")
with contextlib.redirect_stdout(io.StringIO()):
    _ref_out = _call(_ref, _counterexample)
with contextlib.redirect_stdout(io.StringIO()):
    _bad_out = _call(_bad, _counterexample)
print(json.dumps({{"reference": _ref_out, "flawed": _bad_out, "differs": _ref_out != _bad_out}}, ensure_ascii=False))
"""


def validate_counterexample(
    reference_code: str,
    flawed_code: str,
    function_name: str,
    counterexample: Any,
    timeout_seconds: float = 2.0,
) -> dict[str, Any]:
    driver = build_counterexample_driver(reference_code, flawed_code, function_name, counterexample)
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as f:
        f.write(driver)
        path = Path(f.name)
    try:
        proc = subprocess.run(
            [sys.executable, str(path)],
            text=True,
            capture_output=True,
            timeout=timeout_seconds,
            check=False,
        )
    except subprocess.TimeoutExpired:
        return {"valid": False, "error": "timeout"}
    finally:
        path.unlink(missing_ok=True)
    if proc.returncode != 0:
        return {"valid": False, "error": proc.stderr.strip()}
    try:
        result = json.loads(proc.stdout)
    except json.JSONDecodeError:
        return {"valid": False, "error": "invalid_runner_output", "stdout": proc.stdout}
    result["valid"] = bool(result.get("differs"))
    return result


def score_counterexample_debug(sample: dict[str, Any], prediction: dict[str, Any]) -> SampleScore:
    scoring = sample.get("scoring") or {}
    answer = parse_answer(prediction.get("answer"))
    if not isinstance(answer, dict):
        answer = {}
    result = validate_counterexample(
        reference_code=str(scoring.get("reference_code") or ""),
        flawed_code=str(scoring.get("flawed_code") or ""),
        function_name=str(scoring.get("function_name") or ""),
        counterexample=answer.get("counterexample"),
        timeout_seconds=float(scoring.get("timeout_seconds", 2.0)),
    )
    expected_failure_type = scoring.get("failure_type")
    failure_type_ok = True
    if expected_failure_type is not None:
        failure_type_ok = normalize_scalar(answer.get("failure_type")) == normalize_scalar(expected_failure_type)
    counterexample_ok = bool(result.get("valid"))
    score = 0.8 * float(counterexample_ok) + 0.2 * float(failure_type_ok)
    return SampleScore(
        sample_id=str(sample["id"]),
        probe_type=str(sample["probe_type"]),
        score=score,
        passed=counterexample_ok and failure_type_ok,
        deterministic_evidence={
            "method": "counterexample_execution",
            "counterexample_valid": counterexample_ok,
            "failure_type_ok": failure_type_ok,
            "execution": result,
        },
        capability_scores=capability_scores_from_sample_tags(sample, score, ["verification_debug"]),
    )


def score_sample(sample: dict[str, Any], prediction: dict[str, Any] | None) -> SampleScore:
    if prediction is None:
        return SampleScore(
            sample_id=str(sample["id"]),
            probe_type=str(sample["probe_type"]),
            score=0.0,
            passed=False,
            deterministic_evidence={"method": "missing_prediction"},
            capability_scores={capability: 0.0 for capability in sample.get("capability_tags", [])},
        )
    probe_type = str(sample.get("probe_type"))
    if probe_type in LABEL_PROBES:
        return score_label_probe(sample, prediction)
    if probe_type in {"core_implementation", "hard_tail_core"}:
        return score_core_implementation(sample, prediction)
    if probe_type == "counterexample_debug":
        return score_counterexample_debug(sample, prediction)
    raise ValueError(f"unsupported probe_type: {probe_type}")


def summarize(scores: list[SampleScore]) -> dict[str, Any]:
    by_probe: dict[str, list[float]] = defaultdict(list)
    by_capability: dict[str, list[float]] = defaultdict(list)
    for score in scores:
        by_probe[score.probe_type].append(score.score)
        for capability, value in score.capability_scores.items():
            by_capability[capability].append(value)
    return {
        "num_samples": len(scores),
        "score": mean([score.score for score in scores]) if scores else 0.0,
        "pass_rate": mean([float(score.passed) for score in scores]) if scores else 0.0,
        "by_probe": {key: mean(values) for key, values in sorted(by_probe.items())},
        "by_capability": {key: mean(values) for key, values in sorted(by_capability.items())},
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=None, help="Optional per-sample JSONL output.")
    parser.add_argument("--summary", type=Path, default=None, help="Optional summary JSON output.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    samples = read_jsonl(args.dataset)
    predictions = {str(row.get("sample_id")): row for row in read_jsonl(args.predictions)}
    scores = [score_sample(sample, predictions.get(str(sample.get("id")))) for sample in samples]
    summary = summarize(scores)
    if args.output:
        write_jsonl(args.output, [asdict(score) for score in scores])
    if args.summary:
        args.summary.parent.mkdir(parents=True, exist_ok=True)
        args.summary.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
