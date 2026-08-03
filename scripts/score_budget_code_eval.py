#!/usr/bin/env python3
"""Score budget-aware code eval predictions with deterministic execution."""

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


FENCE_RE = re.compile(r"```(?:python|py)?\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)
THINK_RE = re.compile(r"<think>.*?</think>\s*", re.DOTALL | re.IGNORECASE)


@dataclass
class SampleScore:
    sample_id: str
    max_tokens: int | None
    task_type: str
    protocol: str
    difficulty: str
    domain_tags: list[str]
    transfer_tags: list[str]
    score: float
    passed: bool
    failure_type: str
    output_chars: int
    output_tokens: int | None
    finish_reason: str | None
    generation_error: str | None
    has_think_prefix: bool
    unclosed_think: bool
    deterministic_evidence: dict[str, Any]


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open() as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def strip_answer(answer: Any) -> str:
    text = answer if isinstance(answer, str) else ""
    text = THINK_RE.sub("", text).strip()
    fence = FENCE_RE.search(text)
    if fence:
        text = fence.group(1).strip()
    return text


def build_function_driver(code: str, function_name: str, tests: list[dict[str, Any]]) -> str:
    tests_json = json.dumps(tests, ensure_ascii=True)
    return f"""
import contextlib
import io
import json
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
        _results.append({{"index": _i, "passed": _actual == _expected, "actual": _actual, "expected": _expected}})
    except Exception as _exc:
        _results.append({{"index": _i, "passed": False, "error": repr(_exc)}})
print(json.dumps(_results, ensure_ascii=False))
"""


def run_python_file(source: str, timeout_seconds: float, stdin: str | None = None) -> subprocess.CompletedProcess[str] | str:
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as f:
        f.write(source)
        path = Path(f.name)
    try:
        try:
            return subprocess.run(
                [sys.executable, str(path)],
                input=stdin,
                text=True,
                capture_output=True,
                timeout=timeout_seconds,
                check=False,
            )
        except subprocess.TimeoutExpired:
            return "timeout"
    finally:
        path.unlink(missing_ok=True)


def classify_function_failure(results: list[dict[str, Any]], stderr: str = "") -> str:
    if stderr:
        if "SyntaxError" in stderr:
            return "syntax_error"
        if "NameError" in stderr and "missing function" in stderr:
            return "missing_function"
        return "runtime_error"
    if not results:
        return "runner_error"
    if any(row.get("error") for row in results):
        return "runtime_error"
    return "wrong_answer"


def score_function_tests(code: str, scoring: dict[str, Any]) -> tuple[float, bool, str, dict[str, Any]]:
    tests = scoring.get("tests") or []
    driver = build_function_driver(code, str(scoring.get("function_name") or ""), tests)
    proc = run_python_file(driver, float(scoring.get("timeout_seconds", 2.0)))
    if proc == "timeout":
        return 0.0, False, "timeout", {"method": "function_tests", "error": "timeout"}
    if proc.returncode != 0:
        failure = classify_function_failure([], proc.stderr)
        return 0.0, False, failure, {"method": "function_tests", "stderr": proc.stderr.strip()}
    try:
        results = json.loads(proc.stdout)
    except json.JSONDecodeError:
        return 0.0, False, "runner_error", {"method": "function_tests", "stdout": proc.stdout}
    passed = sum(1 for row in results if row.get("passed"))
    total = len(tests)
    score = passed / total if total else 0.0
    failure = "none" if total and passed == total else classify_function_failure(results)
    return score, total > 0 and passed == total, failure, {
        "method": "function_tests",
        "passed_tests": passed,
        "total_tests": total,
        "test_results": results,
    }


def normalize_stdout(value: str) -> str:
    return value.strip().replace("\r\n", "\n")


def score_stdin_tests(code: str, scoring: dict[str, Any]) -> tuple[float, bool, str, dict[str, Any]]:
    tests = scoring.get("tests") or []
    results: list[dict[str, Any]] = []
    for index, case in enumerate(tests):
        proc = run_python_file(code, float(scoring.get("timeout_seconds", 2.0)), stdin=str(case.get("stdin", "")))
        if proc == "timeout":
            results.append({"index": index, "passed": False, "error": "timeout"})
            continue
        if proc.returncode != 0:
            results.append({"index": index, "passed": False, "error": proc.stderr.strip()})
            continue
        actual = normalize_stdout(proc.stdout)
        expected = normalize_stdout(str(case.get("stdout", "")))
        results.append({"index": index, "passed": actual == expected, "actual": actual, "expected": expected})
    passed = sum(1 for row in results if row.get("passed"))
    total = len(tests)
    if passed == total and total:
        failure = "none"
    elif any(row.get("error") == "timeout" for row in results):
        failure = "timeout"
    elif any("SyntaxError" in str(row.get("error", "")) for row in results):
        failure = "syntax_error"
    elif any(row.get("error") for row in results):
        failure = "runtime_error"
    else:
        failure = "wrong_answer"
    return passed / total if total else 0.0, total > 0 and passed == total, failure, {
        "method": "stdin_tests",
        "passed_tests": passed,
        "total_tests": total,
        "test_results": results,
    }


def score_sample(sample: dict[str, Any], prediction: dict[str, Any] | None) -> SampleScore:
    answer = "" if prediction is None else prediction.get("answer", "")
    raw_answer = answer if isinstance(answer, str) else ""
    code = strip_answer(answer)
    scoring = sample.get("scoring") or {}
    method = scoring.get("method")
    if not code.strip():
        score, passed, failure, evidence = 0.0, False, "empty_output", {"method": method, "error": "empty_output"}
    elif method == "function_tests":
        score, passed, failure, evidence = score_function_tests(code, scoring)
    elif method == "stdin_tests":
        score, passed, failure, evidence = score_stdin_tests(code, scoring)
    else:
        score, passed, failure, evidence = 0.0, False, "unsupported_method", {"method": method}
    if prediction is None:
        failure = "missing_prediction"
        evidence = {"method": method, "error": "missing_prediction"}
    usage = {} if prediction is None else prediction.get("usage", {})
    output_tokens = None
    if isinstance(usage, dict):
        value = usage.get("completion_tokens") or usage.get("output_tokens")
        output_tokens = int(value) if isinstance(value, (int, float)) else None
    max_tokens = None if prediction is None else prediction.get("max_tokens")
    max_tokens = int(max_tokens) if isinstance(max_tokens, (int, float, str)) and str(max_tokens).isdigit() else None
    return SampleScore(
        sample_id=str(sample["id"]),
        max_tokens=max_tokens,
        task_type=str(sample.get("task_type", "unknown")),
        protocol=str(sample.get("protocol", "unknown")),
        difficulty=str(sample.get("difficulty", "unknown")),
        domain_tags=[str(tag) for tag in sample.get("domain_tags", [])],
        transfer_tags=[str(tag) for tag in sample.get("transfer_tags", [])],
        score=score,
        passed=passed,
        failure_type=failure,
        output_chars=len(str(answer or "")),
        output_tokens=output_tokens,
        finish_reason=None if prediction is None else prediction.get("finish_reason"),
        generation_error=None if prediction is None else prediction.get("error"),
        has_think_prefix=raw_answer.lstrip().startswith("<think>"),
        unclosed_think="<think>" in raw_answer and "</think>" not in raw_answer,
        deterministic_evidence=evidence,
    )


def grouped_mean(scores: list[SampleScore], attr: str) -> dict[str, float]:
    grouped: dict[str, list[float]] = defaultdict(list)
    for score in scores:
        value = getattr(score, attr)
        grouped[str(value)].append(float(score.passed))
    return {key: mean(values) for key, values in sorted(grouped.items())}


def grouped_tag_mean(scores: list[SampleScore], attr: str) -> dict[str, float]:
    grouped: dict[str, list[float]] = defaultdict(list)
    for score in scores:
        for tag in getattr(score, attr):
            grouped[str(tag)].append(float(score.passed))
    return {key: mean(values) for key, values in sorted(grouped.items())}


def summarize(scores: list[SampleScore]) -> dict[str, Any]:
    failures: dict[str, int] = {}
    for score in scores:
        failures[score.failure_type] = failures.get(score.failure_type, 0) + 1
    return {
        "num_samples": len(scores),
        "pass": sum(1 for score in scores if score.passed),
        "pass_rate": mean([float(score.passed) for score in scores]) if scores else 0.0,
        "mean_partial_score": mean([score.score for score in scores]) if scores else 0.0,
        "mean_output_chars": mean([score.output_chars for score in scores]) if scores else 0.0,
        "mean_output_tokens": mean([score.output_tokens for score in scores if score.output_tokens is not None])
        if any(score.output_tokens is not None for score in scores)
        else None,
        "truncation_rate": mean([float(score.finish_reason == "length") for score in scores]) if scores else 0.0,
        "generation_error_rate": mean([float(score.generation_error is not None) for score in scores]) if scores else 0.0,
        "think_prefix_rate": mean([float(score.has_think_prefix) for score in scores]) if scores else 0.0,
        "unclosed_think_rate": mean([float(score.unclosed_think) for score in scores]) if scores else 0.0,
        "failure_types": dict(sorted(failures.items())),
        "by_budget": grouped_mean(scores, "max_tokens"),
        "by_task_type": grouped_mean(scores, "task_type"),
        "by_protocol": grouped_mean(scores, "protocol"),
        "by_difficulty": grouped_mean(scores, "difficulty"),
        "by_domain_tag": grouped_tag_mean(scores, "domain_tags"),
        "by_transfer_tag": grouped_tag_mean(scores, "transfer_tags"),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--summary", type=Path, default=None)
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
        args.summary.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
