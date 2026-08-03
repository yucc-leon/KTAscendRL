"""CodeR1-style reward for KodCode/LC2K/TACO refined code data."""

from __future__ import annotations

import importlib.util
import json
import os
import re
from pathlib import Path
from typing import Any, Optional

_BASE_REWARD_PATH = Path(__file__).with_name("code_rl_reward.py")
_BASE_REWARD_SPEC = importlib.util.spec_from_file_location("code_rl_reward", _BASE_REWARD_PATH)
if _BASE_REWARD_SPEC is None or _BASE_REWARD_SPEC.loader is None:
    raise RuntimeError(f"Cannot load base CodeRL reward from {_BASE_REWARD_PATH}")
code_rl_reward = importlib.util.module_from_spec(_BASE_REWARD_SPEC)
_BASE_REWARD_SPEC.loader.exec_module(code_rl_reward)

ANSWER_RE = re.compile(r"<answer>(.*?)</answer>", re.DOTALL)
STRICT_STRUCTURE_RE = re.compile(r"^\s*<think>.*?</think>\s*<answer>.*?</answer>\s*$", re.DOTALL)
ANSWER_ONLY_STRUCTURE_RE = re.compile(r"^\s*(?:<think>.*?</think>\s*)?<answer>.*?</answer>\s*$", re.DOTALL)
CODE_BLOCK_RE = re.compile(r"```(?:python|py)?\s*\n(.*?)\n```", re.DOTALL | re.IGNORECASE)
EXAMPLE_USAGE_RE = re.compile(
    r"(^|\n)\s*(#{1,6}\s*)?(example|usage|test cases?|sample|driver)\b|"
    r"\bsolution\s*=\s*solution\s*\(",
    re.IGNORECASE,
)


def _float_env(name: str, default: float) -> float:
    try:
        return float(os.environ.get(name, default))
    except (TypeError, ValueError):
        return default


def _bool_env(name: str, default: bool) -> bool:
    raw = os.environ.get(name)
    if raw is None:
        return default
    return raw.strip().lower() not in {"0", "false", "no", "off"}


def _extract_answer(solution_str: str) -> Optional[str]:
    matches = list(ANSWER_RE.finditer(solution_str or ""))
    if not matches:
        return None
    return matches[-1].group(1).strip()


def _has_valid_structure(solution_str: str) -> bool:
    if _bool_env("CODE_R1_REQUIRE_THINK", False):
        return bool(STRICT_STRUCTURE_RE.match(solution_str or ""))
    return bool(ANSWER_ONLY_STRUCTURE_RE.match(solution_str or ""))


def _extract_code_from_answer(answer: str) -> str:
    blocks = CODE_BLOCK_RE.findall(answer or "")
    return "\n\n".join(block.strip() for block in blocks if block.strip()).strip()


def _validate_answer_format(answer: str) -> tuple[Optional[str], str]:
    blocks = [block.strip() for block in CODE_BLOCK_RE.findall(answer or "") if block.strip()]
    if not blocks:
        return None, "missing_code_block"

    if _bool_env("CODE_R1_REQUIRE_SINGLE_CODE_BLOCK", True) and len(blocks) != 1:
        return None, "multiple_code_blocks"

    non_code_text = CODE_BLOCK_RE.sub("", answer or "").strip()
    if _bool_env("CODE_R1_FORBID_EXAMPLE_USAGE", True) and EXAMPLE_USAGE_RE.search(non_code_text):
        return None, "example_usage_outside_code"

    if _bool_env("CODE_R1_FORBID_EXAMPLE_USAGE", True) and EXAMPLE_USAGE_RE.search(blocks[0]):
        return None, "example_usage_in_code"

    return blocks[0], "ok"


def _format_result(score: float, passed: int = 0, total: int = 0, language: str = "python", reason: str = "") -> dict:
    return {
        "score": float(score),
        "raw_score": 0.0,
        "passed": int(passed),
        "total": int(total),
        "test_type": "unknown",
        "language": language,
        "reason": reason,
    }


def _as_dict(value: Any) -> dict[str, Any]:
    if isinstance(value, dict):
        return value
    if isinstance(value, str):
        return json.loads(value)
    raise TypeError(f"Unsupported ground_truth type: {type(value)}")


def _normalize_extra_info(extra_info: Any) -> dict[str, Any]:
    if isinstance(extra_info, dict):
        return extra_info
    if hasattr(extra_info, "item"):
        item = extra_info.item()
        return item if isinstance(item, dict) else {}
    return {}


def _run_python_script(script: str, sandbox_url: str, timeout: int) -> tuple[bool, str]:
    api_resp, err = code_rl_reward._call_run_code(sandbox_url, script, "python", run_timeout=timeout)
    if err:
        return False, err
    if not api_resp:
        return False, "empty_api_response"
    status = api_resp.get("status", "")
    run_result = api_resp.get("run_result") or {}
    stdout = run_result.get("stdout", "") or ""
    stderr = run_result.get("stderr", "") or ""
    if status != "Success":
        return False, stderr or status
    return True, stdout


def _score_functional(code: str, tests: str, extra_info: dict[str, Any], sandbox_url: str, timeout: int) -> dict:
    prefix = str(extra_info.get("prefix") or "")
    script = "\n\n".join(part for part in [prefix.strip(), code.strip(), tests.strip()] if part)
    passed, output = _run_python_script(script, sandbox_url=sandbox_url, timeout=timeout)
    return {
        "passed": 1 if passed else 0,
        "total": 1,
        "score": 1.0 if passed else 0.0,
        "test_type": "functional",
        "language": "python",
        "reason": "functional_passed" if passed else f"functional_failed: {output[:200]}",
    }


def _score_stdio(code: str, tests: dict[str, Any], sandbox_url: str, kwargs: dict[str, Any]) -> dict:
    if "inputs" in tests and "outputs" in tests:
        tests = {
            "input": tests.get("inputs", []),
            "output": tests.get("outputs", []),
            "type": "stdin_stdout",
            "fn_name": None,
        }
    return code_rl_reward.compute_score(
        data_source="code",
        solution_str=code,
        ground_truth=tests,
        sandbox_url=sandbox_url,
        timeout=kwargs.get("timeout", 10),
        max_cases=kwargs.get("max_cases", 20),
        parallel=kwargs.get("parallel", 4),
    )


def compute_score(data_source, solution_str, ground_truth, extra_info=None, **kwargs):
    format_score = _float_env("CODE_R1_FORMAT_SCORE", kwargs.get("format_score", 0.1))
    pass_score = _float_env("CODE_R1_PASS_SCORE", kwargs.get("pass_score", 1.1))
    bad_format_score = _float_env("CODE_R1_BAD_FORMAT_SCORE", kwargs.get("bad_format_score", -1.1))
    timeout = int(kwargs.get("timeout", os.environ.get("REWARD_TIMEOUT", 10)))
    sandbox_url = kwargs.get("sandbox_url") or kwargs.get("sandbox_fusion_url") or "http://0.0.0.0:8080/run_code"

    if not _has_valid_structure(solution_str or ""):
        return _format_result(bad_format_score, reason="bad_format")

    answer = _extract_answer(solution_str or "")
    if not answer:
        return _format_result(bad_format_score, reason="missing_answer")

    code, format_reason = _validate_answer_format(answer)
    if not code:
        return _format_result(bad_format_score, reason=format_reason)

    try:
        tests = _as_dict(ground_truth)
    except Exception as exc:
        return _format_result(bad_format_score, reason=f"bad_ground_truth: {exc}")

    extra = _normalize_extra_info(extra_info)
    if "functional" in tests:
        raw = _score_functional(code, tests["functional"], extra, sandbox_url=sandbox_url, timeout=timeout)
    elif "pytest" in tests:
        raw = _score_functional(code, tests["pytest"], extra, sandbox_url=sandbox_url, timeout=timeout)
        raw["test_type"] = "pytest"
    else:
        raw = _score_stdio(code, tests, sandbox_url=sandbox_url, kwargs=kwargs)

    if not isinstance(raw, dict):
        return raw

    passed = int(raw.get("passed", 0) or 0)
    total = int(raw.get("total", 0) or 0)
    all_passed = total > 0 and passed == total
    return {
        "score": float(pass_score if all_passed else format_score),
        "raw_score": float(raw.get("score", 0.0) or 0.0),
        "passed": passed,
        "total": total,
        "test_type": str(raw.get("test_type", "unknown")),
        "language": str(raw.get("language", "python")),
        "reason": "all_passed" if all_passed else str(raw.get("reason", "format_only")),
    }
