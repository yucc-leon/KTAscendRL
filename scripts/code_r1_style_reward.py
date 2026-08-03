"""Code-R1-style reward for CodeRL.

The existing CodeRL reward gives partial credit by test-case pass rate and is
lenient about response format. This reward is stricter:

- response must contain <answer>...</answer>; <think>...</think> is optional by default;
- executable code is extracted only from markdown code blocks inside <answer>;
- bad format receives the same negative score as CodeR1's coder1 reward;
- format-correct but failing code receives a small format score;
- all tests must pass to receive the pass score plus the format score.
"""

from __future__ import annotations

import os
import re
import importlib.util
from pathlib import Path
from typing import Optional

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


def compute_score(data_source, solution_str, ground_truth, extra_info=None, **kwargs):
    format_score = _float_env("CODE_R1_FORMAT_SCORE", kwargs.get("format_score", 0.1))
    pass_score = _float_env("CODE_R1_PASS_SCORE", kwargs.get("pass_score", 1.1))
    bad_format_score = _float_env("CODE_R1_BAD_FORMAT_SCORE", kwargs.get("bad_format_score", -1.1))

    if not _has_valid_structure(solution_str or ""):
        return _format_result(bad_format_score, reason="bad_format")

    answer = _extract_answer(solution_str or "")
    if not answer:
        return _format_result(bad_format_score, reason="missing_answer")

    code, format_reason = _validate_answer_format(answer)
    if not code:
        return _format_result(bad_format_score, reason=format_reason)

    # Reuse the established SandboxFusion execution path, but pass only the
    # extracted answer code so explanations outside <answer> cannot be rewarded.
    raw = code_rl_reward.compute_score(data_source, code, ground_truth, extra_info=extra_info, **kwargs)
    if not isinstance(raw, dict):
        return raw

    passed = int(raw.get("passed", 0) or 0)
    total = int(raw.get("total", 0) or 0)
    language = raw.get("language", "python")
    all_passed = total > 0 and passed == total

    return {
        "score": float(pass_score if all_passed else format_score),
        "raw_score": float(raw.get("score", 0.0) or 0.0),
        "passed": passed,
        "total": total,
        "test_type": str(raw.get("test_type", "unknown")),
        "language": str(language),
        "reason": "all_passed" if all_passed else "format_only",
    }
