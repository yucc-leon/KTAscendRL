"""LCB/EvalScope-style CodeRL reward.

This reward matches the LiveCodeBench evaluation protocol more closely than
the <answer>-based Code-R1 wrapper: a valid response is one complete Python
solution in a markdown code block. The extracted code is scored with the
existing SandboxFusion-backed CodeRL reward.
"""

from __future__ import annotations

import importlib.util
import os
import re
from pathlib import Path
from typing import Optional

_BASE_REWARD_PATH = Path(__file__).with_name("code_rl_reward.py")
_BASE_REWARD_SPEC = importlib.util.spec_from_file_location("code_rl_reward", _BASE_REWARD_PATH)
if _BASE_REWARD_SPEC is None or _BASE_REWARD_SPEC.loader is None:
    raise RuntimeError(f"Cannot load base CodeRL reward from {_BASE_REWARD_PATH}")
code_rl_reward = importlib.util.module_from_spec(_BASE_REWARD_SPEC)
_BASE_REWARD_SPEC.loader.exec_module(code_rl_reward)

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


def _extract_code(solution_str: str) -> tuple[Optional[str], str]:
    blocks = [block.strip() for block in CODE_BLOCK_RE.findall(solution_str or "") if block.strip()]
    if not blocks:
        return None, "missing_code_block"
    if _bool_env("LCB_REWARD_REQUIRE_SINGLE_CODE_BLOCK", True) and len(blocks) != 1:
        return None, "multiple_code_blocks"

    code = blocks[-1]
    non_code_text = CODE_BLOCK_RE.sub("", solution_str or "").strip()
    if _bool_env("LCB_REWARD_FORBID_EXAMPLE_USAGE", True):
        if EXAMPLE_USAGE_RE.search(non_code_text):
            return None, "example_usage_outside_code"
        if EXAMPLE_USAGE_RE.search(code):
            return None, "example_usage_in_code"
    return code, "ok"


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
    format_score = _float_env("LCB_REWARD_FORMAT_SCORE", kwargs.get("format_score", 0.1))
    pass_score = _float_env("LCB_REWARD_PASS_SCORE", kwargs.get("pass_score", 1.1))
    bad_format_score = _float_env("LCB_REWARD_BAD_FORMAT_SCORE", kwargs.get("bad_format_score", -1.1))
    reward_kwargs = dict(kwargs)
    reward_kwargs.setdefault("early_stop_on_fail", _bool_env("LCB_REWARD_EARLY_STOP_ON_FAIL", True))

    code, format_reason = _extract_code(solution_str or "")
    if not code:
        return _format_result(bad_format_score, reason=format_reason)

    raw = code_rl_reward.compute_score(data_source, code, ground_truth, extra_info=extra_info, **reward_kwargs)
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
