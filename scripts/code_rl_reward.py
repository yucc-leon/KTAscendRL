# Copyright 2026 KTAscendRL
# Reward function for Code RL that uses SandboxFusion's /run_code endpoint.
#
# Unlike scalebox.py which requires ScaleBox's /common_evaluate_batch,
# this directly calls SandboxFusion's /run_code for each test case
# and compares stdout output.
"""
Code RL reward function using SandboxFusion /run_code endpoint.

SandboxFusion only has /run_code (execute code, return stdout).
ScaleBox has /common_evaluate_batch (execute + compare test cases).
This bridges the gap by calling /run_code per test case and comparing outputs.

Usage in verl:
    custom_reward_function.path=scripts/code_rl_reward.py
    custom_reward_function.name=compute_score
    +custom_reward_function.reward_kwargs.sandbox_url='http://0.0.0.0:8080/run_code'
"""
import concurrent.futures
import json
import logging
import os
import random
import re
import time
import traceback
from typing import Any, Dict, List, Optional, Tuple

import requests

logger = logging.getLogger(__name__)
logger.setLevel(os.getenv("VERL_LOGGING_LEVEL", "INFO"))

MAX_RETRIES = 3
INITIAL_RETRY_DELAY = 1
API_TIMEOUT = 10
DEFAULT_RUN_TIMEOUT = 10


def _extract_code_and_language(solution_str: str) -> Tuple[str, str]:
    """Extract code from markdown blocks and detect language."""
    # Remove <think>...</think> tags
    solution = re.sub(r"<think>.*?</think>", "", solution_str, flags=re.DOTALL).strip()

    # Detect language from markdown fence
    lang_match = re.search(r"```(\w+)", solution_str)
    language = lang_match.group(1).strip() if lang_match else "python"

    # Extract code from markdown block if present
    code_match = re.search(r"```\w*\n(.*?)```", solution, flags=re.DOTALL)
    if code_match:
        code = code_match.group(1).strip()
    else:
        # No markdown block, use the whole thing
        code = solution

    return code, language


def _parse_test_cases(ground_truth) -> Tuple[Optional[Dict], Optional[Tuple]]:
    """Parse test cases from ground_truth field.

    Expected format: {"input": [...], "output": [...], "type": "stdin_stdout"|"function_call", "fn_name": ...}
    """
    test_cases = ground_truth
    if isinstance(test_cases, str):
        try:
            test_cases = json.loads(test_cases)
        except json.JSONDecodeError as e:
            logger.error("Failed to parse test_cases JSON: %s", e)
            return None, {"score": 0.0, "passed": 0, "total": 0, "language": "unknown"}

    if not isinstance(test_cases, dict) or "input" not in test_cases or "output" not in test_cases:
        logger.error("Invalid test_cases structure: %s", str(test_cases)[:100])
        return None, {"score": 0.0, "passed": 0, "total": 0, "language": "unknown"}

    return test_cases, None


def _build_function_call_wrapper(code: str, fn_name: str, test_input: str) -> str:
    """Wrap function-call style code with a driver that reads input and calls the function."""
    # For function_call type, the code may define either a top-level function
    # or a LeetCode-style Solution.method. Support both reward data formats.
    return f"""import bisect
import collections
import functools
import heapq
import itertools
import json
import math
import sys
from typing import *
from collections import *
from functools import *
from itertools import *
from heapq import *
from bisect import *

{code}

try:
    _args = json.loads('''{test_input}''')
except Exception:
    import ast as _ast
    _args = _ast.literal_eval('''{test_input}''')
_target = globals().get('{fn_name}')
if _target is None and 'Solution' in globals():
    _target = getattr(Solution(), '{fn_name}', None)
if _target is None:
    raise NameError('function or Solution method not found: {fn_name}')

def _call_target(_target, _args):
    if isinstance(_args, dict):
        return _target(**_args)
    if isinstance(_args, list):
        try:
            import inspect
            _sig = inspect.signature(_target)
            _params = [
                p for p in _sig.parameters.values()
                if p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD, p.KEYWORD_ONLY)
                and p.default is p.empty
            ]
            _has_varargs = any(p.kind == p.VAR_POSITIONAL for p in _sig.parameters.values())
            if len(_params) == 1 and not _has_varargs:
                return _target(_args)
        except Exception:
            pass
        return _target(*_args)
    return _target(_args)

_result = _call_target(_target, _args)
# This dataset's function_call expected outputs are list-wrapped (repr([return]));
# print the result wrapped so stdout matches "[<value>]".
print([_result])
"""


def _call_run_code(
    sandbox_url: str,
    code: str,
    language: str,
    stdin: Optional[str] = None,
    run_timeout: int = DEFAULT_RUN_TIMEOUT,
) -> Tuple[Optional[Dict], Optional[str]]:
    """Call SandboxFusion /run_code endpoint with retries."""
    payload = {
        "code": code,
        "language": language,
        "run_timeout": run_timeout,
        "compile_timeout": run_timeout,
    }
    if stdin is not None:
        payload["stdin"] = stdin

    headers = {"Content-Type": "application/json", "Accept": "application/json"}
    request_timeout = run_timeout * 2 + API_TIMEOUT

    last_error = None
    for attempt in range(MAX_RETRIES):
        try:
            resp = requests.post(
                sandbox_url,
                headers=headers,
                json=payload,
                timeout=request_timeout,
            )
            if resp.status_code in [500, 504] and attempt < MAX_RETRIES - 1:
                time.sleep(INITIAL_RETRY_DELAY * (attempt + 1))
                last_error = f"HTTP {resp.status_code}"
                continue
            resp.raise_for_status()
            return resp.json(), None
        except Exception as e:
            last_error = str(e)
            if attempt < MAX_RETRIES - 1:
                time.sleep(INITIAL_RETRY_DELAY * (attempt + 1))

    return None, f"API call failed after {MAX_RETRIES} attempts: {last_error}"


def _compare_output(actual: str, expected: str) -> bool:
    """Compare actual vs expected output, tolerant of whitespace and float precision."""
    actual = actual.strip()
    expected = expected.strip()

    if actual == expected:
        return True

    # Line-by-line comparison
    actual_lines = actual.split("\n")
    expected_lines = expected.split("\n")

    # Trim trailing empty lines
    while actual_lines and actual_lines[-1].strip() == "":
        actual_lines.pop()
    while expected_lines and expected_lines[-1].strip() == "":
        expected_lines.pop()

    if len(actual_lines) != len(expected_lines):
        return False

    for a, e in zip(actual_lines, expected_lines):
        a = a.strip()
        e = e.strip()
        if a == e:
            continue
        # Try float comparison
        try:
            if abs(float(a) - float(e)) / max(abs(float(e)), 1e-10) < 1e-5:
                continue
        except (ValueError, ZeroDivisionError):
            pass
        return False

    return True


def _compare_structural(actual: str, expected: str) -> bool:
    """Structural comparison for function_call outputs: parse both as Python
    literals and compare as objects, so list-wrapping ([254] vs 254 is handled by
    the wrapper printing [result]) and value-equal-but-repr-different cases
    ([True] == [1]) match. Returns False if either side can't be parsed."""
    import ast
    try:
        return ast.literal_eval(actual.strip()) == ast.literal_eval(expected.strip())
    except Exception:
        return False


def _evaluate_single_case(
    sandbox_url: str,
    code: str,
    language: str,
    test_input: str,
    expected_output: str,
    test_type: str,
    fn_name: Optional[str],
    run_timeout: int,
) -> Dict[str, Any]:
    """Evaluate code against a single test case."""
    result = {
        "passed": False,
        "input": test_input[:200],
        "expected": expected_output[:200],
        "actual": None,
        "error": None,
    }

    try:
        if test_type == "function_call" and fn_name:
            # Wrap code with function call driver
            wrapped_code = _build_function_call_wrapper(code, fn_name, test_input)
            api_resp, err = _call_run_code(sandbox_url, wrapped_code, language, run_timeout=run_timeout)
        else:
            # stdin/stdout mode
            api_resp, err = _call_run_code(sandbox_url, code, language, stdin=test_input, run_timeout=run_timeout)

        if err:
            result["error"] = err
            return result

        if not api_resp:
            result["error"] = "Empty API response"
            return result

        status = api_resp.get("status", "")
        run_result = api_resp.get("run_result") or {}
        stdout = run_result.get("stdout", "")
        stderr = run_result.get("stderr", "")

        result["actual"] = stdout[:200] if stdout else ""
        result["status"] = status

        if status != "Success":
            result["error"] = f"Execution failed: {status}"
            if stderr:
                result["error"] += f" stderr: {stderr[:200]}"
            return result

        if test_type == "function_call" and fn_name:
            result["passed"] = _compare_structural(stdout, expected_output) or _compare_output(stdout, expected_output)
        else:
            result["passed"] = _compare_output(stdout, expected_output)

    except Exception as e:
        result["error"] = f"Exception: {e}"

    return result


def compute_score(
    data_source,
    solution_str,
    ground_truth,
    extra_info=None,
    **kwargs,
):
    """Compute code score by running against test cases via SandboxFusion /run_code.

    Args:
        data_source: Not used.
        solution_str: Model output containing code (possibly in markdown block).
        ground_truth: JSON string or dict with test cases.
            {"input": [...], "output": [...], "type": "stdin_stdout"|"function_call", "fn_name": ...}
        extra_info: Not used.
        **kwargs:
            sandbox_url (str): SandboxFusion /run_code URL.
            timeout (int): Per-test-case timeout. Default 10.
            max_cases (int): Max test cases to run. Default 20.
            parallel (int): Max parallel requests. Default 4.
            early_stop_on_fail (bool): Stop after the first failed case. Useful
                when callers only need an all-pass/binary signal.

    Returns:
        tuple[float, list[dict]]: (score 0.0-1.0, metadata list)
    """
    sandbox_url = kwargs.get("sandbox_url")
    if not sandbox_url:
        # Fallback: try sandbox_fusion_url for backward compat with scalebox.py config
        sandbox_url = kwargs.get("sandbox_fusion_url")
        if sandbox_url:
            # Replace /common_evaluate_batch with /run_code
            sandbox_url = sandbox_url.replace("/common_evaluate_batch", "/run_code")
    if not sandbox_url:
        sandbox_url = "http://0.0.0.0:8080/run_code"

    timeout = kwargs.get("timeout", 10)
    max_cases = kwargs.get("max_cases", 20)
    parallel = kwargs.get("parallel", 4)
    early_stop_on_fail = bool(kwargs.get("early_stop_on_fail", False))

    # 1. Extract code and language
    code, language = _extract_code_and_language(solution_str)

    if not code.strip():
        return {"score": 0.0, "passed": 0, "total": 0, "language": "unknown"}

    # 2. Parse test cases
    test_cases, error_result = _parse_test_cases(ground_truth)
    if error_result is not None:
        return error_result

    inputs = test_cases.get("input", [])
    outputs = test_cases.get("output", [])
    test_type = test_cases.get("type", "stdin_stdout")
    fn_name = test_cases.get("fn_name")

    if not inputs or not outputs or len(inputs) != len(outputs):
        return {"score": 0.0, "passed": 0, "total": 0, "language": language}

    # Limit test cases — random sample for better coverage when pool > max_cases
    if len(inputs) > max_cases:
        indices = sorted(random.sample(range(len(inputs)), max_cases))
        inputs = [inputs[i] for i in indices]
        outputs = [outputs[i] for i in indices]
    else:
        inputs = inputs[:]
        outputs = outputs[:]

    # 3. Run test cases.
    results = []
    try:
        if early_stop_on_fail:
            for inp, out in zip(inputs, outputs):
                result = _evaluate_single_case(
                    sandbox_url, code, language, inp, out, test_type, fn_name, timeout,
                )
                results.append(result)
                if not result.get("passed", False):
                    break
        else:
            with concurrent.futures.ThreadPoolExecutor(max_workers=parallel) as executor:
                futures = []
                for inp, out in zip(inputs, outputs):
                    f = executor.submit(
                        _evaluate_single_case,
                        sandbox_url, code, language, inp, out, test_type, fn_name, timeout,
                    )
                    futures.append(f)

                for f in concurrent.futures.as_completed(futures):
                    try:
                        results.append(f.result(timeout=timeout * 3))
                    except Exception as e:
                        results.append({"passed": False, "error": str(e)})
    except Exception:
        return {"score": 0.0, "passed": 0, "total": 0, "language": language}

    # 4. Compute score. In early-stop mode, count unexecuted cases as failed so
    # callers that require all-pass keep the same semantics.
    passed = sum(1 for r in results if r.get("passed", False))
    executed = len(results)
    total = len(inputs) if early_stop_on_fail else executed
    score = passed / total if total > 0 else 0.0

    logger.info(
        "Code RL reward: %.2f (%d/%d passed, %d executed, lang=%s)",
        score,
        passed,
        total,
        executed,
        language,
    )
    return {"score": float(score), "passed": passed, "total": total, "language": language}
