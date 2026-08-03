#!/usr/bin/env python3
"""Build Budget Code Eval v1.

v1 is a deterministic, template-generated internal code probe. It is designed
for short-output reasoning-model checkpoint checks under 512/1024/2048 token
budgets. Correctness is still deterministic execution only.
"""

from __future__ import annotations

import argparse
import json
import random
from collections import Counter
from pathlib import Path
from typing import Any


DEFAULT_SEED = 20260707
BUDGET = {"max_input_tokens": 1300, "max_output_tokens": [512, 1024, 2048]}


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def make_sample(
    *,
    sample_id: str,
    task_type: str,
    family: str,
    domain_tags: list[str],
    transfer_tags: list[str],
    protocol: str,
    difficulty: str,
    prompt: str,
    scoring: dict[str, Any],
    starter_code: str = "",
    common_failures: list[str] | None = None,
    reference_solution: str | None = None,
    include_reference: bool = False,
) -> dict[str, Any]:
    row: dict[str, Any] = {
        "id": sample_id,
        "task_type": task_type,
        "family": family,
        "domain_tags": domain_tags,
        "transfer_tags": transfer_tags,
        "protocol": protocol,
        "difficulty": difficulty,
        "budget": BUDGET,
        "prompt": prompt,
        "starter_code": starter_code,
        "scoring": scoring,
        "expected_diagnostic": {"common_failures": common_failures or []},
    }
    if include_reference and reference_solution is not None:
        row["_reference_solution"] = reference_solution
    return row


def function_scoring(function_name: str, tests: list[dict[str, Any]], timeout: float = 2.0) -> dict[str, Any]:
    return {
        "method": "function_tests",
        "function_name": function_name,
        "timeout_seconds": timeout,
        "tests": tests,
    }


def stdin_scoring(tests: list[dict[str, Any]], timeout: float = 2.0) -> dict[str, Any]:
    return {"method": "stdin_tests", "timeout_seconds": timeout, "tests": tests}


def build_array_filters(include_reference: bool) -> list[dict[str, Any]]:
    specs = [
        (
            "sum_even_values",
            "Return the sum of all even integers in nums.",
            [[1, 2, 3, 4], [-2, -3, 6], []],
            [6, 4, 0],
            "def sum_even_values(nums):\n    return sum(x for x in nums if x % 2 == 0)\n",
            ["negative_even", "empty_input"],
        ),
        (
            "count_positive_after_first_zero",
            "Return how many positive integers appear after the first zero in nums. If nums has no zero, return 0.",
            [[1, 0, 2, -3, 4], [1, 2, 3], [0, -1, 5, 6]],
            [2, 0, 2],
            (
                "def count_positive_after_first_zero(nums):\n"
                "    if 0 not in nums:\n"
                "        return 0\n"
                "    i = nums.index(0)\n"
                "    return sum(1 for x in nums[i + 1:] if x > 0)\n"
            ),
            ["no_zero_case", "off_by_one"],
        ),
        (
            "max_gap_sorted",
            "Return the largest difference between adjacent values after sorting nums. Return 0 if nums has fewer than two values.",
            [[3, 1, 9, 2], [5], [-2, -10, 4]],
            [6, 0, 8],
            (
                "def max_gap_sorted(nums):\n"
                "    nums = sorted(nums)\n"
                "    return max((b - a for a, b in zip(nums, nums[1:])), default=0)\n"
            ),
            ["unsorted_input", "short_input"],
        ),
        (
            "stable_dedup",
            "Return a new list with duplicates removed from nums, keeping the first occurrence order.",
            [[3, 1, 3, 2, 1], [], [0, 0, -1, 0]],
            [[3, 1, 2], [], [0, -1]],
            (
                "def stable_dedup(nums):\n"
                "    seen = set()\n"
                "    out = []\n"
                "    for x in nums:\n"
                "        if x not in seen:\n"
                "            seen.add(x)\n"
                "            out.append(x)\n"
                "    return out\n"
            ),
            ["order_lost", "empty_input"],
        ),
        (
            "rotate_left",
            "Return a new list equal to nums rotated left by k positions. k may be larger than len(nums). Empty nums returns [].",
            [[1, 2, 3, 4], 1, [1, 2, 3], 5, [], 7],
            [[2, 3, 4, 1], [3, 1, 2], []],
            (
                "def rotate_left(nums, k):\n"
                "    if not nums:\n"
                "        return []\n"
                "    k %= len(nums)\n"
                "    return nums[k:] + nums[:k]\n"
            ),
            ["k_modulo", "empty_input"],
        ),
        (
            "longest_nonnegative_run",
            "Return the length of the longest contiguous run of values >= 0 in nums.",
            [[1, 0, -1, 2, 3], [-1, -2], [0, 0, 1]],
            [2, 0, 3],
            (
                "def longest_nonnegative_run(nums):\n"
                "    best = cur = 0\n"
                "    for x in nums:\n"
                "        if x >= 0:\n"
                "            cur += 1\n"
                "            best = max(best, cur)\n"
                "        else:\n"
                "            cur = 0\n"
                "    return best\n"
            ),
            ["zero_boundary", "reset_missing"],
        ),
        (
            "pair_sums_sorted",
            "Return sorted unique sums nums[i] + nums[j] over all pairs i < j.",
            [[1, 2, 2], [0, -1, 1], [5]],
            [[3, 4], [-1, 0, 1], []],
            (
                "def pair_sums_sorted(nums):\n"
                "    out = set()\n"
                "    for i in range(len(nums)):\n"
                "        for j in range(i + 1, len(nums)):\n"
                "            out.add(nums[i] + nums[j])\n"
                "    return sorted(out)\n"
            ),
            ["self_pair_used", "duplicates_not_removed"],
        ),
        (
            "clamp_values",
            "Return a new list where every value below lo becomes lo and every value above hi becomes hi.",
            [[-3, 0, 5, 9], 0, 6, [1, 2], 5, 7, [], -1, 1],
            [[0, 0, 5, 6], [5, 5], []],
            (
                "def clamp_values(nums, lo, hi):\n"
                "    return [min(max(x, lo), hi) for x in nums]\n"
            ),
            ["bounds_reversed", "input_mutation"],
        ),
    ]
    rows = []
    for i, (fn, text, flat_inputs, outputs, ref, failures) in enumerate(specs, 1):
        tests = []
        one_arg = {
            "sum_even_values",
            "count_positive_after_first_zero",
            "max_gap_sorted",
            "stable_dedup",
            "longest_nonnegative_run",
            "pair_sums_sorted",
        }
        if fn in one_arg:
            tests = [{"input": [inp], "output": out} for inp, out in zip(flat_inputs, outputs)]
        elif fn == "rotate_left":
            tests = [{"input": flat_inputs[j : j + 2], "output": outputs[j // 2]} for j in range(0, len(flat_inputs), 2)]
        else:
            step = 3
            tests = [{"input": flat_inputs[j : j + step], "output": outputs[j // step]} for j in range(0, len(flat_inputs), step)]
        rows.append(
            make_sample(
                sample_id=f"bce_v1_arr_{i:04d}",
                task_type="function_completion",
                family="array_transform",
                domain_tags=["array"],
                transfer_tags=["semantic_understanding", "boundary_conditions", "implementation_precision"],
                protocol="function",
                difficulty="easy",
                prompt=f"Define a Python function {fn}. {text}",
                starter_code=f"def {fn}(*args):\n    pass\n",
                scoring=function_scoring(fn, tests),
                common_failures=failures,
                reference_solution=ref,
                include_reference=include_reference,
            )
        )
    return rows


def build_search_and_range(include_reference: bool) -> list[dict[str, Any]]:
    specs = [
        (
            "first_gt",
            "nums is sorted in nondecreasing order. Return the first index i with nums[i] > target, or len(nums).",
            [[[1, 2, 2, 4], 2], [[1, 3, 5], 0], [[], 1]],
            [3, 0, 0],
            "def first_gt(nums, target):\n    lo, hi = 0, len(nums)\n    while lo < hi:\n        mid = (lo + hi) // 2\n        if nums[mid] > target:\n            hi = mid\n        else:\n            lo = mid + 1\n    return lo\n",
            ["duplicate_handling", "empty_input"],
        ),
        (
            "last_le",
            "nums is sorted in nondecreasing order. Return the last index i with nums[i] <= target, or -1.",
            [[[1, 2, 2, 4], 2], [[1, 3, 5], 0], [[], 1]],
            [2, -1, -1],
            "def last_le(nums, target):\n    i = first_gt(nums, target) if False else 0\n    lo, hi = 0, len(nums)\n    while lo < hi:\n        mid = (lo + hi) // 2\n        if nums[mid] <= target:\n            lo = mid + 1\n        else:\n            hi = mid\n    return lo - 1\n",
            ["off_by_one", "not_found_case"],
        ),
        (
            "range_sum_queries",
            "nums is a list of integers and queries are [l, r] inclusive ranges. Return one sum per query.",
            [[[2, -1, 3], [[0, 2], [1, 1]]], [[], []], [[5], [[0, 0]]]],
            [[4, -1], [], [5]],
            (
                "def range_sum_queries(nums, queries):\n"
                "    pref = [0]\n"
                "    for x in nums:\n"
                "        pref.append(pref[-1] + x)\n"
                "    return [pref[r + 1] - pref[l] for l, r in queries]\n"
            ),
            ["exclusive_range", "empty_queries"],
        ),
        (
            "count_values_in_closed_range",
            "Return how many values x in nums satisfy lo <= x <= hi.",
            [[[1, 2, 3, 4], 2, 3], [[-2, 0, 5], -3, -1], [[], 0, 9]],
            [2, 1, 0],
            "def count_values_in_closed_range(nums, lo, hi):\n    return sum(1 for x in nums if lo <= x <= hi)\n",
            ["exclusive_bounds", "empty_input"],
        ),
        (
            "nearest_left_smaller",
            "For each index i, return the nearest value to its left that is strictly smaller than nums[i], or None.",
            [[[2, 1, 3, 2]], [[1, 1, 1]], [[]]],
            [[None, None, 1, 1], [None, None, None], []],
            (
                "def nearest_left_smaller(nums):\n"
                "    st = []\n"
                "    out = []\n"
                "    for x in nums:\n"
                "        while st and st[-1] >= x:\n"
                "            st.pop()\n"
                "        out.append(st[-1] if st else None)\n"
                "        st.append(x)\n"
                "    return out\n"
            ),
            ["strict_vs_nonstrict", "stack_update"],
        ),
        (
            "window_max_sums",
            "Return the maximum sum over every contiguous window of length k. If k is invalid, return None.",
            [[[1, 2, 3, 4], 2], [[5, -1, 2], 3], [[1, 2], 0]],
            [7, 6, None],
            (
                "def window_max_sums(nums, k):\n"
                "    if k <= 0 or k > len(nums):\n"
                "        return None\n"
                "    cur = sum(nums[:k])\n"
                "    best = cur\n"
                "    for i in range(k, len(nums)):\n"
                "        cur += nums[i] - nums[i - k]\n"
                "        best = max(best, cur)\n"
                "    return best\n"
            ),
            ["invalid_k", "sliding_update"],
        ),
    ]
    rows = []
    for i, (fn, text, inputs, outputs, ref, failures) in enumerate(specs, 1):
        rows.append(
            make_sample(
                sample_id=f"bce_v1_rng_{i:04d}",
                task_type="function_completion",
                family="search_and_range",
                domain_tags=["array", "search"],
                transfer_tags=["algorithm_selection", "boundary_conditions", "implementation_precision"],
                protocol="function",
                difficulty="medium",
                prompt=f"Define a Python function {fn}. {text}",
                starter_code=f"def {fn}(*args):\n    pass\n",
                scoring=function_scoring(fn, [{"input": inp, "output": out} for inp, out in zip(inputs, outputs)]),
                common_failures=failures,
                reference_solution=ref,
                include_reference=include_reference,
            )
        )
    return rows


def build_strings(include_reference: bool) -> list[dict[str, Any]]:
    specs = [
        (
            "is_balanced_parens",
            "Return True iff s contains balanced parentheses using only '(' and ')'.",
            [["(())"], ["(()"], [""], [")("]],
            [True, False, True, False],
            (
                "def is_balanced_parens(s):\n"
                "    bal = 0\n"
                "    for ch in s:\n"
                "        bal += 1 if ch == '(' else -1\n"
                "        if bal < 0:\n"
                "            return False\n"
                "    return bal == 0\n"
            ),
            ["prefix_negative", "empty_string"],
        ),
        (
            "reverse_words_keep_spaces",
            "Reverse the order of whitespace-separated words and join them with a single space.",
            [["  alpha beta  gamma "], [""], ["one"]],
            ["gamma beta alpha", "", "one"],
            "def reverse_words_keep_spaces(s):\n    return ' '.join(reversed(s.split()))\n",
            ["multiple_spaces", "empty_string"],
        ),
        (
            "most_frequent_char",
            "Return the most frequent character in s. Break ties by earliest first appearance. Return '' for empty input.",
            [["abcaabb"], ["bbaa"], [""]],
            ["a", "b", ""],
            (
                "def most_frequent_char(s):\n"
                "    if not s:\n"
                "        return ''\n"
                "    counts = {}\n"
                "    best = s[0]\n"
                "    for ch in s:\n"
                "        counts[ch] = counts.get(ch, 0) + 1\n"
                "        if counts[ch] > counts[best]:\n"
                "            best = ch\n"
                "    return best\n"
            ),
            ["tie_break", "empty_string"],
        ),
        (
            "split_csv_simple",
            "Split a comma-separated string into fields after stripping spaces around each field. Empty fields are kept.",
            [["a, b,,c "], [""], [" x "]],
            [["a", "b", "", "c"], [""], ["x"]],
            "def split_csv_simple(s):\n    return [part.strip() for part in s.split(',')]\n",
            ["empty_field", "strip_spaces"],
        ),
        (
            "longest_digit_run",
            "Return the length of the longest contiguous run of decimal digits in s.",
            [["ab12c345"], ["abc"], ["7x88"]],
            [3, 0, 2],
            (
                "def longest_digit_run(s):\n"
                "    best = cur = 0\n"
                "    for ch in s:\n"
                "        if ch.isdigit():\n"
                "            cur += 1\n"
                "            best = max(best, cur)\n"
                "        else:\n"
                "            cur = 0\n"
                "    return best\n"
            ),
            ["reset_missing", "no_digits"],
        ),
        (
            "remove_adjacent_pairs",
            "Repeatedly remove adjacent equal character pairs and return the final string.",
            [["abbaca"], ["azxxzy"], [""]],
            ["ca", "ay", ""],
            (
                "def remove_adjacent_pairs(s):\n"
                "    st = []\n"
                "    for ch in s:\n"
                "        if st and st[-1] == ch:\n"
                "            st.pop()\n"
                "        else:\n"
                "            st.append(ch)\n"
                "    return ''.join(st)\n"
            ),
            ["single_pass_only", "stack_update"],
        ),
    ]
    rows = []
    for i, (fn, text, inputs, outputs, ref, failures) in enumerate(specs, 1):
        rows.append(
            make_sample(
                sample_id=f"bce_v1_str_{i:04d}",
                task_type="function_completion",
                family="string_parsing",
                domain_tags=["string"],
                transfer_tags=["semantic_understanding", "state_tracking", "boundary_conditions"],
                protocol="function",
                difficulty="easy",
                prompt=f"Define a Python function {fn}. {text}",
                starter_code=f"def {fn}(s):\n    pass\n",
                scoring=function_scoring(fn, [{"input": inp, "output": out} for inp, out in zip(inputs, outputs)]),
                common_failures=failures,
                reference_solution=ref,
                include_reference=include_reference,
            )
        )
    return rows


def build_structured_algorithms(include_reference: bool) -> list[dict[str, Any]]:
    specs = [
        (
            "merge_touching_intervals",
            "Return sorted closed intervals after merging intervals that overlap or touch.",
            [[[[1, 2], [2, 4], [6, 7]]], [[]], [[[5, 6], [1, 2]]]],
            [[[1, 4], [6, 7]], [], [[1, 2], [5, 6]]],
            (
                "def merge_touching_intervals(intervals):\n"
                "    intervals = sorted([x[:] for x in intervals])\n"
                "    out = []\n"
                "    for s, e in intervals:\n"
                "        if not out or s > out[-1][1] + 1:\n"
                "            out.append([s, e])\n"
                "        else:\n"
                "            out[-1][1] = max(out[-1][1], e)\n"
                "    return out\n"
            ),
            ["touching_not_merged", "input_mutation"],
            ["interval", "sorting"],
        ),
        (
            "total_covered_integer_points",
            "Intervals are inclusive integer [start, end]. Return how many distinct integer points are covered.",
            [[[[1, 3], [3, 5]]], [[]], [[[-1, 1], [5, 5]]]],
            [5, 0, 4],
            (
                "def total_covered_integer_points(intervals):\n"
                "    pts = set()\n"
                "    for s, e in intervals:\n"
                "        pts.update(range(s, e + 1))\n"
                "    return len(pts)\n"
            ),
            ["exclusive_end", "overlap_double_count"],
            ["interval"],
        ),
        (
            "component_count",
            "n nodes are 0..n-1 and edges are undirected. Return the number of connected components.",
            [[5, [[0, 1], [3, 4]]], [1, []], [4, [[0, 0], [1, 2], [2, 1]]]],
            [3, 1, 3],
            (
                "def component_count(n, edges):\n"
                "    g = [[] for _ in range(n)]\n"
                "    for u, v in edges:\n"
                "        g[u].append(v); g[v].append(u)\n"
                "    seen = set()\n"
                "    ans = 0\n"
                "    for i in range(n):\n"
                "        if i in seen:\n"
                "            continue\n"
                "        ans += 1\n"
                "        stack = [i]; seen.add(i)\n"
                "        while stack:\n"
                "            u = stack.pop()\n"
                "            for v in g[u]:\n"
                "                if v not in seen:\n"
                "                    seen.add(v); stack.append(v)\n"
                "    return ans\n"
            ),
            ["directed_edge_assumption", "isolated_nodes"],
            ["graph", "dfs"],
        ),
        (
            "shortest_grid_path",
            "grid is a list of equal-length strings with '.' open and '#' blocked. Return the shortest 4-neighbor path length from start to goal, or -1.",
            [[["..", ".."], [0, 0], [1, 1]], [[".#", "#."], [0, 0], [1, 1]], [["."], [0, 0], [0, 0]]],
            [2, -1, 0],
            (
                "from collections import deque\n"
                "def shortest_grid_path(grid, start, goal):\n"
                "    if not grid:\n"
                "        return -1\n"
                "    q = deque([(start[0], start[1], 0)])\n"
                "    seen = {(start[0], start[1])}\n"
                "    while q:\n"
                "        r, c, d = q.popleft()\n"
                "        if [r, c] == goal:\n"
                "            return d\n"
                "        for dr, dc in ((1,0),(-1,0),(0,1),(0,-1)):\n"
                "            nr, nc = r + dr, c + dc\n"
                "            if 0 <= nr < len(grid) and 0 <= nc < len(grid[0]) and grid[nr][nc] == '.' and (nr, nc) not in seen:\n"
                "                seen.add((nr, nc)); q.append((nr, nc, d + 1))\n"
                "    return -1\n"
            ),
            ["diagonal_move", "unreachable_case"],
            ["grid", "bfs"],
        ),
        (
            "max_non_adjacent_sum",
            "Return the maximum sum of selected values with no adjacent indices. Selecting no values is allowed.",
            [[[2, 7, 9, 3, 1]], [[-5, -1]], [[4]]],
            [12, 0, 4],
            (
                "def max_non_adjacent_sum(nums):\n"
                "    take = skip = 0\n"
                "    for x in nums:\n"
                "        take, skip = skip + x, max(skip, take)\n"
                "    return max(take, skip)\n"
            ),
            ["negative_values", "adjacent_selected"],
            ["dp", "array"],
        ),
        (
            "count_decodings_12",
            "s contains only digits '1' and '2'. Count decodings where each single digit or valid two-digit number 11, 12, 21, 22 is a token.",
            [["1"], ["12"], ["121"]],
            [1, 2, 3],
            (
                "def count_decodings_12(s):\n"
                "    if not s:\n"
                "        return 1\n"
                "    a, b = 1, 1\n"
                "    for i in range(1, len(s)):\n"
                "        a, b = b, b + a\n"
                "    return b\n"
            ),
            ["base_case", "two_digit_transition"],
            ["dp", "string"],
        ),
    ]
    rows = []
    for i, (fn, text, inputs, outputs, ref, failures, domain) in enumerate(specs, 1):
        rows.append(
            make_sample(
                sample_id=f"bce_v1_alg_{i:04d}",
                task_type="short_code_generation",
                family="structured_algorithm",
                domain_tags=domain,
                transfer_tags=["algorithm_selection", "multi_step_reasoning", "boundary_conditions"],
                protocol="function",
                difficulty="medium",
                prompt=f"Write Python code defining {fn}. {text}",
                scoring=function_scoring(fn, [{"input": inp, "output": out} for inp, out in zip(inputs, outputs)], 3.0),
                common_failures=failures,
                reference_solution=ref,
                include_reference=include_reference,
            )
        )
    return rows


def build_bugfix(include_reference: bool) -> list[dict[str, Any]]:
    specs = [
        (
            "min_value",
            "The function should return the minimum value in nums, or None for empty input. It currently initializes the answer incorrectly.",
            "def min_value(nums):\n    ans = 0\n    for x in nums:\n        ans = min(ans, x)\n    return ans\n",
            [[[3, 1, 2]], [[5]], [[]]],
            [1, 5, None],
            "def min_value(nums):\n    if not nums:\n        return None\n    ans = nums[0]\n    for x in nums[1:]:\n        ans = min(ans, x)\n    return ans\n",
            ["wrong_identity", "empty_input"],
        ),
        (
            "all_unique",
            "The function should return True iff all values in nums are unique. It currently returns too early.",
            "def all_unique(nums):\n    seen = set()\n    for x in nums:\n        if x in seen:\n            return False\n        return True\n",
            [[[1, 2, 3]], [[1, 2, 1]], [[]]],
            [True, False, True],
            "def all_unique(nums):\n    seen = set()\n    for x in nums:\n        if x in seen:\n            return False\n        seen.add(x)\n    return True\n",
            ["early_return", "empty_input"],
        ),
        (
            "middle_value",
            "The function should return the middle element of a non-empty list. For even length, return the left middle. It currently uses the right middle.",
            "def middle_value(nums):\n    return nums[len(nums) // 2]\n",
            [[[1, 2, 3]], [[1, 2, 3, 4]], [[9]]],
            [2, 2, 9],
            "def middle_value(nums):\n    return nums[(len(nums) - 1) // 2]\n",
            ["even_length", "index_formula"],
        ),
        (
            "has_path_directed",
            "The function should test reachability in a directed graph. It currently treats edges as undirected.",
            "def has_path_directed(n, edges, source, target):\n    g = [[] for _ in range(n)]\n    for u, v in edges:\n        g[u].append(v)\n        g[v].append(u)\n    stack = [source]\n    seen = set()\n    while stack:\n        u = stack.pop()\n        if u == target:\n            return True\n        if u in seen:\n            continue\n        seen.add(u)\n        stack.extend(g[u])\n    return False\n",
            [[3, [[0, 1], [1, 2]], 2, 0], [3, [[0, 1], [1, 2]], 0, 2], [1, [], 0, 0]],
            [False, True, True],
            (
                "def has_path_directed(n, edges, source, target):\n"
                "    g = [[] for _ in range(n)]\n"
                "    for u, v in edges:\n"
                "        g[u].append(v)\n"
                "    stack = [source]\n"
                "    seen = set()\n"
                "    while stack:\n"
                "        u = stack.pop()\n"
                "        if u == target:\n"
                "            return True\n"
                "        if u in seen:\n"
                "            continue\n"
                "        seen.add(u)\n"
                "        stack.extend(g[u])\n"
                "    return False\n"
            ),
            ["directed_vs_undirected", "source_equals_target"],
        ),
        (
            "parse_ints",
            "The function should parse all whitespace-separated integers from s. It currently only splits on a single space.",
            "def parse_ints(s):\n    return [int(x) for x in s.split(' ') if x]\n",
            [["1 2 3"], ["  -1\n2\t3 "], [""]],
            [[1, 2, 3], [-1, 2, 3], []],
            "def parse_ints(s):\n    return [int(x) for x in s.split()]\n",
            ["whitespace_handling", "empty_string"],
        ),
        (
            "count_islands_4dir",
            "The function should count 4-direction connected land components in a grid of '1' and '0'. It currently also connects diagonals.",
            "def count_islands_4dir(grid):\n    if not grid:\n        return 0\n    seen = set()\n    dirs = [(dr, dc) for dr in (-1,0,1) for dc in (-1,0,1) if (dr,dc)!=(0,0)]\n    def dfs(r,c):\n        if (r,c) in seen or r<0 or c<0 or r>=len(grid) or c>=len(grid[0]) or grid[r][c] != '1':\n            return\n        seen.add((r,c))\n        for dr,dc in dirs:\n            dfs(r+dr,c+dc)\n    ans = 0\n    for r in range(len(grid)):\n        for c in range(len(grid[0])):\n            if grid[r][c] == '1' and (r,c) not in seen:\n                ans += 1\n                dfs(r,c)\n    return ans\n",
            [[["10", "01"]], [["11", "01"]], [[]]],
            [2, 1, 0],
            (
                "def count_islands_4dir(grid):\n"
                "    if not grid:\n"
                "        return 0\n"
                "    seen = set()\n"
                "    dirs = [(1,0),(-1,0),(0,1),(0,-1)]\n"
                "    def dfs(r,c):\n"
                "        if (r,c) in seen or r<0 or c<0 or r>=len(grid) or c>=len(grid[0]) or grid[r][c] != '1':\n"
                "            return\n"
                "        seen.add((r,c))\n"
                "        for dr,dc in dirs:\n"
                "            dfs(r+dr,c+dc)\n"
                "    ans = 0\n"
                "    for r in range(len(grid)):\n"
                "        for c in range(len(grid[0])):\n"
                "            if grid[r][c] == '1' and (r,c) not in seen:\n"
                "                ans += 1\n"
                "                dfs(r,c)\n"
                "    return ans\n"
            ),
            ["diagonal_connectivity", "empty_grid"],
        ),
    ]
    rows = []
    for i, (fn, text, buggy, inputs, outputs, ref, failures) in enumerate(specs, 1):
        rows.append(
            make_sample(
                sample_id=f"bce_v1_fix_{i:04d}",
                task_type="bug_fix",
                family="bug_fix",
                domain_tags=["debugging"],
                transfer_tags=["debugging", "semantic_understanding", "implementation_precision"],
                protocol="function",
                difficulty="medium",
                prompt=f"{text} Return corrected Python code defining {fn}.\n\n{buggy}",
                scoring=function_scoring(fn, [{"input": inp, "output": out} for inp, out in zip(inputs, outputs)], 3.0),
                common_failures=failures,
                reference_solution=ref,
                include_reference=include_reference,
            )
        )
    return rows


def build_stdin(include_reference: bool) -> list[dict[str, Any]]:
    specs = [
        (
            "sum_abs",
            "Write a complete Python program. Input: integer n, then a line of n integers. Output the sum of absolute values.",
            [{"stdin": "4\n-1 2 -3 4\n", "stdout": "10\n"}, {"stdin": "0\n\n", "stdout": "0\n"}],
            "import sys\nn=int(sys.stdin.readline() or 0)\narr=list(map(int, sys.stdin.readline().split())) if n else []\nprint(sum(abs(x) for x in arr))\n",
            ["empty_input", "negative_values"],
        ),
        (
            "line_lengths",
            "Write a complete Python program. Input: integer n, then n lines. Output the length of each line after stripping only the trailing newline, one per line.",
            [{"stdin": "3\na\nhello\n\n", "stdout": "1\n5\n0\n"}, {"stdin": "1\nx y\n", "stdout": "3\n"}],
            "import sys\nn=int(sys.stdin.readline() or 0)\nout=[]\nfor _ in range(n):\n    out.append(str(len(sys.stdin.readline().rstrip('\\n'))))\nprint('\\n'.join(out))\n",
            ["blank_line", "spaces_inside_line"],
        ),
        (
            "matrix_trace",
            "Write a complete Python program. Input: integer n, then n rows of n integers. Output the matrix trace.",
            [{"stdin": "2\n1 2\n3 4\n", "stdout": "5\n"}, {"stdin": "1\n-7\n", "stdout": "-7\n"}],
            "import sys\nn=int(sys.stdin.readline() or 0)\nans=0\nfor i in range(n):\n    row=list(map(int, sys.stdin.readline().split()))\n    ans += row[i]\nprint(ans)\n",
            ["row_index", "negative_values"],
        ),
        (
            "palindrome_lines",
            "Write a complete Python program. Input: integer n, then n lines. For each line, output YES if it is a palindrome after ignoring spaces and case, else NO.",
            [{"stdin": "2\nNever odd or even\nabc\n", "stdout": "YES\nNO\n"}, {"stdin": "1\nA a\n", "stdout": "YES\n"}],
            "import sys\nn=int(sys.stdin.readline() or 0)\nout=[]\nfor _ in range(n):\n    s=sys.stdin.readline().rstrip('\\n')\n    t=''.join(s.lower().split())\n    out.append('YES' if t == t[::-1] else 'NO')\nprint('\\n'.join(out))\n",
            ["case_sensitive", "space_handling"],
        ),
    ]
    rows = []
    for i, (name, prompt, tests, ref, failures) in enumerate(specs, 1):
        rows.append(
            make_sample(
                sample_id=f"bce_v1_io_{i:04d}",
                task_type="short_code_generation",
                family="stdin_protocol",
                domain_tags=["io"],
                transfer_tags=["protocol_following", "implementation_precision", "boundary_conditions"],
                protocol="stdin",
                difficulty="easy",
                prompt=prompt,
                scoring=stdin_scoring(tests),
                common_failures=failures,
                reference_solution=ref,
                include_reference=include_reference,
            )
        )
    return rows


def build_seeded_variants(seed: int, include_reference: bool) -> list[dict[str, Any]]:
    rng = random.Random(seed + 17)
    rows: list[dict[str, Any]] = []

    for i in range(1, 11):
        mod = rng.choice([3, 4, 5, 6, 7])
        rem = rng.randrange(mod)
        fn = f"count_mod_{mod}_eq_{rem}_{i:02d}"
        cases = []
        for _ in range(3):
            nums = [rng.randint(-12, 18) for _ in range(rng.randint(0, 8))]
            cases.append({"input": [nums], "output": sum(1 for x in nums if x % mod == rem)})
        ref = f"def {fn}(nums):\n    return sum(1 for x in nums if x % {mod} == {rem})\n"
        rows.append(
            make_sample(
                sample_id=f"bce_v1_gen_arr_{i:04d}",
                task_type="function_completion",
                family="seeded_array_predicate",
                domain_tags=["array", "modular_arithmetic"],
                transfer_tags=["semantic_understanding", "boundary_conditions", "implementation_precision"],
                protocol="function",
                difficulty="easy",
                prompt=(
                    f"Define a Python function {fn}(nums). Return how many integers x in nums satisfy "
                    f"x % {mod} == {rem}. Python modulo semantics apply for negative integers."
                ),
                starter_code=f"def {fn}(nums):\n    pass\n",
                scoring=function_scoring(fn, cases),
                common_failures=["negative_modulo", "empty_input"],
                reference_solution=ref,
                include_reference=include_reference,
            )
        )

    markers = ["#", "|", ":", "@", "/"]
    for i in range(1, 11):
        marker = rng.choice(markers)
        fn = f"chars_after_marker_{i:02d}"
        cases = []
        for s in [
            f"ab{marker}cde",
            f"{marker}",
            "no marker here",
        ]:
            expected = "" if marker not in s else s[s.index(marker) + 1 :]
            cases.append({"input": [s], "output": expected})
        ref = (
            f"def {fn}(s):\n"
            f"    if {marker!r} not in s:\n"
            "        return ''\n"
            f"    return s[s.index({marker!r}) + 1:]\n"
        )
        rows.append(
            make_sample(
                sample_id=f"bce_v1_gen_str_{i:04d}",
                task_type="function_completion",
                family="seeded_string_extraction",
                domain_tags=["string"],
                transfer_tags=["semantic_understanding", "boundary_conditions", "implementation_precision"],
                protocol="function",
                difficulty="easy",
                prompt=(
                    f"Define a Python function {fn}(s). Return the substring after the first {marker!r} "
                    "character. If the marker is absent, return an empty string."
                ),
                starter_code=f"def {fn}(s):\n    pass\n",
                scoring=function_scoring(fn, cases),
                common_failures=["missing_marker", "last_marker_used"],
                reference_solution=ref,
                include_reference=include_reference,
            )
        )

    return rows


def build_v1_rows(seed: int, include_reference: bool = False) -> list[dict[str, Any]]:
    rows = (
        build_array_filters(include_reference)
        + build_search_and_range(include_reference)
        + build_strings(include_reference)
        + build_structured_algorithms(include_reference)
        + build_bugfix(include_reference)
        + build_stdin(include_reference)
        + build_seeded_variants(seed, include_reference)
    )
    rng = random.Random(seed)
    rng.shuffle(rows)
    for index, row in enumerate(rows, 1):
        row["suite_index"] = index
        row["dataset_version"] = "v1"
        row["generation_seed"] = seed
    return rows


def build_manifest(rows: list[dict[str, Any]], seed: int) -> dict[str, Any]:
    task_types = Counter(str(row["task_type"]) for row in rows)
    protocols = Counter(str(row["protocol"]) for row in rows)
    difficulties = Counter(str(row["difficulty"]) for row in rows)
    domain_tags: Counter[str] = Counter()
    transfer_tags: Counter[str] = Counter()
    families = Counter(str(row["family"]) for row in rows)
    for row in rows:
        domain_tags.update(str(tag) for tag in row["domain_tags"])
        transfer_tags.update(str(tag) for tag in row["transfer_tags"])
    return {
        "name": "internal_budget_code_eval_v1",
        "version": "v1",
        "generation_seed": seed,
        "num_samples": len(rows),
        "task_types": dict(sorted(task_types.items())),
        "protocols": dict(sorted(protocols.items())),
        "difficulties": dict(sorted(difficulties.items())),
        "families": dict(sorted(families.items())),
        "domain_tags": dict(sorted(domain_tags.items())),
        "transfer_tags": dict(sorted(transfer_tags.items())),
        "budgets": [512, 1024, 2048],
        "correctness": "deterministic execution only; no LLM judge",
        "intended_use": "internal short-budget thinking-on checkpoint trend and diagnosis",
        "overfitting_controls": [
            "do not train on this dataset",
            "do not use item-level failures as repair data",
            "generate separate same-family variants for training or remediation",
            "rotate seed-generated probes and keep a private lockbox before using for release decisions",
        ],
        "do_not_use_for_training": True,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("data/internal_budget_code_eval_v1"))
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--include-reference", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    rows = build_v1_rows(args.seed, include_reference=args.include_reference)
    dataset = args.output_dir / "samples.jsonl"
    manifest = args.output_dir / "manifest.json"
    write_jsonl(dataset, rows)
    manifest.write_text(json.dumps(build_manifest(rows, args.seed), ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({"dataset": str(dataset), "manifest": str(manifest), "num_samples": len(rows)}))


if __name__ == "__main__":
    main()
