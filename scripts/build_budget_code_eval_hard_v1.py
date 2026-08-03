#!/usr/bin/env python3
"""Build Budget Code Eval hard v1.

This is the capability-oriented companion to Budget Code Eval v1. It keeps
short prompts and deterministic execution scoring, but removes the easy seeded
items that made raw pass rate too sensitive to short-answer behavior.
"""

from __future__ import annotations

import argparse
import json
import random
from collections import Counter
from pathlib import Path
from typing import Any


DEFAULT_SEED = 20260707
BUDGET = {"max_input_tokens": 1400, "max_output_tokens": [512, 1024, 2048]}


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def make_sample(
    *,
    sample_id: str,
    family: str,
    domain_tags: list[str],
    transfer_tags: list[str],
    prompt: str,
    function_name: str,
    tests: list[dict[str, Any]],
    difficulty: str = "hard",
    task_type: str = "short_code_generation",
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
        "protocol": "function",
        "difficulty": difficulty,
        "budget": BUDGET,
        "prompt": prompt,
        "starter_code": starter_code,
        "scoring": {
            "method": "function_tests",
            "function_name": function_name,
            "timeout_seconds": 3.0,
            "tests": tests,
        },
        "expected_diagnostic": {"common_failures": common_failures or []},
    }
    if include_reference and reference_solution is not None:
        row["_reference_solution"] = reference_solution
    return row


def build_core_rows(include_reference: bool) -> list[dict[str, Any]]:
    specs = [
        {
            "fn": "count_subarrays_sum_k",
            "family": "prefix_state",
            "domain": ["array", "hashmap"],
            "transfer": ["state_tracking", "algorithm_selection", "boundary_conditions"],
            "prompt": (
                "Define count_subarrays_sum_k(nums, k). Return how many contiguous subarrays have sum exactly k. "
                "nums may contain negative numbers."
            ),
            "tests": [
                {"input": [[1, 1, 1], 2], "output": 2},
                {"input": [[1, -1, 1, -1, 1], 0], "output": 6},
                {"input": [[], 0], "output": 0},
            ],
            "ref": (
                "def count_subarrays_sum_k(nums, k):\n"
                "    seen = {0: 1}\n"
                "    cur = ans = 0\n"
                "    for x in nums:\n"
                "        cur += x\n"
                "        ans += seen.get(cur - k, 0)\n"
                "        seen[cur] = seen.get(cur, 0) + 1\n"
                "    return ans\n"
            ),
            "failures": ["sliding_window_with_negatives", "missing_empty_prefix"],
        },
        {
            "fn": "longest_equal_ab_span",
            "family": "prefix_state",
            "domain": ["string", "hashmap"],
            "transfer": ["state_tracking", "semantic_understanding", "boundary_conditions"],
            "prompt": (
                "Define longest_equal_ab_span(s). s contains arbitrary characters. Return the length of the longest "
                "contiguous substring containing the same number of 'a' and 'b'. Other characters do not affect the balance "
                "but are included in the substring length."
            ),
            "tests": [
                {"input": ["aXbbYaa"], "output": 6},
                {"input": ["cccc"], "output": 4},
                {"input": ["aaab"], "output": 2},
            ],
            "ref": (
                "def longest_equal_ab_span(s):\n"
                "    first = {0: -1}\n"
                "    bal = best = 0\n"
                "    for i, ch in enumerate(s):\n"
                "        if ch == 'a':\n"
                "            bal += 1\n"
                "        elif ch == 'b':\n"
                "            bal -= 1\n"
                "        if bal in first:\n"
                "            best = max(best, i - first[bal])\n"
                "        else:\n"
                "            first[bal] = i\n"
                "    return best\n"
            ),
            "failures": ["ignores_neutral_chars", "forgets_zero_prefix"],
        },
        {
            "fn": "next_greater_circular",
            "family": "monotonic_stack",
            "domain": ["array", "stack"],
            "transfer": ["algorithm_selection", "state_tracking", "implementation_precision"],
            "prompt": (
                "Define next_greater_circular(nums). For each index, return the next strictly greater value encountered "
                "when scanning to the right circularly, or -1 if none exists."
            ),
            "tests": [
                {"input": [[1, 2, 1]], "output": [2, -1, 2]},
                {"input": [[3, 3, 2]], "output": [-1, -1, 3]},
                {"input": [[]], "output": []},
            ],
            "ref": (
                "def next_greater_circular(nums):\n"
                "    n = len(nums)\n"
                "    ans = [-1] * n\n"
                "    st = []\n"
                "    for i in range(2 * n):\n"
                "        x = nums[i % n] if n else None\n"
                "        while st and nums[st[-1]] < x:\n"
                "            ans[st.pop()] = x\n"
                "        if i < n:\n"
                "            st.append(i)\n"
                "    return ans\n"
            ),
            "failures": ["non_circular_scan", "nonstrict_comparison"],
        },
        {
            "fn": "min_window_cover",
            "family": "two_pointer_state",
            "domain": ["string", "hashmap"],
            "transfer": ["algorithm_selection", "state_tracking", "multi_step_reasoning"],
            "prompt": (
                "Define min_window_cover(s, required). required is a string whose character multiplicities matter. "
                "Return the shortest substring of s covering all required characters, or '' if impossible. Break ties by "
                "the earliest start."
            ),
            "tests": [
                {"input": ["ADOBECODEBANC", "ABC"], "output": "BANC"},
                {"input": ["aaflslflsldkalskaaa", "aaa"], "output": "aaa"},
                {"input": ["abc", "dd"], "output": ""},
            ],
            "ref": (
                "from collections import Counter\n"
                "def min_window_cover(s, required):\n"
                "    need = Counter(required)\n"
                "    if not need:\n"
                "        return ''\n"
                "    missing = len(required)\n"
                "    left = 0\n"
                "    best = None\n"
                "    for right, ch in enumerate(s):\n"
                "        if need[ch] > 0:\n"
                "            missing -= 1\n"
                "        need[ch] -= 1\n"
                "        while missing == 0:\n"
                "            cand = (right - left + 1, left, right + 1)\n"
                "            if best is None or cand < best:\n"
                "                best = cand\n"
                "            out = s[left]\n"
                "            need[out] += 1\n"
                "            if need[out] > 0:\n"
                "                missing += 1\n"
                "            left += 1\n"
                "    return '' if best is None else s[best[1]:best[2]]\n"
            ),
            "failures": ["set_cover_ignores_multiplicity", "tie_break_wrong"],
        },
        {
            "fn": "topological_levels",
            "family": "graph_ordering",
            "domain": ["graph", "queue"],
            "transfer": ["algorithm_selection", "multi_step_reasoning", "boundary_conditions"],
            "prompt": (
                "Define topological_levels(n, edges). edges are directed prerequisite edges u -> v. Return a list level "
                "where level[i] is the earliest zero-based semester node i can be taken, or [] if the graph has a cycle."
            ),
            "tests": [
                {"input": [4, [[0, 1], [0, 2], [1, 3], [2, 3]]], "output": [0, 1, 1, 2]},
                {"input": [3, [[0, 1], [1, 2], [2, 1]]], "output": []},
                {"input": [2, []], "output": [0, 0]},
            ],
            "ref": (
                "from collections import deque\n"
                "def topological_levels(n, edges):\n"
                "    g = [[] for _ in range(n)]\n"
                "    indeg = [0] * n\n"
                "    for u, v in edges:\n"
                "        g[u].append(v); indeg[v] += 1\n"
                "    q = deque(i for i, d in enumerate(indeg) if d == 0)\n"
                "    level = [0] * n\n"
                "    seen = 0\n"
                "    while q:\n"
                "        u = q.popleft(); seen += 1\n"
                "        for v in g[u]:\n"
                "            level[v] = max(level[v], level[u] + 1)\n"
                "            indeg[v] -= 1\n"
                "            if indeg[v] == 0:\n"
                "                q.append(v)\n"
                "    return level if seen == n else []\n"
            ),
            "failures": ["cycle_not_detected", "longest_prereq_chain_ignored"],
        },
        {
            "fn": "shortest_path_with_one_break",
            "family": "graph_state_lift",
            "domain": ["grid", "bfs"],
            "transfer": ["algorithm_selection", "state_tracking", "multi_step_reasoning"],
            "prompt": (
                "Define shortest_path_with_one_break(grid). grid is a list of equal-length strings with '.' open and '#' "
                "wall. Return the shortest 4-neighbor path length from top-left to bottom-right when at most one wall may be "
                "entered and broken, or -1 if impossible."
            ),
            "tests": [
                {"input": [[".#.", "##.", "..."]], "output": 4},
                {"input": [[".", "#", "."]], "output": 2},
                {"input": [["##", "##"]], "output": -1},
            ],
            "ref": (
                "from collections import deque\n"
                "def shortest_path_with_one_break(grid):\n"
                "    if not grid or not grid[0]:\n"
                "        return -1\n"
                "    R, C = len(grid), len(grid[0])\n"
                "    q = deque([(0, 0, 0, 0)])\n"
                "    seen = {(0, 0, 0)}\n"
                "    while q:\n"
                "        r, c, used, d = q.popleft()\n"
                "        if r == R - 1 and c == C - 1:\n"
                "            return d\n"
                "        for dr, dc in ((1,0),(-1,0),(0,1),(0,-1)):\n"
                "            nr, nc = r + dr, c + dc\n"
                "            if 0 <= nr < R and 0 <= nc < C:\n"
                "                nu = used + (grid[nr][nc] == '#')\n"
                "                state = (nr, nc, nu)\n"
                "                if nu <= 1 and state not in seen:\n"
                "                    seen.add(state); q.append((nr, nc, nu, d + 1))\n"
                "    return -1\n"
            ),
            "failures": ["visited_without_break_state", "start_or_goal_wall"],
        },
        {
            "fn": "parse_quoted_fields",
            "family": "parser_state_machine",
            "domain": ["string", "parser"],
            "transfer": ["state_tracking", "semantic_understanding", "implementation_precision"],
            "prompt": (
                "Define parse_quoted_fields(s). Split a comma-separated line. Spaces are normal characters. A field may be "
                "wrapped in double quotes; inside quotes, two consecutive double quotes represent one literal quote. Return "
                "the list of decoded fields."
            ),
            "tests": [
                {"input": ['a,"b,c",d'], "output": ["a", "b,c", "d"]},
                {"input": ['"a""b",,c'], "output": ['a"b', "", "c"]},
                {"input": [""], "output": [""]},
            ],
            "ref": (
                "def parse_quoted_fields(s):\n"
                "    out, cur = [], []\n"
                "    i = 0\n"
                "    in_q = False\n"
                "    while i < len(s):\n"
                "        ch = s[i]\n"
                "        if in_q:\n"
                "            if ch == '\"':\n"
                "                if i + 1 < len(s) and s[i + 1] == '\"':\n"
                "                    cur.append('\"'); i += 1\n"
                "                else:\n"
                "                    in_q = False\n"
                "            else:\n"
                "                cur.append(ch)\n"
                "        else:\n"
                "            if ch == ',' :\n"
                "                out.append(''.join(cur)); cur = []\n"
                "            elif ch == '\"' and not cur:\n"
                "                in_q = True\n"
                "            else:\n"
                "                cur.append(ch)\n"
                "        i += 1\n"
                "    out.append(''.join(cur))\n"
                "    return out\n"
            ),
            "failures": ["plain_split_commas_in_quotes", "escaped_quote"],
        },
        {
            "fn": "normalize_path_tokens",
            "family": "stack_normalization",
            "domain": ["string", "stack"],
            "transfer": ["state_tracking", "boundary_conditions", "semantic_understanding"],
            "prompt": (
                "Define normalize_path_tokens(parts). parts is a list of path tokens. Ignore '' and '.', apply '..' by "
                "removing the previous normal token when possible, but keep leading '..' tokens. Return the normalized token list."
            ),
            "tests": [
                {"input": [["a", ".", "b", "..", "c"]], "output": ["a", "c"]},
                {"input": [["..", "a", "..", "..", "b"]], "output": ["..", "..", "b"]},
                {"input": [["", ".", ".."]], "output": [".."]},
            ],
            "ref": (
                "def normalize_path_tokens(parts):\n"
                "    st = []\n"
                "    for p in parts:\n"
                "        if p == '' or p == '.':\n"
                "            continue\n"
                "        if p == '..':\n"
                "            if st and st[-1] != '..':\n"
                "                st.pop()\n"
                "            else:\n"
                "                st.append(p)\n"
                "        else:\n"
                "            st.append(p)\n"
                "    return st\n"
            ),
            "failures": ["drops_leading_parent", "treats_empty_as_token"],
        },
        {
            "fn": "max_profit_two_trades",
            "family": "dynamic_programming",
            "domain": ["array", "dp"],
            "transfer": ["algorithm_selection", "state_tracking", "multi_step_reasoning"],
            "prompt": (
                "Define max_profit_two_trades(prices). Return the maximum profit from at most two buy-sell trades. "
                "You must sell before buying again. Return 0 if no profitable trade exists."
            ),
            "tests": [
                {"input": [[3, 3, 5, 0, 0, 3, 1, 4]], "output": 6},
                {"input": [[1, 2, 3, 4, 5]], "output": 4},
                {"input": [[7, 6, 4, 3, 1]], "output": 0},
            ],
            "ref": (
                "def max_profit_two_trades(prices):\n"
                "    buy1 = buy2 = float('-inf')\n"
                "    sell1 = sell2 = 0\n"
                "    for p in prices:\n"
                "        buy1 = max(buy1, -p)\n"
                "        sell1 = max(sell1, buy1 + p)\n"
                "        buy2 = max(buy2, sell1 - p)\n"
                "        sell2 = max(sell2, buy2 + p)\n"
                "    return sell2\n"
            ),
            "failures": ["single_trade_only", "overlapping_trades"],
        },
        {
            "fn": "edit_distance_one",
            "family": "case_analysis",
            "domain": ["string"],
            "transfer": ["semantic_understanding", "multi_step_reasoning", "boundary_conditions"],
            "prompt": (
                "Define edit_distance_one(a, b). Return True iff a can be changed into b using exactly one insertion, "
                "deletion, or replacement of a single character."
            ),
            "tests": [
                {"input": ["abc", "abXc"], "output": True},
                {"input": ["abc", "abc"], "output": False},
                {"input": ["abc", "axc"], "output": True},
                {"input": ["abc", "axy"], "output": False},
            ],
            "ref": (
                "def edit_distance_one(a, b):\n"
                "    if abs(len(a) - len(b)) > 1:\n"
                "        return False\n"
                "    if len(a) == len(b):\n"
                "        return sum(x != y for x, y in zip(a, b)) == 1\n"
                "    if len(a) > len(b):\n"
                "        a, b = b, a\n"
                "    i = j = diff = 0\n"
                "    while i < len(a) and j < len(b):\n"
                "        if a[i] == b[j]:\n"
                "            i += 1; j += 1\n"
                "        else:\n"
                "            diff += 1; j += 1\n"
                "            if diff > 1:\n"
                "                return False\n"
                "    return True\n"
            ),
            "failures": ["allows_zero_edits", "mixes_insert_replace_cases"],
        },
        {
            "fn": "weighted_interval_value",
            "family": "dynamic_programming",
            "domain": ["interval", "dp", "sorting"],
            "transfer": ["algorithm_selection", "multi_step_reasoning", "implementation_precision"],
            "prompt": (
                "Define weighted_interval_value(intervals). Each interval is [start, end, value] with half-open range "
                "[start, end). Return the maximum total value of non-overlapping intervals. Touching intervals are compatible."
            ),
            "tests": [
                {"input": [[[1, 3, 5], [3, 5, 6], [2, 4, 100]]], "output": 100},
                {"input": [[[1, 2, 3], [2, 3, 4], [1, 3, 6]]], "output": 7},
                {"input": [[]], "output": 0},
            ],
            "ref": (
                "from bisect import bisect_right\n"
                "def weighted_interval_value(intervals):\n"
                "    jobs = sorted(intervals, key=lambda x: x[1])\n"
                "    ends = [e for _, e, _ in jobs]\n"
                "    dp = [0]\n"
                "    for i, (s, e, v) in enumerate(jobs, 1):\n"
                "        j = bisect_right(ends, s)\n"
                "        dp.append(max(dp[-1], dp[j] + v))\n"
                "    return dp[-1]\n"
            ),
            "failures": ["touching_intervals_marked_overlap", "greedy_by_value"],
        },
        {
            "fn": "stable_top_k_words",
            "family": "sorting_tie_break",
            "domain": ["string", "hashmap", "sorting"],
            "transfer": ["semantic_understanding", "implementation_precision", "boundary_conditions"],
            "prompt": (
                "Define stable_top_k_words(words, k). Return up to k distinct words ordered by decreasing frequency; "
                "ties are broken by the word's first appearance in the input."
            ),
            "tests": [
                {"input": [["b", "a", "b", "c", "a"], 2], "output": ["b", "a"]},
                {"input": [["x", "y", "z"], 5], "output": ["x", "y", "z"]},
                {"input": [[], 3], "output": []},
            ],
            "ref": (
                "def stable_top_k_words(words, k):\n"
                "    count, first = {}, {}\n"
                "    for i, w in enumerate(words):\n"
                "        count[w] = count.get(w, 0) + 1\n"
                "        first.setdefault(w, i)\n"
                "    return sorted(count, key=lambda w: (-count[w], first[w]))[:k]\n"
            ),
            "failures": ["alphabetical_tie_break", "duplicates_returned"],
        },
    ]

    rows = []
    for i, spec in enumerate(specs, 1):
        rows.append(
            make_sample(
                sample_id=f"bce_hard_v1_core_{i:04d}",
                family=str(spec["family"]),
                domain_tags=list(spec["domain"]),
                transfer_tags=list(spec["transfer"]),
                prompt=str(spec["prompt"]),
                function_name=str(spec["fn"]),
                tests=list(spec["tests"]),
                starter_code=f"def {spec['fn']}(*args):\n    pass\n",
                common_failures=list(spec["failures"]),
                reference_solution=str(spec["ref"]),
                include_reference=include_reference,
            )
        )
    return rows


def build_seeded_hard_rows(seed: int, include_reference: bool) -> list[dict[str, Any]]:
    rng = random.Random(seed + 109)
    rows: list[dict[str, Any]] = []

    for i in range(1, 9):
        mod = rng.choice([5, 7, 9, 11])
        threshold = rng.randrange(mod)
        fn = f"longest_prefix_mod_at_least_{i:02d}"
        cases = []
        for _ in range(3):
            nums = [rng.randint(-9, 14) for _ in range(rng.randint(1, 8))]
            cur = 0
            best = 0
            for j, x in enumerate(nums, 1):
                cur += x
                if cur % mod >= threshold:
                    best = j
            cases.append({"input": [nums], "output": best})
        ref = (
            f"def {fn}(nums):\n"
            f"    mod = {mod}\n"
            f"    threshold = {threshold}\n"
            "    cur = 0\n"
            "    best = 0\n"
            "    for i, x in enumerate(nums, 1):\n"
            "        cur += x\n"
            "        if cur % mod >= threshold:\n"
            "            best = i\n"
            "    return best\n"
        )
        rows.append(
            make_sample(
                sample_id=f"bce_hard_v1_gen_prefix_{i:04d}",
                family="seeded_prefix_state",
                domain_tags=["array", "modular_arithmetic"],
                transfer_tags=["state_tracking", "boundary_conditions", "implementation_precision"],
                prompt=(
                    f"Define {fn}(nums). Scan prefixes of nums. Return the largest prefix length j such that "
                    f"sum(nums[:j]) % {mod} >= {threshold}. If no prefix qualifies, return 0. Python modulo semantics apply."
                ),
                function_name=fn,
                tests=cases,
                starter_code=f"def {fn}(nums):\n    pass\n",
                common_failures=["off_by_one_prefix", "negative_modulo"],
                reference_solution=ref,
                include_reference=include_reference,
            )
        )

    for i in range(1, 9):
        left = rng.choice(["<", "[", "{"])
        right = {"<": ">", "[": "]", "{": "}"}[left]
        fn = f"max_depth_token_{i:02d}"
        cases = []
        for s in [f"a{left}b{left}c{right}{right}", f"{left}{right}{right}", "plain"]:
            depth = best = 0
            ok = True
            for ch in s:
                if ch == left:
                    depth += 1
                    best = max(best, depth)
                elif ch == right:
                    depth -= 1
                    if depth < 0:
                        ok = False
                        break
            cases.append({"input": [s], "output": best if ok and depth == 0 else -1})
        ref = (
            f"def {fn}(s):\n"
            "    depth = best = 0\n"
            "    for ch in s:\n"
            f"        if ch == {left!r}:\n"
            "            depth += 1\n"
            "            best = max(best, depth)\n"
            f"        elif ch == {right!r}:\n"
            "            depth -= 1\n"
            "            if depth < 0:\n"
            "                return -1\n"
            "    return best if depth == 0 else -1\n"
        )
        rows.append(
            make_sample(
                sample_id=f"bce_hard_v1_gen_stack_{i:04d}",
                family="seeded_stack_state",
                domain_tags=["string", "stack"],
                transfer_tags=["state_tracking", "boundary_conditions", "semantic_understanding"],
                prompt=(
                    f"Define {fn}(s). Track only token pair {left!r}/{right!r}; ignore all other characters. "
                    "Return the maximum nesting depth if the tracked tokens are balanced, otherwise return -1."
                ),
                function_name=fn,
                tests=cases,
                starter_code=f"def {fn}(s):\n    pass\n",
                common_failures=["tracks_other_brackets", "unbalanced_suffix"],
                reference_solution=ref,
                include_reference=include_reference,
            )
        )

    return rows


def build_rows(seed: int, include_reference: bool = False) -> list[dict[str, Any]]:
    rows = build_core_rows(include_reference) + build_seeded_hard_rows(seed, include_reference)
    rng = random.Random(seed)
    rng.shuffle(rows)
    for index, row in enumerate(rows, 1):
        row["suite_index"] = index
        row["dataset_version"] = "hard_v1"
        row["generation_seed"] = seed
        row["split"] = "capability_lockbox"
    return rows


def build_manifest(rows: list[dict[str, Any]], seed: int) -> dict[str, Any]:
    task_types = Counter(str(row["task_type"]) for row in rows)
    protocols = Counter(str(row["protocol"]) for row in rows)
    difficulties = Counter(str(row["difficulty"]) for row in rows)
    families = Counter(str(row["family"]) for row in rows)
    domain_tags: Counter[str] = Counter()
    transfer_tags: Counter[str] = Counter()
    for row in rows:
        domain_tags.update(str(tag) for tag in row["domain_tags"])
        transfer_tags.update(str(tag) for tag in row["transfer_tags"])
    return {
        "name": "internal_budget_code_eval_hard_v1",
        "version": "hard_v1",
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
        "intended_use": "internal short-output capability trend and failure diagnosis",
        "relationship_to_v1": "use with Budget Code Eval v1; v1 measures budget pressure, hard_v1 measures harder capability movement",
        "overfitting_controls": [
            "do not train on this dataset",
            "do not use item-level failures as repair data",
            "keep at least one generated seed private as a lockbox",
            "use family-level failures to generate separate remediation data, not copied prompts",
        ],
        "do_not_use_for_training": True,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("data/internal_budget_code_eval_hard_v1"))
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--include-reference", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    rows = build_rows(args.seed, include_reference=args.include_reference)
    dataset = args.output_dir / "samples.jsonl"
    manifest = args.output_dir / "manifest.json"
    write_jsonl(dataset, rows)
    manifest.write_text(json.dumps(build_manifest(rows, args.seed), ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({"dataset": str(dataset), "manifest": str(manifest), "num_samples": len(rows)}))


if __name__ == "__main__":
    main()
