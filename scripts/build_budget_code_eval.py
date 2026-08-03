#!/usr/bin/env python3
"""Build a small budget-aware internal code evaluation dataset.

The dataset is intentionally not an LCB mirror. It uses short, executable probes
with structured metadata so checkpoints can be compared under tight output
budgets and diagnosed by skill bucket.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


SAMPLES: list[dict[str, Any]] = [
    {
        "id": "bce_v0_fn_0001",
        "task_type": "function_completion",
        "family": "prefix_sum",
        "domain_tags": ["array", "prefix_sum"],
        "transfer_tags": ["semantic_understanding", "boundary_conditions", "implementation_precision"],
        "protocol": "function",
        "difficulty": "easy",
        "budget": {"max_input_tokens": 900, "max_output_tokens": [512, 1024, 2048]},
        "prompt": (
            "Define a Python function range_sum(nums, queries). nums is a list of integers. "
            "queries is a list of [l, r] inclusive zero-based ranges. Return a list where each "
            "element is the sum of nums[l:r+1]. Empty nums is allowed only with empty queries."
        ),
        "starter_code": "def range_sum(nums, queries):\n    pass\n",
        "scoring": {
            "method": "function_tests",
            "function_name": "range_sum",
            "timeout_seconds": 2.0,
            "tests": [
                {"input": [[1, 2, 3, 4], [[0, 1], [1, 3], [2, 2]]], "output": [3, 9, 3]},
                {"input": [[-2, 5, -1], [[0, 2], [0, 0], [1, 1]]], "output": [2, -2, 5]},
                {"input": [[], []], "output": []},
            ],
        },
        "expected_diagnostic": {"common_failures": ["exclusive_range", "empty_input"]},
    },
    {
        "id": "bce_v0_fn_0002",
        "task_type": "function_completion",
        "family": "string_parsing",
        "domain_tags": ["string", "simulation"],
        "transfer_tags": ["semantic_understanding", "state_tracking", "implementation_precision"],
        "protocol": "function",
        "difficulty": "easy",
        "budget": {"max_input_tokens": 900, "max_output_tokens": [512, 1024, 2048]},
        "prompt": (
            "Define a Python function compress_runs(s). Return a run-length encoding string where "
            "each maximal run is encoded as the character followed by the run length. For example, "
            "'aaabbc' becomes 'a3b2c1'. The input may be empty."
        ),
        "starter_code": "def compress_runs(s):\n    pass\n",
        "scoring": {
            "method": "function_tests",
            "function_name": "compress_runs",
            "timeout_seconds": 2.0,
            "tests": [
                {"input": ["aaabbc"], "output": "a3b2c1"},
                {"input": [""], "output": ""},
                {"input": ["z"], "output": "z1"},
                {"input": ["aabccccaaa"], "output": "a2b1c4a3"},
            ],
        },
        "expected_diagnostic": {"common_failures": ["last_run_missing", "empty_string"]},
    },
    {
        "id": "bce_v0_fn_0003",
        "task_type": "function_completion",
        "family": "graph_reachability",
        "domain_tags": ["graph", "bfs"],
        "transfer_tags": ["algorithm_selection", "multi_step_reasoning", "boundary_conditions"],
        "protocol": "function",
        "difficulty": "medium",
        "budget": {"max_input_tokens": 1100, "max_output_tokens": [512, 1024, 2048]},
        "prompt": (
            "Define a Python function reachable_count(n, edges, start). Nodes are 0..n-1 and edges "
            "are undirected pairs [u, v]. Return how many distinct nodes are reachable from start, "
            "including start. There may be duplicate edges and self loops."
        ),
        "starter_code": "def reachable_count(n, edges, start):\n    pass\n",
        "scoring": {
            "method": "function_tests",
            "function_name": "reachable_count",
            "timeout_seconds": 2.0,
            "tests": [
                {"input": [5, [[0, 1], [1, 2], [3, 4]], 0], "output": 3},
                {"input": [4, [[0, 0], [0, 1], [1, 0], [2, 3]], 1], "output": 2},
                {"input": [1, [], 0], "output": 1},
            ],
        },
        "expected_diagnostic": {"common_failures": ["directed_edge_assumption", "visited_missing"]},
    },
    {
        "id": "bce_v0_fn_0004",
        "task_type": "function_completion",
        "family": "binary_search",
        "domain_tags": ["array", "binary_search"],
        "transfer_tags": ["algorithm_selection", "boundary_conditions", "implementation_precision"],
        "protocol": "function",
        "difficulty": "medium",
        "budget": {"max_input_tokens": 1000, "max_output_tokens": [512, 1024, 2048]},
        "prompt": (
            "Define first_ge(nums, target). nums is sorted in nondecreasing order. Return the first "
            "index i such that nums[i] >= target, or len(nums) if no such index exists."
        ),
        "starter_code": "def first_ge(nums, target):\n    pass\n",
        "scoring": {
            "method": "function_tests",
            "function_name": "first_ge",
            "timeout_seconds": 2.0,
            "tests": [
                {"input": [[1, 2, 2, 4], 2], "output": 1},
                {"input": [[1, 3, 5], 4], "output": 2},
                {"input": [[1, 3, 5], 9], "output": 3},
                {"input": [[], 7], "output": 0},
            ],
        },
        "expected_diagnostic": {"common_failures": ["off_by_one", "duplicate_handling"]},
    },
    {
        "id": "bce_v0_fn_0005",
        "task_type": "short_code_generation",
        "family": "interval_merge",
        "domain_tags": ["sorting", "interval"],
        "transfer_tags": ["algorithm_selection", "multi_step_reasoning", "implementation_precision"],
        "protocol": "function",
        "difficulty": "medium",
        "budget": {"max_input_tokens": 1100, "max_output_tokens": [512, 1024, 2048]},
        "prompt": (
            "Write Python code defining merge_closed_intervals(intervals). intervals is a list of "
            "[start, end] closed intervals. Merge overlapping or touching intervals and return them "
            "sorted by start. Do not mutate the input list."
        ),
        "starter_code": "",
        "scoring": {
            "method": "function_tests",
            "function_name": "merge_closed_intervals",
            "timeout_seconds": 2.0,
            "tests": [
                {"input": [[[1, 3], [2, 5], [8, 9], [6, 7]]], "output": [[1, 5], [6, 7], [8, 9]]},
                {"input": [[[1, 2], [3, 4], [2, 3]]], "output": [[1, 4]]},
                {"input": [[]], "output": []},
            ],
        },
        "expected_diagnostic": {"common_failures": ["touching_not_merged", "input_mutation"]},
    },
    {
        "id": "bce_v0_fn_0006",
        "task_type": "short_code_generation",
        "family": "grid_simulation",
        "domain_tags": ["grid", "simulation"],
        "transfer_tags": ["semantic_understanding", "state_tracking", "boundary_conditions"],
        "protocol": "function",
        "difficulty": "medium",
        "budget": {"max_input_tokens": 1200, "max_output_tokens": [512, 1024, 2048]},
        "prompt": (
            "Write Python code defining count_islands(grid). grid is a list of equal-length strings "
            "containing '1' for land and '0' for water. Return the number of 4-direction connected "
            "land components. The grid may be empty."
        ),
        "starter_code": "",
        "scoring": {
            "method": "function_tests",
            "function_name": "count_islands",
            "timeout_seconds": 2.0,
            "tests": [
                {"input": [["110", "010", "001"]], "output": 2},
                {"input": [["111", "101", "111"]], "output": 1},
                {"input": [[]], "output": 0},
                {"input": [["0", "0"]], "output": 0},
            ],
        },
        "expected_diagnostic": {"common_failures": ["diagonal_connectivity", "empty_grid"]},
    },
    {
        "id": "bce_v0_fn_0007",
        "task_type": "short_code_generation",
        "family": "dynamic_programming",
        "domain_tags": ["dp", "array"],
        "transfer_tags": ["algorithm_selection", "multi_step_reasoning", "boundary_conditions"],
        "protocol": "function",
        "difficulty": "medium",
        "budget": {"max_input_tokens": 1200, "max_output_tokens": [512, 1024, 2048]},
        "prompt": (
            "Write Python code defining min_cost_climb(cost). You may start at step 0 or step 1. "
            "Each move climbs one or two steps, paying the cost of each step you land on before the "
            "top. Return the minimum cost to reach just beyond the last step."
        ),
        "starter_code": "",
        "scoring": {
            "method": "function_tests",
            "function_name": "min_cost_climb",
            "timeout_seconds": 2.0,
            "tests": [
                {"input": [[10, 15, 20]], "output": 15},
                {"input": [[1, 100, 1, 1, 1, 100, 1, 1, 100, 1]], "output": 6},
                {"input": [[5]], "output": 0},
                {"input": [[],], "output": 0},
            ],
        },
        "expected_diagnostic": {"common_failures": ["wrong_base_case", "paying_top_cost"]},
    },
    {
        "id": "bce_v0_fix_0008",
        "task_type": "bug_fix",
        "family": "boundary_conditions",
        "domain_tags": ["array", "prefix_sum"],
        "transfer_tags": ["debugging", "boundary_conditions", "implementation_precision"],
        "protocol": "function",
        "difficulty": "easy",
        "budget": {"max_input_tokens": 1300, "max_output_tokens": [512, 1024, 2048]},
        "prompt": (
            "The following function should return the maximum sum over all contiguous subarrays, "
            "but it fails for all-negative inputs. Return corrected Python code defining max_subarray.\n\n"
            "def max_subarray(nums):\n"
            "    best = 0\n"
            "    cur = 0\n"
            "    for x in nums:\n"
            "        cur = max(0, cur + x)\n"
            "        best = max(best, cur)\n"
            "    return best\n"
        ),
        "starter_code": "",
        "scoring": {
            "method": "function_tests",
            "function_name": "max_subarray",
            "timeout_seconds": 2.0,
            "tests": [
                {"input": [[-5, -2, -7]], "output": -2},
                {"input": [[-2, 1, -3, 4, -1, 2, 1, -5, 4]], "output": 6},
                {"input": [[3]], "output": 3},
            ],
        },
        "expected_diagnostic": {"common_failures": ["all_negative_case", "empty_subarray_allowed"]},
    },
    {
        "id": "bce_v0_fix_0009",
        "task_type": "bug_fix",
        "family": "deduplication",
        "domain_tags": ["hashing", "array"],
        "transfer_tags": ["debugging", "semantic_understanding", "implementation_precision"],
        "protocol": "function",
        "difficulty": "easy",
        "budget": {"max_input_tokens": 1300, "max_output_tokens": [512, 1024, 2048]},
        "prompt": (
            "The function should return True if nums contains two equal values whose indices differ "
            "by at most k. The code below forgets to update positions correctly. Return corrected "
            "Python code defining nearby_duplicate.\n\n"
            "def nearby_duplicate(nums, k):\n"
            "    seen = set()\n"
            "    for x in nums:\n"
            "        if x in seen:\n"
            "            return True\n"
            "        seen.add(x)\n"
            "    return False\n"
        ),
        "starter_code": "",
        "scoring": {
            "method": "function_tests",
            "function_name": "nearby_duplicate",
            "timeout_seconds": 2.0,
            "tests": [
                {"input": [[1, 2, 3, 1], 3], "output": True},
                {"input": [[1, 2, 3, 1], 2], "output": False},
                {"input": [[1, 0, 1, 1], 1], "output": True},
            ],
        },
        "expected_diagnostic": {"common_failures": ["distance_constraint_ignored", "stale_index"]},
    },
    {
        "id": "bce_v0_fix_0010",
        "task_type": "bug_fix",
        "family": "graph_reachability",
        "domain_tags": ["graph", "dfs"],
        "transfer_tags": ["debugging", "state_tracking", "boundary_conditions"],
        "protocol": "function",
        "difficulty": "medium",
        "budget": {"max_input_tokens": 1400, "max_output_tokens": [512, 1024, 2048]},
        "prompt": (
            "The function should detect whether a directed graph has a cycle. It currently marks a "
            "node as done too early and misses back edges. Return corrected Python code defining "
            "has_directed_cycle.\n\n"
            "def has_directed_cycle(n, edges):\n"
            "    g = [[] for _ in range(n)]\n"
            "    for u, v in edges:\n"
            "        g[u].append(v)\n"
            "    seen = set()\n"
            "    def dfs(u):\n"
            "        if u in seen:\n"
            "            return False\n"
            "        seen.add(u)\n"
            "        for v in g[u]:\n"
            "            if dfs(v):\n"
            "                return True\n"
            "        return False\n"
            "    return any(dfs(i) for i in range(n))\n"
        ),
        "starter_code": "",
        "scoring": {
            "method": "function_tests",
            "function_name": "has_directed_cycle",
            "timeout_seconds": 2.0,
            "tests": [
                {"input": [3, [[0, 1], [1, 2], [2, 0]]], "output": True},
                {"input": [4, [[0, 1], [1, 2], [2, 3]]], "output": False},
                {"input": [2, [[0, 0]]], "output": True},
            ],
        },
        "expected_diagnostic": {"common_failures": ["no_recursion_stack", "self_loop"]},
    },
    {
        "id": "bce_v0_io_0011",
        "task_type": "short_code_generation",
        "family": "stdin_protocol",
        "domain_tags": ["math", "io"],
        "transfer_tags": ["protocol_following", "implementation_precision"],
        "protocol": "stdin",
        "difficulty": "easy",
        "budget": {"max_input_tokens": 900, "max_output_tokens": [512, 1024, 2048]},
        "prompt": (
            "Write a complete Python program. Input: an integer n, then a line with n integers. "
            "Output the sum of the squares of the even integers. Print exactly one integer."
        ),
        "starter_code": "",
        "scoring": {
            "method": "stdin_tests",
            "timeout_seconds": 2.0,
            "tests": [
                {"stdin": "5\n1 2 3 4 5\n", "stdout": "20\n"},
                {"stdin": "3\n-2 -3 6\n", "stdout": "40\n"},
                {"stdin": "0\n\n", "stdout": "0\n"},
            ],
        },
        "expected_diagnostic": {"common_failures": ["format_error", "negative_even"]},
    },
    {
        "id": "bce_v0_io_0012",
        "task_type": "short_code_generation",
        "family": "stdin_protocol",
        "domain_tags": ["string", "io"],
        "transfer_tags": ["protocol_following", "semantic_understanding", "boundary_conditions"],
        "protocol": "stdin",
        "difficulty": "easy",
        "budget": {"max_input_tokens": 900, "max_output_tokens": [512, 1024, 2048]},
        "prompt": (
            "Write a complete Python program. Input is one line s. Output YES if s is a palindrome "
            "after ignoring spaces and case, otherwise NO."
        ),
        "starter_code": "",
        "scoring": {
            "method": "stdin_tests",
            "timeout_seconds": 2.0,
            "tests": [
                {"stdin": "Never odd or even\n", "stdout": "YES\n"},
                {"stdin": "abc d\n", "stdout": "NO\n"},
                {"stdin": "A\n", "stdout": "YES\n"},
            ],
        },
        "expected_diagnostic": {"common_failures": ["case_sensitive", "space_handling"]},
    },
]


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def build_manifest(rows: list[dict[str, Any]]) -> dict[str, Any]:
    task_types: dict[str, int] = {}
    protocols: dict[str, int] = {}
    domain_tags: dict[str, int] = {}
    transfer_tags: dict[str, int] = {}
    for row in rows:
        task_types[row["task_type"]] = task_types.get(row["task_type"], 0) + 1
        protocols[row["protocol"]] = protocols.get(row["protocol"], 0) + 1
        for tag in row["domain_tags"]:
            domain_tags[tag] = domain_tags.get(tag, 0) + 1
        for tag in row["transfer_tags"]:
            transfer_tags[tag] = transfer_tags.get(tag, 0) + 1
    return {
        "name": "internal_budget_code_eval_v0",
        "num_samples": len(rows),
        "task_types": dict(sorted(task_types.items())),
        "protocols": dict(sorted(protocols.items())),
        "domain_tags": dict(sorted(domain_tags.items())),
        "transfer_tags": dict(sorted(transfer_tags.items())),
        "correctness": "deterministic execution only; no LLM judge",
        "intended_use": "internal short-budget checkpoint trend and diagnosis",
        "do_not_use_for_training": True,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("data/internal_budget_code_eval_v0"))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    dataset = args.output_dir / "samples.jsonl"
    manifest = args.output_dir / "manifest.json"
    write_jsonl(dataset, SAMPLES)
    manifest.write_text(json.dumps(build_manifest(SAMPLES), ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({"dataset": str(dataset), "manifest": str(manifest), "num_samples": len(SAMPLES)}))


if __name__ == "__main__":
    main()
