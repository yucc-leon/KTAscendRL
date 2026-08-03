"""
准备评测数据集，转成 verl parquet 格式。

用法：
    python prepare_eval_data.py --task math --output_dir /path/to/data/eval
    python prepare_eval_data.py --task code --output_dir /path/to/data/eval
    python prepare_eval_data.py --task all --output_dir /path/to/data/eval

输出：
    math_val.parquet   - MATH500 + AIME2024 (590 题，用于训练中 val)
    math_full.parquet  - MATH-lighteval test 全集 (5000 题，用于训练后评测)
"""
import argparse
import json
import os

import datasets


INSTRUCTION = "Let's think step by step and output the final answer within \\boxed{}."


def extract_solution_boxed(solution_str):
    """从 MATH 格式的 solution 中提取 \\boxed{} 内的答案"""
    # 找最后一个 \boxed{}
    idx = solution_str.rfind("\\boxed{")
    if idx < 0:
        return solution_str
    i = idx + len("\\boxed{")
    depth = 1
    while i < len(solution_str) and depth > 0:
        if solution_str[i] == "{":
            depth += 1
        elif solution_str[i] == "}":
            depth -= 1
        i += 1
    return solution_str[idx + len("\\boxed{"): i - 1]


def build_math_val(output_dir):
    """MATH500 + AIME2024 → math_val.parquet (轻量，训练中用)"""
    print("Loading MATH500...")
    math500 = datasets.load_dataset("HuggingFaceH4/MATH-500", split="test")

    print("Loading AIME2024...")
    aime = datasets.load_dataset("AI-MO/aimo-validation-aime", split="train")

    rows = []

    for idx, ex in enumerate(math500):
        question = ex["problem"] + " " + INSTRUCTION
        solution = ex.get("answer", extract_solution_boxed(ex.get("solution", "")))
        rows.append({
            "data_source": "MATH-500",
            "prompt": [{"role": "user", "content": question}],
            "ability": "math",
            "reward_model": {"style": "rule", "ground_truth": str(solution)},
            "extra_info": {"split": "test", "index": idx, "benchmark": "MATH500"},
        })

    for idx, ex in enumerate(aime):
        question = ex["problem"] + " " + INSTRUCTION
        solution = str(ex.get("answer", ""))
        rows.append({
            "data_source": "AIME2024",
            "prompt": [{"role": "user", "content": question}],
            "ability": "math",
            "reward_model": {"style": "rule", "ground_truth": solution},
            "extra_info": {"split": "test", "index": idx + 500, "benchmark": "AIME2024"},
        })

    ds = datasets.Dataset.from_list(rows)
    out_path = os.path.join(output_dir, "math_val.parquet")
    ds.to_parquet(out_path)
    print(f"Saved {len(ds)} examples to {out_path}")
    print(f"  MATH500: {len(math500)}, AIME2024: {len(aime)}")
    return out_path


def build_math_full(output_dir):
    """MATH-lighteval test 全集 → math_full.parquet (训练后完整评测)"""
    print("Loading MATH-lighteval full test set...")
    ds = datasets.load_dataset("DigitalLearningGmbH/MATH-lighteval", split="test")

    def process(ex, idx):
        question = ex["problem"] + " " + INSTRUCTION
        solution = extract_solution_boxed(ex.get("solution", ""))
        return {
            "data_source": "MATH-lighteval",
            "prompt": [{"role": "user", "content": question}],
            "ability": "math",
            "reward_model": {"style": "rule", "ground_truth": solution},
            "extra_info": {"split": "test", "index": idx, "benchmark": "MATH-lighteval"},
        }

    processed = ds.map(process, with_indices=True, remove_columns=ds.column_names)
    out_path = os.path.join(output_dir, "math_full.parquet")
    processed.to_parquet(out_path)
    print(f"Saved {len(processed)} examples to {out_path}")
    return out_path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", choices=["math", "code", "all"], default="all")
    parser.add_argument("--output_dir", default=None)
    args = parser.parse_args()

    output_dir = args.output_dir or os.path.expanduser("~/data/eval")
    os.makedirs(output_dir, exist_ok=True)

    if args.task in ("math", "all"):
        build_math_val(output_dir)
        build_math_full(output_dir)

    if args.task in ("code", "all"):
        # Code RL 的 val 数据暂时用训练集 split，
        # 完整评测（LiveCodeBench/EvalPlus）通过 ScaleBox 内置 benchmark 跑
        print("Code eval: use ScaleBox built-in benchmarks (LiveCodeBench, HumanEval, MBPP)")
        print("  No separate parquet needed — ScaleBox handles data + execution + scoring")

    print("\nDone!")


if __name__ == "__main__":
    main()
