"""Build code RL dataset from locally cached parquet files.

Equivalent to cann-recipes-train/agent_rl/qwen2_code_rl/build_dataset.py
but loads from local cache instead of calling HuggingFace API.
"""
import ast
import json
import logging
import glob
from typing import List, Dict, Any
from datasets import load_dataset

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

CACHE_DIR = glob.glob(
    "/path/to/root/.cache/huggingface/hub/datasets--PrimeIntellect--verifiable-coding-problems/snapshots/*/data"
)[0]
TRAIN_FILE = "train.parquet"
VAL_FILE_PARQUET = "validation.parquet"
VAL_FILE_JSONL = "validation.jsonl"
TEST_SPLIT_SIZE = 0.01
RANDOM_SEED = 42
TEST_CASES_THRESHOLD = 5


def change_test_list_format(old_tests_list):
    if not old_tests_list:
        return {}
    first_test = old_tests_list[0]
    new_tests = {
        "input": [test["input"] for test in old_tests_list],
        "output": [test["output"] for test in old_tests_list],
    }
    if "fn_name" in first_test:
        new_tests["fn_name"] = first_test["fn_name"]
        new_tests["type"] = "function_call"
    else:
        new_tests["fn_name"] = None
        new_tests["type"] = "stdin_stdout"
    return new_tests


def process_entry(entry):
    empty_data = {
        "prompt": [{"role": "user", "content": entry["prompt"]}],
        "solutions": [""],
        "reward_model": {"ground_truth": "", "style": "rule"},
        "data_source": entry["source"],
    }
    gold = entry.get("gold_standard_solution")
    if not (gold and gold.startswith("```python") and gold.endswith("```")):
        return empty_data

    tests_str = entry.get("verification_info")
    if not isinstance(tests_str, str):
        return empty_data
    try:
        tests = ast.literal_eval(tests_str)
    except (ValueError, SyntaxError):
        try:
            tests = json.loads(tests_str)
        except json.JSONDecodeError:
            return empty_data

    if not isinstance(tests, dict) or tests.get("language") != "python":
        return empty_data

    test_cases = tests.get("test_cases", [])
    if not (isinstance(test_cases, list) and len(test_cases) >= TEST_CASES_THRESHOLD
            and "input" in test_cases[0] and "output" in test_cases[0]):
        return empty_data

    formatted_tests = change_test_list_format(test_cases)
    return {
        "prompt": [{"role": "user", "content": entry["prompt"]}],
        "solutions": [gold],
        "reward_model": {"ground_truth": json.dumps(formatted_tests), "style": "rule"},
        "data_source": entry["source"],
    }


def main():
    parquet_pattern = f"{CACHE_DIR}/train-*.parquet"
    logger.info(f"Loading from local cache: {parquet_pattern}")
    ds = load_dataset("parquet", data_files=parquet_pattern, split="train")
    logger.info(f"Original dataset size: {len(ds)}")

    processed_ds = ds.map(process_entry, remove_columns=ds.column_names)
    logger.info(f"Processed dataset size: {len(processed_ds)}")

    filtered_ds = processed_ds.filter(lambda x: x["solutions"] != [""])
    logger.info(f"Filtered dataset size: {len(filtered_ds)}")

    split_dataset = filtered_ds.train_test_split(test_size=TEST_SPLIT_SIZE, seed=RANDOM_SEED)
    train_ds = split_dataset["train"]
    val_ds = split_dataset["test"]
    logger.info(f"Train: {len(train_ds)}, Validation: {len(val_ds)}")

    train_ds.to_parquet(TRAIN_FILE)
    val_ds.to_parquet(VAL_FILE_PARQUET)
    val_ds.to_json(VAL_FILE_JSONL, orient="records", lines=True)
    logger.info("Done!")


if __name__ == "__main__":
    main()
