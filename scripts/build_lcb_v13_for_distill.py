#!/usr/bin/env python
"""Convert LCB v1-v3 (test/test2/test3, stdin problems) -> code_rl-format parquet so the
existing distill + sandbox-verify pipeline works unchanged. Old problems (<=2024-08), disjoint
from v6 (2025.02-05) -> no contamination. Goal: distill strong-teacher reasoning to learn
transferable problem-solving skills.
"""
import json, base64, zlib, pickle, argparse
import pandas as pd

FILES = ["test.jsonl", "test2.jsonl", "test3.jsonl"]
PROMPT_TMPL = ("Solve the following coding problem using the programming language python:\n\n"
               "{q}\n\nThe input will be stdin and you should print your solution to stdout\n\n"
               "Now solve the problem and return the code.")


def load_tests(d):
    pub = d["public_test_cases"]
    pub = json.loads(pub) if isinstance(pub, str) else pub
    tests = list(pub)
    priv = d.get("private_test_cases")
    if priv:
        try:
            dec = pickle.loads(zlib.decompress(base64.b64decode(priv)))
            if isinstance(dec, str):
                dec = json.loads(dec)
            tests += list(dec)
        except Exception:
            pass
    return tests


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="data/livecodebench/code_generation_lite")
    ap.add_argument("--out", default="data/lcb_v13_distill/train.parquet")
    ap.add_argument("--difficulties", default="easy,medium,hard")
    args = ap.parse_args()
    diffs = set(args.difficulties.split(","))

    rows = []
    for fn in FILES:
        for l in open(f"{args.root}/{fn}"):
            d = json.loads(l)
            if d.get("difficulty") not in diffs:
                continue
            tests = load_tests(d)
            tests = [t for t in tests if t.get("testtype") == "stdin" and t.get("input") is not None]
            # cap per-problem test count + skip huge cases (keep parquet column < 2GB, keep verify fast)
            tests = [t for t in tests if len(str(t.get("input", ""))) <= 8000 and len(str(t.get("output", ""))) <= 8000]
            tests = tests[:12]
            if not tests:
                continue
            gt = {"input": [t["input"] for t in tests], "output": [t["output"] for t in tests]}
            rows.append({
                "prompt_str": PROMPT_TMPL.format(q=d["question_content"]),  # flat: avoids pyarrow nested read bug
                "ground_truth": json.dumps(gt),
                "data_source": "lcb_v13",
                "difficulty": d.get("difficulty") or "",
                "qid": d.get("question_id") or "",
                "release": fn,
            })
    import os
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    df = pd.DataFrame(rows)
    df.to_parquet(args.out)
    from collections import Counter
    print(f"wrote {len(df)} stdin problems -> {args.out}")
    print("difficulty:", dict(Counter(r["difficulty"] for r in rows)))
    print("avg #tests/problem:", round(sum(len(json.loads(r['ground_truth'])['input']) for r in rows)/max(1,len(rows)),1))


if __name__ == "__main__":
    main()
