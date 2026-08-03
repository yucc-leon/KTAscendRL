#!/usr/bin/env python
"""Convert Augmentation-B output (augB_full.jsonl: differential-verified variant problems +
auto-built tests) into the same flat parquet schema as the seed pool, so Augmentation A
(scripts/augment_multiapproach.py) can run skill-scaffold multi-approach traces on them.

Each B record has: variant_problem, solution, oracle, generator, tests[{input,output}], seed_idx.
We emit prompt_str (variant wrapped in the same stdin template) + ground_truth (json of the
diff-verified tests). difficulty is inherited from the seed problem (a twist keeps rough level).
"""
import argparse, json
import pandas as pd

PROMPT_TMPL = ("Solve the following coding problem using the programming language python:\n\n"
               "{q}\n\nThe input will be stdin and you should print your solution to stdout\n\n"
               "Now solve the problem and return the code.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variants", default="data/lcb_v13_distill/augB_full.jsonl")
    ap.add_argument("--seed-parquet", default="data/lcb_v13_distill/train.parquet")
    ap.add_argument("--out", default="data/lcb_v13_distill/variants_train.parquet")
    ap.add_argument("--min-tests", type=int, default=3)
    args = ap.parse_args()

    seed_df = pd.read_parquet(args.seed_parquet)
    seed_diff = {i: seed_df.iloc[i].get("difficulty", "") for i in range(len(seed_df))}

    rows = []
    for l in open(args.variants):
        l = l.strip()
        if not l:
            continue
        r = json.loads(l)
        tests = r.get("tests") or []
        tests = [t for t in tests if t.get("input") is not None and t.get("output") is not None]
        if len(tests) < args.min_tests:
            continue
        gt = {"input": [t["input"] for t in tests], "output": [t["output"] for t in tests]}
        si = r.get("seed_idx")
        rows.append({
            "prompt_str": PROMPT_TMPL.format(q=r["variant_problem"].strip()),
            "ground_truth": json.dumps(gt),
            "data_source": "lcb_v13_variant",
            "difficulty": seed_diff.get(si, ""),
            "qid": f"var_seed{si}",
            "release": "augB",
        })
    import os
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    df = pd.DataFrame(rows)
    df.to_parquet(args.out)
    from collections import Counter
    print(f"wrote {len(df)} variant problems -> {args.out}")
    print("difficulty:", dict(Counter(r["difficulty"] for r in rows)))
    if rows:
        print("avg #tests/problem:",
              round(sum(len(json.loads(r['ground_truth'])['input']) for r in rows) / len(rows), 1))


if __name__ == "__main__":
    main()
