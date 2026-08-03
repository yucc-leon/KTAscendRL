#!/usr/bin/env python3
"""cr25 decisive metric: call-based format-following rate on LCB fast subset.

Call-based problems = LCB rows with non-empty `starter_code` (LeetCode functional,
expect `class Solution`). Format-following = fraction of those whose FINAL answer
text contains `class Solution`. Reproduces the Qwen3 cold-start 7/49 = 0.1429.

Usage:
  python scripts/cr25_format_following.py \
      --run-dir eval_results/lcb_<model>_official_v6_..._<stamp> \
      --dataset data/evalscope_lcb_fast/official_v6_20250201_20250531.jsonl
"""
import argparse, json, re, glob, os, sys


def load_jsonl(p):
    return [json.loads(l) for l in open(p) if l.strip()]


def answer_text(p):
    mo = p.get("model_output") or {}
    ch = mo.get("choices") or []
    if not ch:
        t = mo.get("text")
        return t if isinstance(t, str) else ""
    c = (ch[0].get("message") or {}).get("content")
    if isinstance(c, str):
        return c
    if isinstance(c, list):
        return "\n".join(
            part.get("text", "")
            for part in c
            if isinstance(part, dict) and part.get("type") == "text"
        )
    return ""


def review_score(row):
    try:
        return float((((row.get("sample_score") or {}).get("score") or {}).get("value") or {}).get("acc"))
    except (TypeError, ValueError):
        return 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--dataset", required=True)
    a = ap.parse_args()

    ds = load_jsonl(a.dataset)
    pred_file = glob.glob(os.path.join(a.run_dir, "predictions/*/live_code_bench_*.jsonl"))
    if not pred_file:
        sys.exit(f"no prediction file under {a.run_dir}")
    preds = {json.loads(l)["index"]: json.loads(l) for l in open(pred_file[0]) if l.strip()}
    rev_file = glob.glob(os.path.join(a.run_dir, "reviews/*/live_code_bench_*.jsonl"))
    revs = {json.loads(l)["index"]: json.loads(l) for l in open(rev_file[0]) if l.strip()} if rev_file else {}

    call = [i for i, r in enumerate(ds) if (r.get("starter_code") or "").strip()]
    stdin = [i for i, r in enumerate(ds) if not (r.get("starter_code") or "").strip()]
    fmt = [i for i in call if i in preds and re.search(r"class\s+Solution", answer_text(preds[i]))]
    n_pass = sum(1 for i in revs if review_score(revs[i]) > 0)
    n = len(ds)

    print(f"run_dir: {a.run_dir}")
    print(f"total={n}  call_based={len(call)}  stdin={len(stdin)}")
    print(f"format_following (class Solution in answer) = {len(fmt)}/{len(call)} = {len(fmt)/len(call):.4f}")
    if revs:
        print(f"pass@1 = {n_pass}/{n} = {n_pass/n:.4f}")
    print(f"call_based format-passing indices: {fmt}")


if __name__ == "__main__":
    main()
