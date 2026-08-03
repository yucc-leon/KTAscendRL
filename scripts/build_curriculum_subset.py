#!/usr/bin/env python
"""Density/difficulty curriculum filter for code RL (framework-agnostic, data-side).

Mine the RL rollout_logs (per-sample passed/total) -> per-problem pass-rate under the CURRENT model ->
keep only the LEARNABLE band (mixed pass, gradient-bearing); drop 0/N (dead-hard) and N/N (dead-easy).
Output a curriculum-filtered code_rl parquet for the next RL round (concentrates effective signal).

Why: mined logs show ~65% of rollout problems are dead-zone (zero-variance -> zero GRPO gradient).
"""
from __future__ import annotations
import argparse, glob, json, hashlib
from collections import defaultdict
import pandas as pd


def norm(s: str) -> str:
    return s.replace("user\n", "", 1).strip()[:200]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--parquet", default="data/code_rl/train.parquet")
    ap.add_argument("--rollout-dir", default="checkpoints/cr8b-rl-l4hl2000-0612/rollout_logs")
    ap.add_argument("--out", default="data/code_rl_curriculum/train.parquet")
    ap.add_argument("--min-steps-from", type=int, default=0, help="only mine rollout files with step>=this")
    ap.add_argument("--low", type=float, default=0.0, help="drop problems with pass-rate <= low (dead-hard)")
    ap.add_argument("--high", type=float, default=1.0, help="drop problems with pass-rate >= high (dead-easy)")
    ap.add_argument("--include-hard-frac", type=float, default=0.0,
                    help="also keep this fraction of dead-hard (0/N) problems as progressive curriculum")
    ap.add_argument("--emit-dead-hard", default="",
                    help="if set, also write the dead-hard(0/N) problems to this parquet (for hint scaffolding)")
    args = ap.parse_args()

    df = pd.read_parquet(args.parquet)
    pmap = {norm(df.iloc[i]["prompt"][0]["content"]): i for i in range(len(df))}

    files = sorted(glob.glob(f"{args.rollout_dir}/*.jsonl"),
                   key=lambda f: int(f.split("/")[-1].split(".")[0]))
    files = [f for f in files if int(f.split("/")[-1].split(".")[0]) >= args.min_steps_from]
    passes = defaultdict(lambda: [0, 0])  # parquet_idx -> [n_pass, n_total]
    unmatched = 0
    for f in files:
        for l in open(f):
            try:
                d = json.loads(l)
            except Exception:
                continue
            idx = pmap.get(norm(d["input"]))
            if idx is None:
                unmatched += 1; continue
            ap_ = (d.get("reason") == "all_passed") or (
                int(d.get("passed", 0) or 0) > 0 and int(d.get("passed", 0)) == int(d.get("total", 0) or 0))
            passes[idx][0] += int(ap_); passes[idx][1] += 1

    learnable, dead_hard, dead_easy = [], [], []
    for idx, (p, n) in passes.items():
        if n < 2:
            continue
        r = p / n
        if r <= args.low:
            dead_hard.append(idx)
        elif r >= args.high:
            dead_easy.append(idx)
        else:
            learnable.append(idx)

    keep = set(learnable)
    if args.include_hard_frac > 0 and dead_hard:
        import random; random.seed(0); random.shuffle(dead_hard)
        keep |= set(dead_hard[: int(len(dead_hard) * args.include_hard_frac)])

    print(f"mined {len(files)} rollout files | problems covered: {len(passes)} | unmatched samples: {unmatched}")
    print(f"  learnable (mixed): {len(learnable)} | dead-hard(0): {len(dead_hard)} | dead-easy(N): {len(dead_easy)}")
    print(f"  KEEP for curriculum RL: {len(keep)}")

    out_df = df.iloc[sorted(keep)].reset_index(drop=True)
    import os; os.makedirs(os.path.dirname(args.out), exist_ok=True)
    out_df.to_parquet(args.out)
    # also write a validation split (reuse a slice) so the RL launcher finds val
    val = df.iloc[sorted(keep)[:64]].reset_index(drop=True) if len(keep) >= 64 else out_df
    val.to_parquet(args.out.replace("train.parquet", "validation.parquet"))
    print(f"wrote {len(out_df)} -> {args.out} (+ validation.parquet)")

    # optionally dump the dead-hard (0/N) set — the no-gradient problems that need hint scaffolding
    if args.emit_dead_hard and dead_hard:
        dh = df.iloc[sorted(set(dead_hard))].reset_index(drop=True)
        dh.to_parquet(args.emit_dead_hard)
        print(f"wrote {len(dh)} dead-hard(0/N) problems -> {args.emit_dead_hard}")


if __name__ == "__main__":
    main()
