#!/usr/bin/env python3
"""Expand the POPE dead-hard pool from ALL measured pass-rate data.

Current deadhard.parquet has only 412 problems (the slice that happened to be
rolled out + curated). But we have measured pass-rate on ~2959 unique code_rl
problems across data/flywheel/**/passrate*.jsonl, of which ~2484 are dead-hard
(pass_rate==0). Every code_rl problem carries a FREE reference `solutions` field,
so we can map dead-hard src_idx -> code_rl row -> {prompt, solutions, ...} and
emit a much larger deadhard parquet. POPE prefixes for the NEW ones are then
generated cheaply by gen_pope_prefixes.py (flash-lite explaining the free solution).

Dead-hard under a weaker measuring model is still a valid POPE injection target
(prefix fades across stages; an unguided copy rides along anyway).
"""
import argparse, glob, json
import pandas as pd

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--code-rl", default="data/code_rl/train.parquet")
    ap.add_argument("--passrate-glob", default="data/flywheel/**/passrate*.jsonl")
    ap.add_argument("--existing", default="data/code_rl_deadhard/deadhard.parquet")
    ap.add_argument("--out", default="data/code_rl_deadhard/deadhard_expanded.parquet")
    ap.add_argument("--max-passrate", type=float, default=0.0,
                    help="keep problems with pass_rate <= this (0.0 = strictly dead-hard)")
    args = ap.parse_args()

    cr = pd.read_parquet(args.code_rl).reset_index(drop=True)
    n_cr = len(cr)

    # aggregate measured pass-rate per src_idx (lowest rate wins = most conservative "hard")
    rate = {}
    nfiles = 0
    for f in glob.glob(args.passrate_glob, recursive=True):
        nfiles += 1
        for line in open(f):
            try:
                d = json.loads(line)
                i = d.get("src_idx", d.get("idx", d.get("index")))
                r = d.get("pass_rate", d.get("passrate", d.get("pass")))
                if i is None or r is None:
                    continue
                i = int(i); r = float(r)
                if 0 <= i < n_cr:
                    rate[i] = min(rate.get(i, 1.0), r)
            except Exception:
                continue

    hard_idx = sorted(i for i, r in rate.items() if r <= args.max_passrate)
    # only those with a non-empty reference solution (needed for prefix gen)
    sel = cr.iloc[hard_idx].copy()
    sel["src_idx"] = hard_idx
    has_sol = sel["solutions"].notna()
    sel = sel[has_sol].reset_index(drop=True)

    print(f"passrate files: {nfiles} | measured unique: {len(rate)} | "
          f"dead-hard(<= {args.max_passrate}): {len(hard_idx)} | with solutions: {len(sel)}")

    # UNION with existing pool (existing 412 already have prefixes -> keep them).
    cols = [c for c in ("prompt", "solutions", "reward_model", "data_source", "src_idx") if c in sel.columns]
    sel = sel[cols]
    try:
        old = pd.read_parquet(args.existing)
        old_prompts = set(old["prompt"].astype(str))
        new_mask = ~sel["prompt"].astype(str).isin(old_prompts)
        print(f"existing pool: {len(old)} | overlap: {int((~new_mask).sum())} | NEW from passrate: {int(new_mask.sum())}")
        # align columns; old may lack src_idx
        for c in cols:
            if c not in old.columns:
                old[c] = pd.NA
        union = pd.concat([old[cols], sel[new_mask]], ignore_index=True)
    except Exception as e:
        print("no existing pool to union:", e)
        union = sel

    union.to_parquet(args.out, index=False)
    print(f"wrote UNION {len(union)} -> {args.out}")
    print("by source:", union["data_source"].value_counts().to_dict())

if __name__ == "__main__":
    main()
