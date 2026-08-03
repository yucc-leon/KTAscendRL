#!/usr/bin/env python
"""Build the next round's frontier sampling subset from the previous round's pass-rate.

Curriculum / data-efficiency lever for the flywheel: instead of re-sampling all problems uniformly,
focus the next round on the LEARNABLE FRONTIER — problems the current model solves SOMETIMES but not
always (pass-rate in (low, high]). This skips:
  - dead-hard (pass_rate==0): sampled but never solved => yields 0 positives, pure waste (mostly skip;
    keep a small exploration fraction in case the retrained model can now crack some).
  - dead-easy (pass_rate>high): already mastered => low marginal value (mostly skip).
plus a slice of UNSEEN problems (not sampled last round) for exploration.

At ~16% solve, ~84% of uniformly-sampled problems are dead-hard => focusing the frontier can cut the
problems-sampled-per-round by a large factor while keeping (often increasing) verified-trace yield.

Emits a JSON list of src_idx (into the pool parquet) for `flywheel_sample_verify.py --include-idx-file`.

Example (after round-0):
  python scripts/flywheel_frontier_subset.py \
    --passrate data/flywheel/round0_full/passrate.jsonl \
    --pool data/decontam/code_rl_clean.parquet \
    --exclude-idx-file data/flywheel/heldout_dev_idx.json \
    --low 0.0 --high 0.6 --explore-deadhard-frac 0.15 --explore-unseen 1500 \
    --out data/flywheel/round1_frontier_idx.json
"""
from __future__ import annotations
import argparse, glob, json, os, random


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--passrate", nargs="+", required=True, help="prev-round passrate.jsonl file(s)")
    ap.add_argument("--pool", default="data/decontam/code_rl_clean.parquet")
    ap.add_argument("--exclude-idx-file", default="", help="held-out idx json to always exclude")
    ap.add_argument("--low", type=float, default=0.0, help="frontier lower bound (exclusive): drop pass<=low (dead-hard)")
    ap.add_argument("--high", type=float, default=0.6, help="frontier upper bound (inclusive): drop pass>high (dead-easy)")
    ap.add_argument("--explore-deadhard-frac", type=float, default=0.15,
                    help="fraction of dead-hard (pass==0) problems to re-try (retrained model may crack some)")
    ap.add_argument("--explore-unseen", type=int, default=1500,
                    help="number of never-sampled pool problems to add for exploration")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    random.seed(args.seed)

    # pool size (for unseen sampling)
    import pyarrow.parquet as pq
    pool_n = pq.read_table(args.pool, columns=[]).num_rows if os.path.exists(args.pool) else None

    exclude = set()
    if args.exclude_idx_file and os.path.exists(args.exclude_idx_file):
        exclude = set(json.load(open(args.exclude_idx_file)))

    # gather pass-rate per problem (last value wins if dup across files)
    pr = {}
    for pat in args.passrate:
        for fp in glob.glob(pat):
            for line in open(fp):
                try:
                    r = json.loads(line)
                except Exception:
                    continue
                pr[int(r["src_idx"])] = float(r.get("pass_rate", 0.0))

    frontier, dead_hard, dead_easy = [], [], []
    for idx, p in pr.items():
        if idx in exclude:
            continue
        if p <= args.low:
            dead_hard.append(idx)
        elif p > args.high:
            dead_easy.append(idx)
        else:
            frontier.append(idx)

    # exploration: a fraction of dead-hard + unseen pool problems
    random.shuffle(dead_hard)
    explore_dh = dead_hard[:int(len(dead_hard) * args.explore_deadhard_frac)]

    unseen = []
    if pool_n and args.explore_unseen > 0:
        seen = set(pr) | exclude
        candidates = [i for i in range(pool_n) if i not in seen]
        random.shuffle(candidates)
        unseen = candidates[:args.explore_unseen]

    include = sorted(set(frontier) | set(explore_dh) | set(unseen))
    json.dump(include, open(args.out, "w"))

    print(f"=== frontier subset (band {args.low} < pass <= {args.high}) ===")
    print(f"  prev-round sampled problems: {len(pr)}")
    print(f"  dead-hard (pass<= {args.low}): {len(dead_hard)}  -> re-try {len(explore_dh)} ({args.explore_deadhard_frac:.0%})")
    print(f"  FRONTIER (learnable):          {len(frontier)}  <- main body")
    print(f"  dead-easy (pass> {args.high}):  {len(dead_easy)}  -> skipped")
    print(f"  unseen pool problems added:    {len(unseen)}")
    print(f"  => include total: {len(include)}  -> {args.out}")
    if frontier:
        est_traces = len(include) * 0.4  # frontier yields more than the ~0.24 uniform avg
        print(f"  (rough: at higher frontier yield ~0.3-0.5 traces/problem => ~{int(est_traces)} traces)")


if __name__ == "__main__":
    main()
