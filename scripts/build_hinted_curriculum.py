#!/usr/bin/env python
"""Build a staged hint-curriculum RL parquet for route A (scaffolding fade).

Takes the learnable band (gradient-bearing problems, unchanged) + the hinted dead-hard problems
(0/N no-gradient problems with teacher L1/L2/L3 hints), and bakes a CHOSEN hint level into the
dead-hard prompts so they become solvable at that level. Reward still verifies the ORIGINAL tests
(we only touch the prompt text, never ground_truth).

Run once per stage with --level l3 -> l2 -> l1 -> none, resuming the same RL EXP_NAME between stages
so hint strength fades L3->L2->L1->0 (reverse curriculum). The learnable band rides along every stage.

Prompt is verl-native nested [{"role":"user","content":...}] (code_rl schema), so we inject the hint
as a scaffold block appended to the user content.
"""
from __future__ import annotations
import argparse, copy
import pandas as pd

HINT_HEADER = {
    "l3": "Hint (a solution plan — use it, then write the code):",
    "l2": "Hint (key idea):",
    "l1": "Hint (topic):",
}


def inject(prompt_obj, hint_text, level):
    """Append a scaffold block to the user message content. prompt_obj is the nested list-of-dict."""
    p = copy.deepcopy(prompt_obj)
    # find last user turn
    for m in reversed(p):
        if m.get("role") == "user":
            m["content"] = m["content"].rstrip() + f"\n\n{HINT_HEADER[level]}\n{hint_text.strip()}\n"
            break
    return p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--learnable", required=True, help="learnable-band parquet (rides along unchanged)")
    ap.add_argument("--hinted-hard", required=True, help="dead-hard parquet WITH hint_l1/l2/l3 columns")
    ap.add_argument("--level", choices=["l1", "l2", "l3", "none"], required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    learn = pd.read_parquet(args.learnable)
    hard = pd.read_parquet(args.hinted_hard)
    base_cols = [c for c in learn.columns]  # keep RL schema identical to the learnable band

    rows = []
    # 1) learnable band, untouched
    for i in range(len(learn)):
        rows.append({c: learn.iloc[i][c] for c in base_cols})

    # 2) dead-hard, with chosen hint level injected into the prompt ("none" = original, no hint)
    n_inj = 0
    for i in range(len(hard)):
        r = {c: hard.iloc[i][c] for c in base_cols if c in hard.columns}
        if args.level != "none":
            hcol = f"hint_{args.level}"
            htext = hard.iloc[i].get(hcol, "")
            if isinstance(htext, str) and htext.strip() and "prompt" in r and r["prompt"] is not None:
                r["prompt"] = inject(r["prompt"], htext, args.level)
                n_inj += 1
        rows.append(r)

    out = pd.DataFrame(rows)
    import os; os.makedirs(os.path.dirname(args.out), exist_ok=True)
    out.to_parquet(args.out)
    # validation split (verl launcher expects one)
    val = out.iloc[:64].reset_index(drop=True) if len(out) >= 64 else out
    val.to_parquet(args.out.replace("train.parquet", "validation.parquet"))
    print(f"stage level={args.level}: learnable={len(learn)} + dead-hard={len(hard)} "
          f"(injected {n_inj}) -> {len(out)} rows -> {args.out} (+validation)")


if __name__ == "__main__":
    main()
