#!/usr/bin/env python
"""Build POPE-style RL data: privileged reasoning-prefix exploration for hard problems.

- inject-train dead-hard: GUIDED (prompt + truncated correct-reasoning prefix, "continue & output the
  complete solution") + UNGUIDED (original) — both in train pool, so the model learns to "stitch" from
  the guided state back to solving unaided (POPE).
- held-out dead-hard: original (unguided) -> validation.parquet. verl's periodic val => held-out hard
  pass-rate IN THE TRAINING LOG = clean transfer signal, no eval pod, no leakage (never trained on).
- learnable-721: rides along in train (unguided) for stability.
Reward unchanged (verifies ORIGINAL tests). Prefix is in the PROMPT (not loss) — gradient only on the
model's continuation. STAGE controls prefix length (fade): l3=full -> l2=0.6 -> l1=0.3 -> none=0.

The prefix comes from flash-lite articulating the FREE reference solution (gen_pope_prefixes.py).
"""
from __future__ import annotations
import argparse, copy, json, re
import pandas as pd

FRAC = {"l3": 1.0, "l2": 0.6, "l1": 0.3, "none": 0.0}
GUIDE_TMPL = ("\n\n--- A correct solution approach begins below. Study this partial reasoning, continue "
              "from where it stops, and produce the COMPLETE solution (full reasoning in <think>...</think> "
              "then the final ```python code```). ---\n<think>\n{prefix}")


def truncate(text, frac):
    if frac >= 1.0: return text.strip()
    sents = re.split(r"(?<=[.!?])\s+", text.strip())
    k = max(1, int(len(sents) * frac))
    return " ".join(sents[:k])


def inject(prompt_obj, prefix_text):
    p = copy.deepcopy(prompt_obj)
    for m in reversed(p):
        if m.get("role") == "user":
            m["content"] = m["content"].rstrip() + GUIDE_TMPL.format(prefix=prefix_text.strip())
            break
    return p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prefixes", default="data/pope/deadhard_prefixes.jsonl")
    ap.add_argument("--deadhard", default="data/code_rl_deadhard/deadhard.parquet")
    ap.add_argument("--learnable", default="data/code_rl_curriculum/train.parquet")
    ap.add_argument("--level", choices=list(FRAC), required=True)
    ap.add_argument("--held-out-frac", type=float, default=0.4)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    dh = pd.read_parquet(args.deadhard).reset_index(drop=True)
    learn = pd.read_parquet(args.learnable)
    base_cols = list(learn.columns)
    pref = {}
    for l in open(args.prefixes):
        r = json.loads(l); pref[int(r["src_idx"])] = r["reasoning_prefix"]

    # deterministic split of the prefixed dead-hard into inject-train vs held-out
    idxs = sorted(pref.keys())
    n_hold = int(len(idxs) * args.held_out_frac)
    held = set(idxs[::int(1/args.held_out_frac)][:n_hold]) if args.held_out_frac > 0 else set()
    inject_idxs = [i for i in idxs if i not in held]
    frac = FRAC[args.level]

    train_rows, val_rows = [], []
    # learnable band (unguided) — stability
    for i in range(len(learn)):
        train_rows.append({c: learn.iloc[i][c] for c in base_cols})
    # inject-train dead-hard: guided + unguided
    n_guided = 0
    for i in inject_idxs:
        base = {c: dh.iloc[i][c] for c in base_cols if c in dh.columns}
        train_rows.append(copy.deepcopy(base))  # unguided original
        if frac > 0:
            g = copy.deepcopy(base)
            g["prompt"] = inject(g["prompt"], truncate(pref[i], frac))
            train_rows.append(g); n_guided += 1
    # held-out dead-hard (unguided) -> validation (transfer signal)
    for i in held:
        val_rows.append({c: dh.iloc[i][c] for c in base_cols if c in dh.columns})

    import os; os.makedirs(os.path.dirname(args.out), exist_ok=True)
    pd.DataFrame(train_rows).to_parquet(args.out)
    valp = args.out.replace("train.parquet", "validation.parquet")
    (pd.DataFrame(val_rows) if val_rows else pd.DataFrame(train_rows[:64])).to_parquet(valp)
    print(f"POPE level={args.level}: learnable={len(learn)} + inject-hard={len(inject_idxs)}(guided {n_guided}+unguided) "
          f"-> train {len(train_rows)} rows | held-out val {len(val_rows)} -> {args.out}")


if __name__ == "__main__":
    main()
