#!/usr/bin/env python3
"""cr25 correction-experiment decontam: overlap of a protocol-B (class/LeetCode)
corrective corpus vs LCB v5/v6 eval. Reuses decontam_audit MinHash.

LCB call-based eval is LeetCode-sourced; any class-format corrective data is also
LeetCode-flavored => real contamination risk. Measure it before using the data.

Run (verl-rl-train env):
  python scripts/cr25_decontam_classdata.py --pool data/kodcode_coder1_refined/train.parquet
"""
import argparse, json, os, sys, zlib
import numpy as np, pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from decontam_audit import norm_text, norm_title, shingles, MinHasher, jaccard_matrix  # noqa

EVAL = {
    "v5": "data/evalscope_lcb_local/official_v5_20240801_20250131.jsonl",
    "v6": "data/evalscope_lcb_local/official_v6_20250201_20250531.jsonl",
}


def load_eval():
    rows = []
    for ver, p in EVAL.items():
        for l in open(p):
            if not l.strip():
                continue
            r = json.loads(l)
            nt = norm_text(r.get("question_content", ""))
            rows.append({
                "ver": ver, "qid": r.get("question_id", ""),
                "title": r.get("question_title", ""),
                "call_based": bool((r.get("starter_code") or "").strip()),
                "norm": nt, "hash": zlib.crc32(nt.encode()), "sh": shingles(nt),
            })
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pool", required=True)
    ap.add_argument("--near", type=float, default=0.7)
    ap.add_argument("--num-perm", type=int, default=128)
    ap.add_argument("--limit", type=int, default=0, help="cap pool rows (0=all)")
    a = ap.parse_args()

    ev = load_eval()
    mh = MinHasher(num_perm=a.num_perm, seed=0)
    ev_sig = np.stack([mh.signature(e["sh"]) for e in ev])
    ev_hash = {e["hash"] for e in ev}
    ev_titles = {norm_title(e["title"]) for e in ev if e["title"]}

    df = pd.read_parquet(a.pool)
    if a.limit:
        df = df.head(a.limit)
    n = len(df)
    pool_sig = np.empty((n, a.num_perm), dtype=np.uint64)
    pool_norm = []
    exact = 0
    title_hit = 0
    for i, r in enumerate(df.itertuples(index=False)):
        content = r.prompt[0]["content"]
        nt = norm_text(content)
        pool_norm.append(nt)
        if zlib.crc32(nt.encode()) in ev_hash:
            exact += 1
        pool_sig[i] = mh.signature(shingles(nt))

    # near-dup: for each eval problem, best Jaccard vs whole pool
    near_pool_idx = set()
    per_eval = []
    for j, e in enumerate(ev):
        jac = jaccard_matrix(ev_sig[j], pool_sig)
        mx = float(jac.max()) if n else 0.0
        hits = np.where(jac >= a.near)[0]
        near_pool_idx.update(hits.tolist())
        # title containment: eval title appears verbatim in a pool prompt
        et = norm_title(e["title"])
        tcontain = bool(et) and any(et in pn for pn in (pool_norm[k] for k in hits))
        per_eval.append((e["ver"], e["call_based"], mx, len(hits), tcontain))

    n_eval_with_near = sum(1 for x in per_eval if x[3] > 0)
    n_call_eval = sum(1 for e in ev if e["call_based"])
    n_call_eval_near = sum(1 for x in per_eval if x[1] and x[3] > 0)

    print(f"POOL: {a.pool}  rows={n}")
    print(f"EVAL: v5+v6 = {len(ev)} (call-based {n_call_eval})")
    print(f"--- exact normalized-text matches (pool rows): {exact}")
    print(f"--- pool rows flagged near-dup (Jaccard>={a.near}): {len(near_pool_idx)} "
          f"({100*len(near_pool_idx)/n:.2f}% of pool)")
    print(f"--- eval problems with >=1 near-dup in pool: {n_eval_with_near}/{len(ev)} "
          f"(call-based {n_call_eval_near}/{n_call_eval})")
    # distribution of best-match for call-based eval
    cb = sorted([x[2] for x in per_eval if x[1]], reverse=True)
    print(f"--- call-based eval best-Jaccard top-15: {[round(v,3) for v in cb[:15]]}")
    print(f"--- call-based eval best-Jaccard >=0.5: {sum(1 for v in cb if v>=0.5)}, "
          f">=0.7: {sum(1 for v in cb if v>=0.7)}, >=0.9: {sum(1 for v in cb if v>=0.9)}")
    # show a few high hits
    print("--- sample high-overlap call-based eval problems ---")
    sh = sorted([x for x in per_eval if x[1]], key=lambda z: -z[2])[:8]
    for ver, cbf, mx, nh, tc in sh:
        print(f"   {ver} call best_jac={mx:.3f} near_hits={nh} title_contained={tc}")


if __name__ == "__main__":
    main()
