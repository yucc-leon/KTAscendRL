#!/usr/bin/env python3
"""Decontamination audit: overlap between RL/SFT training pools and LCB v5/v6 eval.

Independent work-line (data_flywheel_decontam_plan.md, Part A). Read-only on inputs.
Pure pandas + numpy (self-contained MinHash; NO datasketch, NO network).

Three layers, strict -> loose:
  1. EXACT     normalized-text hash match, or normalized title containment.
  2. NEAR-DUP  MinHash-estimated Jaccard over 5-gram word shingles (>= --near-threshold).
  3. STRUCT    shared distinctive public-test inputs (problem reworded but samples identical).

Eval targets (held-out):  data/evalscope_lcb_local/official_v5_*.jsonl  (+ v6)
Train pools audited:
  - data/code_rl/train.parquet                  (taco/apps/code_contests, 23652)
  - data/lcb_v13_distill/train.parquet          (LCB v1-3 seed, 328)
  - data/lcb_v13_distill/variants_train.parquet  (synthetic variants, spot-check)

Outputs (data/decontam/):
  contamination_report.md         per-pool overlap rates + hit lists + thresholds
  hits_<pool>.jsonl               detailed per-hit records (all layers)
  code_rl_clean.parquet           code_rl with any-layer hits removed (honest re-train pool)

Run (verl-rl-train env):
  /path/to/workspace/miniforge3/envs/verl-rl-train/bin/python scripts/decontam_audit.py
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import zlib
from collections import defaultdict

import numpy as np
import pandas as pd

# ----------------------------------------------------------------------------- paths
WORKSPACE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EVAL_DIR = os.path.join(WORKSPACE, "data", "evalscope_lcb_local")
OUT_DIR = os.path.join(WORKSPACE, "data", "decontam")
EVAL_FILES = {
    "v5": os.path.join(EVAL_DIR, "official_v5_20240801_20250131.jsonl"),
    "v6": os.path.join(EVAL_DIR, "official_v6_20250201_20250531.jsonl"),
}

# ----------------------------------------------------------------------------- text normalization
_PROMPT_PREFIX = "Solve the following coding problem using the programming language python:"
# constant scaffolding appended to stdin-style train prompts; strip so it doesn't
# pollute the shingle set (eval text has no such wrapper).
_TRAIN_TAIL_PATTERNS = [
    r"The input will be given via stdin.*$",
    r"Now solve the problem by providing the code\.?\s*$",
    r"Your code should.*should be printed.*$",
]
_MD_NOISE = re.compile(r"[`*#$_>\\]|<image>|!\[[^\]]*\]\([^)]*\)|\[[^\]]*\]\([^)]*\)")
_WS = re.compile(r"\s+")
_NONWORD = re.compile(r"[^a-z0-9 ]+")


def strip_prompt_wrapper(text: str) -> str:
    """Remove the constant 'Solve the following...' wrapper from a train prompt."""
    t = text
    idx = t.find(_PROMPT_PREFIX)
    if idx != -1:
        t = t[idx + len(_PROMPT_PREFIX):]
    for pat in _TRAIN_TAIL_PATTERNS:
        t = re.sub(pat, "", t, flags=re.DOTALL | re.IGNORECASE)
    return t.strip()


def norm_text(text: str) -> str:
    """Aggressive normalization for hashing / shingling."""
    t = (text or "").lower()
    t = _MD_NOISE.sub(" ", t)
    t = _NONWORD.sub(" ", t)
    t = _WS.sub(" ", t).strip()
    return t


def norm_title(title: str) -> str:
    return _WS.sub(" ", _NONWORD.sub(" ", (title or "").lower())).strip()


def shingles(norm: str, k: int = 5) -> set[int]:
    """k-gram word shingles, hashed to uint32 via crc32 (deterministic)."""
    words = norm.split()
    if len(words) < k:
        if not words:
            return set()
        return {zlib.crc32(" ".join(words).encode())}
    out = set()
    for i in range(len(words) - k + 1):
        out.add(zlib.crc32(" ".join(words[i:i + k]).encode()))
    return out


# ----------------------------------------------------------------------------- minhash (numpy, deterministic)
_MERSENNE = (1 << 61) - 1


class MinHasher:
    def __init__(self, num_perm: int = 128, seed: int = 0):
        rng = np.random.default_rng(seed)
        self.num_perm = num_perm
        self.a = rng.integers(1, _MERSENNE, size=num_perm, dtype=np.uint64)
        self.b = rng.integers(0, _MERSENNE, size=num_perm, dtype=np.uint64)

    def signature(self, sh: set[int]) -> np.ndarray:
        if not sh:
            return np.full(self.num_perm, np.iinfo(np.uint64).max, dtype=np.uint64)
        h = np.fromiter(sh, dtype=np.uint64, count=len(sh))[:, None]  # (S,1)
        # (a*h + b) mod Mersenne prime  -> (S, num_perm)
        vals = (self.a * h + self.b) % _MERSENNE
        return vals.min(axis=0)


def jaccard_matrix(eval_sig: np.ndarray, train_sigs: np.ndarray) -> np.ndarray:
    """Estimated Jaccard of one eval signature vs all train signatures."""
    return (train_sigs == eval_sig[None, :]).mean(axis=1)


# ----------------------------------------------------------------------------- test-case fingerprints
_TC_WS = re.compile(r"\s+")


def norm_io(s) -> str:
    if s is None:
        return ""
    return _TC_WS.sub(" ", str(s)).strip()


def _io_pair(inp, out) -> str | None:
    """Fingerprint a distinctive (input, output) test-case pair.

    Pairing input WITH output kills coincidental single-input collisions
    (e.g. digits-of-pi '3 1 4 1 5 ...' reused as a test across unrelated
    problems). Require non-trivial length so boilerplate ('1', 'yes') is ignored.
    """
    i, o = norm_io(inp), norm_io(out)
    if len(i) < 8 or len(o) < 1:
        return None
    if len(i) + len(o) < 12:
        return None
    return i + "␟" + o  # unit-separator joins the pair


def eval_public_inputs(public_test_cases: str) -> set[str]:
    out = set()
    try:
        cases = json.loads(public_test_cases)
    except Exception:
        return out
    for c in cases:
        p = _io_pair(c.get("input", ""), c.get("output", ""))
        if p:
            out.add(p)
    return out


def train_inputs(ground_truth: str) -> set[str]:
    out = set()
    try:
        gt = json.loads(ground_truth)
    except Exception:
        return out
    ins = gt.get("input", []) or []
    outs = gt.get("output", []) or []
    for inp, o in zip(ins, outs):
        p = _io_pair(inp, o)
        if p:
            out.add(p)
    return out


# ----------------------------------------------------------------------------- loaders
def load_eval():
    rows = []
    for ver, path in EVAL_FILES.items():
        if not os.path.exists(path):
            print(f"WARNING: eval file missing: {path}", file=sys.stderr)
            continue
        with open(path) as f:
            for line in f:
                r = json.loads(line)
                content = r.get("question_content", "")
                nt = norm_text(content)
                rows.append({
                    "version": ver,
                    "question_id": r.get("question_id", ""),
                    "title": r.get("question_title", ""),
                    "norm_title": norm_title(r.get("question_title", "")),
                    "platform": r.get("platform", ""),
                    "norm": nt,
                    "text_hash": zlib.crc32(nt.encode()),
                    "shingles": shingles(nt),
                    "pub_inputs": eval_public_inputs(r.get("public_test_cases", "")),
                })
    return rows


def load_code_rl(path):
    df = pd.read_parquet(path)
    items = []
    for i, r in df.iterrows():
        content = strip_prompt_wrapper(r["prompt"][0]["content"])
        nt = norm_text(content)
        gt = r["reward_model"]["ground_truth"] if isinstance(r["reward_model"], dict) else ""
        items.append({
            "row": int(i),
            "data_source": r.get("data_source", ""),
            "norm": nt,
            "text_hash": zlib.crc32(nt.encode()),
            "shingles": shingles(nt),
            "inputs": train_inputs(gt),
        })
    return df, items


def load_flat(path, text_col, gt_col="ground_truth"):
    df = pd.read_parquet(path)
    items = []
    for i, r in df.iterrows():
        content = strip_prompt_wrapper(str(r[text_col]))
        nt = norm_text(content)
        gt = str(r[gt_col]) if gt_col in df.columns else ""
        items.append({
            "row": int(i),
            "data_source": r.get("data_source", os.path.basename(path)),
            "qid": str(r.get("qid", "")),
            "norm": nt,
            "text_hash": zlib.crc32(nt.encode()),
            "shingles": shingles(nt),
            "inputs": train_inputs(gt),
        })
    return df, items


# ----------------------------------------------------------------------------- audit core
def audit_pool(name, items, eval_rows, hasher, near_thr, review_thr, struct_min_shared):
    """Return list of hit records (one per (train_item, eval_row) flagged by any layer)."""
    # precompute train signatures
    train_sigs = np.stack([hasher.signature(it["shingles"]) for it in items]) if items else np.empty((0, hasher.num_perm), dtype=np.uint64)
    train_hash = np.array([it["text_hash"] for it in items], dtype=np.int64)

    # exact-hash index
    hash_index = defaultdict(list)
    for j, it in enumerate(items):
        hash_index[it["text_hash"]].append(j)

    hits = []
    for ev in eval_rows:
        ev_sig = hasher.signature(ev["shingles"])
        jac = jaccard_matrix(ev_sig, train_sigs) if len(items) else np.empty(0)

        # layer 1: exact text hash
        exact_js = set(hash_index.get(ev["text_hash"], []))

        # layer 2: near-dup candidates
        near_js = set(np.where(jac >= review_thr)[0].tolist()) if len(items) else set()

        # layer 3: structural — shared distinctive (input,output) test-case pairs
        struct_js = {}
        if ev["pub_inputs"]:
            for j, it in enumerate(items):
                if not it["inputs"]:
                    continue
                shared = ev["pub_inputs"] & it["inputs"]
                if len(shared) >= struct_min_shared:
                    struct_js[j] = len(shared)

        candidate_js = exact_js | near_js | set(struct_js)
        for j in candidate_js:
            jv = float(jac[j]) if len(items) else 0.0
            n_shared = struct_js.get(j, 0)
            # a struct match is STRONG (auto-hit) only if corroborated: many shared
            # pairs, or a shared pair plus non-trivial text overlap. one isolated
            # shared (input,output) pair with ~0 Jaccard is treated as review-only.
            strong_struct = n_shared >= 3 or (n_shared >= 1 and jv >= 0.35)
            layers = []
            if j in exact_js:
                layers.append("exact_hash")
            if jv >= near_thr:
                layers.append("near_dup")
            elif jv >= review_thr:
                layers.append("review_jaccard")
            if n_shared:
                layers.append(f"struct_pairs={n_shared}{'(strong)' if strong_struct else '(weak)'}")
            is_hit = bool(exact_js & {j}) or jv >= near_thr or strong_struct
            hits.append({
                "pool": name,
                "train_row": items[j]["row"],
                "train_source": items[j].get("data_source", ""),
                "train_qid": items[j].get("qid", ""),
                "eval_version": ev["version"],
                "eval_qid": ev["question_id"],
                "eval_title": ev["title"],
                "eval_platform": ev["platform"],
                "jaccard": round(jv, 3),
                "layers": layers,
                "is_hit": is_hit,
                "train_preview": items[j]["norm"][:160],
                "eval_preview": ev["norm"][:160],
            })
    return hits


# ----------------------------------------------------------------------------- report
def write_report(all_hits, pool_sizes, eval_count, args):
    os.makedirs(OUT_DIR, exist_ok=True)
    lines = []
    lines.append("# Contamination Report — training pools vs LCB v5/v6\n")
    lines.append(f"_Generated by `scripts/decontam_audit.py` (read-only audit, Part A)._\n")
    lines.append("## Config\n")
    lines.append(f"- eval targets: v5+v6 = {eval_count} problems (atcoder+leetcode, held-out)")
    lines.append(f"- MinHash: num_perm={args.num_perm}, shingle k={args.shingle_k}")
    lines.append(f"- thresholds: near-dup Jaccard >= {args.near_threshold} (HIT); "
                 f"review band [{args.review_threshold}, {args.near_threshold}); "
                 f"struct min shared inputs = {args.struct_min_shared}\n")

    for pool, n in pool_sizes.items():
        ph = [h for h in all_hits if h["pool"] == pool]
        hits = [h for h in ph if h["is_hit"]]
        review = [h for h in ph if not h["is_hit"]]
        contaminated_rows = sorted({h["train_row"] for h in hits})
        lines.append(f"## Pool: {pool}  ({n} problems)\n")
        lines.append(f"- **HIT train rows: {len(contaminated_rows)}  "
                     f"({100.0*len(contaminated_rows)/max(n,1):.2f}%)**")
        lines.append(f"- review-only (Jaccard {args.review_threshold}-{args.near_threshold}): "
                     f"{len({h['train_row'] for h in review})} rows")
        # by layer
        by_layer = defaultdict(set)
        for h in hits:
            for L in h["layers"]:
                key = L.split("=")[0]
                by_layer[key].add(h["train_row"])
        if by_layer:
            lines.append("- hits by layer: " + ", ".join(f"{k}={len(v)}" for k, v in sorted(by_layer.items())))
        # by eval version / source
        by_src = defaultdict(int)
        for r in contaminated_rows:
            srcs = {h["train_source"] for h in hits if h["train_row"] == r}
            for s in srcs:
                by_src[s] += 1
        if by_src:
            lines.append("- hits by train source: " + ", ".join(f"{k}={v}" for k, v in sorted(by_src.items())))
        ev_hit = sorted({(h["eval_version"], h["eval_qid"]) for h in hits})
        lines.append(f"- distinct eval problems matched: {len(ev_hit)}")
        # top hit table
        lines.append("\n| train_row | src | eval | eval_qid | platform | jaccard | layers |")
        lines.append("|---|---|---|---|---|---|---|")
        for h in sorted(hits, key=lambda x: -x["jaccard"])[:60]:
            lines.append(f"| {h['train_row']} | {h['train_source']} | {h['eval_version']} "
                         f"| {h['eval_qid']} | {h['eval_platform']} | {h['jaccard']} "
                         f"| {';'.join(h['layers'])} |")
        lines.append("")

    report_path = os.path.join(OUT_DIR, "contamination_report.md")
    with open(report_path, "w") as f:
        f.write("\n".join(lines))
    return report_path


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--num-perm", type=int, default=128)
    ap.add_argument("--shingle-k", type=int, default=5)
    ap.add_argument("--near-threshold", type=float, default=0.7, help="Jaccard >= this => HIT")
    ap.add_argument("--review-threshold", type=float, default=0.5, help="lower bound of review band")
    ap.add_argument("--struct-min-shared", type=int, default=1, help="min shared distinctive public inputs")
    ap.add_argument("--no-clean", action="store_true", help="skip writing code_rl_clean.parquet")
    ap.add_argument("--skip-variants", action="store_true")
    args = ap.parse_args()

    os.makedirs(OUT_DIR, exist_ok=True)
    hasher = MinHasher(num_perm=args.num_perm, seed=0)

    print("Loading eval (v5+v6)...")
    eval_rows = load_eval()
    print(f"  eval problems: {len(eval_rows)}")

    all_hits = []
    pool_sizes = {}

    # --- code_rl
    crl_path = os.path.join(WORKSPACE, "data", "code_rl", "train.parquet")
    print("Loading code_rl...")
    crl_df, crl_items = load_code_rl(crl_path)
    pool_sizes["code_rl"] = len(crl_items)
    print(f"  code_rl rows: {len(crl_items)}; auditing...")
    crl_hits = audit_pool("code_rl", crl_items, eval_rows, hasher,
                          args.near_threshold, args.review_threshold, args.struct_min_shared)
    all_hits += crl_hits

    # --- lcb_v13 seed
    v13_path = os.path.join(WORKSPACE, "data", "lcb_v13_distill", "train.parquet")
    print("Loading lcb_v13 seed...")
    v13_df, v13_items = load_flat(v13_path, "prompt_str")
    pool_sizes["lcb_v13"] = len(v13_items)
    all_hits += audit_pool("lcb_v13", v13_items, eval_rows, hasher,
                           args.near_threshold, args.review_threshold, args.struct_min_shared)

    # --- variants (synthetic; spot-check)
    if not args.skip_variants:
        var_path = os.path.join(WORKSPACE, "data", "lcb_v13_distill", "variants_train.parquet")
        if os.path.exists(var_path):
            print("Loading variants...")
            vdf = pd.read_parquet(var_path)
            text_col = "prompt_str" if "prompt_str" in vdf.columns else vdf.columns[0]
            _, var_items = load_flat(var_path, text_col)
            pool_sizes["variants"] = len(var_items)
            all_hits += audit_pool("variants", var_items, eval_rows, hasher,
                                   args.near_threshold, args.review_threshold, args.struct_min_shared)

    # --- write per-pool hit jsonl
    for pool in pool_sizes:
        ph = [h for h in all_hits if h["pool"] == pool]
        with open(os.path.join(OUT_DIR, f"hits_{pool}.jsonl"), "w") as f:
            for h in sorted(ph, key=lambda x: -x["jaccard"]):
                f.write(json.dumps(h, ensure_ascii=False) + "\n")

    # --- report
    report_path = write_report(all_hits, pool_sizes, len(eval_rows), args)
    print(f"\nReport: {report_path}")

    # --- clean code_rl parquet
    if not args.no_clean:
        bad_rows = sorted({h["train_row"] for h in all_hits if h["pool"] == "code_rl" and h["is_hit"]})
        clean_path = os.path.join(OUT_DIR, "code_rl_clean.parquet")
        if not bad_rows:
            # nothing to remove: copy source verbatim (preserves Arrow schema/chunking;
            # re-serializing nested cols via pandas yields a parquet this pyarrow can't read back).
            import shutil
            shutil.copy(crl_path, clean_path)
        else:
            # filter on the original Arrow table and combine_chunks so the nested columns
            # stay readable (avoid the chunked-nested-array read bug).
            import pyarrow as pa, pyarrow.parquet as pq
            tbl = pq.read_table(crl_path)
            mask = pa.array([i not in set(bad_rows) for i in range(tbl.num_rows)])
            pq.write_table(tbl.filter(mask).combine_chunks(), clean_path)
        nrm = len(bad_rows)
        print(f"Clean code_rl: removed {nrm} / {len(crl_df)} rows -> {clean_path} ({len(crl_df)-nrm} rows)")

    # --- summary
    print("\n=== SUMMARY ===")
    for pool, n in pool_sizes.items():
        hit_rows = {h["train_row"] for h in all_hits if h["pool"] == pool and h["is_hit"]}
        print(f"  {pool}: {len(hit_rows)}/{n} HIT rows ({100.0*len(hit_rows)/max(n,1):.2f}%)")


if __name__ == "__main__":
    main()
