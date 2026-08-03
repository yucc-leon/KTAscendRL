#!/usr/bin/env python
"""Generate GRADED teacher hints (insight/approach, NOT full code) for hard RL problems, to drive a
hint-prefixed guided-rollout curriculum in GRPO (reverse curriculum / scaffolding fade).

For each problem the teacher emits 3 escalating hint levels in tagged blocks:
  [L1]  weakest  — just the problem TYPE / topic tag (1 line)
  [L2]  medium   — key algorithm/technique + the central insight (2-3 sentences)
  [L3]  strong   — the full solution PLAN: ordered steps / recurrence / data structures (no code)
We deliberately forbid emitting a complete code solution (that would be rote distillation, not a hint).

Output parquet keeps the ORIGINAL prompt + ground_truth (reward still verifies the original tests) and
adds hint_l1/l2/l3 columns. A staged curriculum bakes a chosen level into the prompt; a per-step
annealer (verl ray_trainer hook) interpolates L3->L2->L1->none over global_step.

API-only (teacher gateway), proxy-stripped at launch. No sandbox needed (hints aren't executed).
"""
from __future__ import annotations
import argparse, json, re, time, threading
from concurrent.futures import ThreadPoolExecutor, as_completed
import pandas as pd, requests

NOPROXY = {"http": None, "https": None}
SYS = (
    "You are a competitive-programming coach writing GRADED HINTS for a student who is STUCK on a hard "
    "problem. Give three escalating hints. NEVER write a full code solution or a complete function — "
    "hints only. Output EXACTLY these three tagged blocks:\n"
    "[L1]\n<one line: the problem TYPE / topic, e.g. 'interval DP', 'monotonic stack', 'max-flow'>\n"
    "[L2]\n<2-3 sentences: the key algorithm/technique and the central insight that unlocks it>\n"
    "[L3]\n<the full SOLUTION PLAN in ordered prose steps: state/recurrence, data structures, "
    "complexity, edge cases — enough to implement, but NO code>\n")
TAG = re.compile(r"\[(L1|L2|L3)\]", re.I)


def call(url, key, model, problem, max_tokens, timeout, retries=5):
    h = {"Authorization": f"Bearer {key}", "Content-Type": "application/json"}
    body = {"model": model, "messages": [{"role": "system", "content": SYS},
            {"role": "user", "content": "PROBLEM:\n" + problem}],
            "max_tokens": max_tokens, "temperature": 0.6}
    delay = 4.0
    for a in range(retries):
        try:
            r = requests.post(url, headers=h, json=body, timeout=timeout, proxies=NOPROXY)
            if r.status_code == 429: time.sleep(delay); delay = min(delay * 2, 60); continue
            r.raise_for_status(); ch = r.json()["choices"][0]
            return (ch["message"].get("content") or ""), ch.get("finish_reason")
        except Exception:
            if a == retries - 1: return None, None
            time.sleep(delay); delay = min(delay * 2, 60)
    return None, None


def parse(text):
    parts = TAG.split(text)
    out = {}
    for i in range(1, len(parts) - 1, 2):
        out[parts[i].upper()] = parts[i + 1].strip()
    return out.get("L1", ""), out.get("L2", ""), out.get("L3", "")


def get_prompt(row):
    if "prompt_str" in row and row.get("prompt_str") is not None:
        return row["prompt_str"]
    p = row.get("prompt")
    if p is not None:
        return p[0]["content"]
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--parquet", required=True, help="problems to hint (flat prompt_str or nested prompt)")
    ap.add_argument("--url", default="http://127.0.0.1:30131/v1/chat/completions")
    ap.add_argument("--key", required=True)
    ap.add_argument("--model", default="gemini-3.1-pro-preview")
    ap.add_argument("--n-problems", type=int, default=0, help="0 = all")
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--max-tokens", type=int, default=9000)  # gemini-pro reasoning overhead; <9k truncates
    ap.add_argument("--timeout", type=int, default=300)
    ap.add_argument("--out", required=True, help="output parquet with hint_l1/l2/l3 columns")
    args = ap.parse_args()

    df = pd.read_parquet(args.parquet)
    n = len(df) if args.n_problems <= 0 else min(args.n_problems, len(df))
    idxs = list(range(n))
    print(f"[hints] {n} problems, model={args.model}", flush=True)

    lock = threading.Lock()
    rows = [None] * n
    stat = {"ok": 0, "bad": 0}

    def work(i):
        row = df.iloc[i]
        prob = get_prompt(row)
        if not prob: return i, None
        c, fin = call(args.url, args.key, args.model, prob, args.max_tokens, args.timeout)
        if c is None or fin != "stop": return i, "api_or_trunc"
        l1, l2, l3 = parse(c)
        if not (l1 and l2 and l3): return i, "no_format"
        rec = {k: row[k] for k in df.columns}
        rec.update({"hint_l1": l1, "hint_l2": l2, "hint_l3": l3})
        return i, rec

    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(work, i) for i in idxs]
        for f in as_completed(futs):
            i, rec = f.result()
            with lock:
                if isinstance(rec, dict):
                    rows[i] = rec; stat["ok"] += 1
                else:
                    stat["bad"] += 1
                if (stat["ok"] + stat["bad"]) % 25 == 0:
                    print(f"[hints] ok={stat['ok']} bad={stat['bad']}", flush=True)

    kept = [r for r in rows if r is not None]
    out_df = pd.DataFrame(kept)
    import os; os.makedirs(os.path.dirname(args.out), exist_ok=True)
    out_df.to_parquet(args.out)
    # length sanity
    import statistics as st
    for lv in ("hint_l1", "hint_l2", "hint_l3"):
        L = [len(r[lv]) for r in kept]
        print(f"  {lv} chars: p50={int(st.median(L)) if L else 0}")
    print(f"[hints] wrote {len(out_df)}/{n} -> {args.out} (ok={stat['ok']} bad={stat['bad']})")


if __name__ == "__main__":
    main()
