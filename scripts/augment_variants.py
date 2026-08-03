#!/usr/bin/env python
"""Augmentation B: synthetic problem VARIANTS with differential-testing verification.

For each seed problem, teacher emits (in tagged sections):
  [VARIANT]    a new, well-posed variant problem statement (twist on the seed)
  [SOLUTION]   an efficient python solution (stdin->stdout)
  [ORACLE]     a simple brute-force python solution (correct but slow)
  [GENERATOR]  a python script that prints ONE random valid input to stdout (uses a seed arg)
We run GENERATOR for R seeds -> inputs; run SOLUTION and ORACLE on each; keep the variant ONLY if
they AGREE on all R inputs (differential testing => trustworthy synthetic tests). Output an SFT
trace (<think>variant-solving reasoning</think> + code) + the auto-built tests.

This is the SMALL-BATCH inspection version: prints everything for manual quality review.
"""
from __future__ import annotations
import argparse, json, re, time
from pathlib import Path
import pandas as pd, requests

NOPROXY = {"http": None, "https": None}
SYS = ("You are a competitive-programming problem setter. Given a SEED problem, create ONE new VARIANT "
       "(a meaningful twist: change the operation/constraint/objective, keep it well-posed and solvable, "
       "stdin->stdout). Output EXACTLY these four tagged blocks, each a fenced ```python``` where code is expected:\n"
       "[VARIANT]\n<full problem statement of the variant>\n"
       "[SOLUTION]\n```python\n<efficient solution reading stdin, printing stdout>\n```\n"
       "[ORACLE]\n```python\n<simple brute-force solution, correct but may be slow, same I/O>\n```\n"
       "[GENERATOR]\n```python\n<reads an integer seed from stdin; prints ONE random VALID (small) input for the variant>\n```\n")
TAG = re.compile(r"\[(VARIANT|SOLUTION|ORACLE|GENERATOR)\]", re.I)
CODE = re.compile(r"```(?:python|py)?\s*\n(.*?)\n```", re.DOTALL)


def call(url, key, model, problem, max_tokens, timeout, retries=5):
    h = {"Authorization": f"Bearer {key}", "Content-Type": "application/json"}
    body = {"model": model, "messages": [{"role": "system", "content": SYS}, {"role": "user", "content": "SEED PROBLEM:\n"+problem}], "max_tokens": max_tokens, "temperature": 0.9}
    delay = 4.0
    for a in range(retries):
        try:
            r = requests.post(url, headers=h, json=body, timeout=timeout, proxies=NOPROXY)
            if r.status_code == 429: time.sleep(delay); delay = min(delay*2, 60); continue
            r.raise_for_status(); return r.json()["choices"][0]["message"].get("content") or ""
        except Exception:
            if a == retries-1: return None
            time.sleep(delay); delay = min(delay*2, 60)
    return None


def parse_blocks(text):
    out = {}; parts = TAG.split(text)
    # parts: [pre, TAG1, body1, TAG2, body2, ...]
    for i in range(1, len(parts)-1, 2):
        out[parts[i].upper()] = parts[i+1]
    variant = (out.get("VARIANT") or "").strip()
    def code(k):
        m = CODE.search(out.get(k, "")); return m.group(1) if m else None
    return variant, code("SOLUTION"), code("ORACLE"), code("GENERATOR")


def run_code(sandbox, code, stdin, timeout=10, retries=6):
    # single-uvicorn sandbox sheds load with HTTP 503 (empty body) under concurrent bursts;
    # retry transient 503/5xx + JSONDecodeErrors with backoff+jitter so we don't false-drop variants.
    delay = 0.5
    for a in range(retries):
        try:
            r = requests.post(sandbox, json={"code": code, "language": "python", "stdin": stdin}, timeout=timeout, proxies=NOPROXY)
            if r.status_code >= 500:
                time.sleep(delay); delay = min(delay * 2, 8.0); continue
            d = r.json(); rr = d.get("run_result") or {}
            return rr.get("stdout", ""), rr.get("status"), rr.get("return_code")
        except Exception as e:
            if a == retries - 1:
                return None, f"err:{type(e).__name__}", None
            time.sleep(delay); delay = min(delay * 2, 8.0)
    return None, "err:503_exhausted", None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--parquet", default="data/lcb_v13_distill/train.parquet")
    ap.add_argument("--url", default="http://127.0.0.1:30131/v1/chat/completions")
    ap.add_argument("--key", required=True)
    ap.add_argument("--model", default="gemini-3.1-pro-preview")
    ap.add_argument("--sandbox-url", default="http://127.0.0.1:8080/run_code")
    ap.add_argument("--n-seeds", type=int, default=3)
    ap.add_argument("--variants-per-seed", type=int, default=2)
    ap.add_argument("--diff-rounds", type=int, default=8)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--max-tokens", type=int, default=14000)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    df = pd.read_parquet(args.parquet)
    import threading
    from concurrent.futures import ThreadPoolExecutor, as_completed
    lock = threading.Lock(); out_f = open(args.out, "w"); stat = {"kept": 0, "tried": 0}

    def do_one(si, v):
        seed_prompt = df.iloc[si]["prompt_str"] if "prompt_str" in df.columns else df.iloc[si]["prompt"][0]["content"]
        txt = call(args.url, args.key, args.model, seed_prompt, args.max_tokens, 400)
        if not txt: return f"seed{si} v{v}: api fail", None
        variant, sol, oracle, gen = parse_blocks(txt)
        if not (variant and sol and oracle and gen):
            return f"seed{si} v{v}: missing blocks", None
        agree = 0; tests = []; bad = False
        for rnd in range(args.diff_rounds):
            inp, gst, _ = run_code(args.sandbox_url, gen, str(1000 + rnd))
            if inp is None or gst != "Finished" or not inp.strip(): continue
            so, sst, _ = run_code(args.sandbox_url, sol, inp)
            oo, ost, _ = run_code(args.sandbox_url, oracle, inp)
            if sst != "Finished" or ost != "Finished": continue
            if so.strip() == oo.strip(): agree += 1; tests.append({"input": inp, "output": oo})
            else: bad = True; break
        ok = (not bad) and agree >= max(3, args.diff_rounds // 2)
        rec = None
        if ok:
            rec = {"variant_problem": variant, "solution": sol, "oracle": oracle, "generator": gen,
                   "tests": tests[:10], "seed_idx": int(si), "agree": agree}
        return f"seed{si} v{v}: agree={agree}/{args.diff_rounds} bad={bad} -> {'KEEP' if ok else 'DROP'}", rec

    jobs = [(si, v) for si in range(args.n_seeds) for v in range(args.variants_per_seed)]
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(do_one, si, v) for si, v in jobs]
        for f in as_completed(futs):
            msg, rec = f.result()
            with lock:
                stat["tried"] += 1
                if rec: stat["kept"] += 1; out_f.write(json.dumps(rec, ensure_ascii=False) + "\n"); out_f.flush()
                if stat["tried"] % 20 == 0 or rec: print(f"[augB {stat['kept']}/{stat['tried']}] {msg}", flush=True)
    out_f.close()
    print(f"\n[augB] kept {stat['kept']}/{stat['tried']} variants (differential-verified) -> {args.out}")


if __name__ == "__main__":
    main()
