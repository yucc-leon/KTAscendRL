#!/usr/bin/env python
"""POPE privileged-prefix generation (cheap teacher, grounded in FREE reference solutions).

For each hard problem we already have a KNOWN-CORRECT reference solution (code_rl `solutions` field).
A weak/cheap model (gemini-3.1-flash-lite) CANNOT solve hard problems, but it CAN explain a solution
it is handed. So we ask it to turn (problem + reference solution) into a clean first-person reasoning
DERIVATION in the model's <think> style — NOT the raw code spliced in. That derivation is the POPE
prefix; the RL builder truncates it to fade the scaffold (full -> half -> one-line -> none).

Output jsonl: {qid/src_idx, problem, ref_solution, reasoning_prefix}. Proxy must be stripped at launch.
"""
from __future__ import annotations
import argparse, json, re, threading
from concurrent.futures import ThreadPoolExecutor, as_completed
import pandas as pd, requests, numpy as np

NOPROXY = {"http": None, "https": None}
SYS = (
    "You are given a competitive-programming PROBLEM and a KNOWN-CORRECT reference solution. "
    "Write the expert's first-person REASONING that derives this solution — the key observation, the "
    "algorithm/data structure, why it works, complexity, and the main implementation steps. Write it as "
    "natural reasoning (as if thinking aloud BEFORE coding), grounded in the given solution so it is "
    "definitely correct. Do NOT output any code or code fences. ~150-250 words.")


def get_prompt(row):
    if "prompt_str" in row and row.get("prompt_str") is not None:
        return row["prompt_str"]
    return row["prompt"][0]["content"]


def get_ref(row):
    v = row.get("solutions")
    if isinstance(v, np.ndarray): v = v.tolist()
    if isinstance(v, str):
        try: v = json.loads(v)
        except Exception: v = [v]
    if isinstance(v, list) and v:
        s = str(v[0])
        m = re.search(r"```(?:python|py)?\s*\n(.*?)\n```", s, re.DOTALL)
        return m.group(1) if m else s
    return None


def call(url, key, model, problem, ref, max_tokens, timeout, retries=5):
    import time
    user = f"PROBLEM:\n{problem}\n\nKNOWN-CORRECT REFERENCE SOLUTION:\n```python\n{ref}\n```"
    body = {"model": model, "messages": [{"role": "system", "content": SYS},
            {"role": "user", "content": user}], "max_tokens": max_tokens, "temperature": 0.5}
    h = {"Authorization": f"Bearer {key}", "Content-Type": "application/json"}
    delay = 4.0
    for a in range(retries):
        try:
            r = requests.post(url, headers=h, json=body, timeout=timeout, proxies=NOPROXY)
            if r.status_code == 429: time.sleep(delay); delay = min(delay*2, 60); continue
            r.raise_for_status(); ch = r.json()["choices"][0]
            return (ch["message"].get("content") or "").strip(), ch.get("finish_reason")
        except Exception:
            if a == retries-1: return None, None
            time.sleep(delay); delay = min(delay*2, 60)
    return None, None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--parquet", default="data/code_rl_deadhard/deadhard.parquet")
    ap.add_argument("--url", default="http://127.0.0.1:30131/v1/chat/completions")
    ap.add_argument("--key", required=True)
    ap.add_argument("--model", default="gemini-3.1-flash-lite-preview")  # CHEAP — explaining, not solving
    ap.add_argument("--n", type=int, default=0)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--max-tokens", type=int, default=2000)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    df = pd.read_parquet(args.parquet)
    n = len(df) if args.n <= 0 else min(args.n, len(df))
    lock = threading.Lock(); out_f = open(args.out, "w"); st = {"ok": 0, "bad": 0}

    def work(i):
        row = df.iloc[i]; prob = get_prompt(row); ref = get_ref(row)
        if not prob or not ref: return None
        c, fin = call(args.url, args.key, args.model, prob, ref, args.max_tokens, 300)
        if not c or fin != "stop" or "```" in c: return None  # reject if it leaked code
        return {"src_idx": int(i), "qid": str(row.get("qid", "")), "problem": prob,
                "ref_solution": ref, "reasoning_prefix": c}

    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(work, i) for i in range(n)]
        for f in as_completed(futs):
            r = f.result()
            with lock:
                if r: st["ok"] += 1; out_f.write(json.dumps(r, ensure_ascii=False)+"\n"); out_f.flush()
                else: st["bad"] += 1
                if (st["ok"]+st["bad"]) % 25 == 0: print(f"[pope-prefix] ok={st['ok']} bad={st['bad']}", flush=True)
    out_f.close()
    print(f"[pope-prefix] wrote {st['ok']}/{n} (bad={st['bad']}) -> {args.out}")


if __name__ == "__main__":
    main()
