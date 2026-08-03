#!/usr/bin/env python3
"""cr25 Phase 2: generate a brief protocol-agnostic <think> reasoning per problem
via flash-lite teacher. Shared by the paired B (class) and C (bare) renderings.
Resumable: skips idx already in the output file.

Run with proxies unset (gateway pitfall):
  env -u http_proxy -u https_proxy -u ALL_PROXY -u all_proxy \
      no_proxy=127.0.0.1,localhost,127.0.0.1 \
      python scripts/cr25_gen_reasoning.py
"""
import json, os, sys, time, urllib.request, urllib.error
from concurrent.futures import ThreadPoolExecutor, as_completed

WS = "/path/to/KTAscendRL"
IN = os.path.join(WS, "data/cr25_correction/problems.jsonl")
OUT = os.path.join(WS, "data/cr25_correction/reasonings.jsonl")
URL = "http://127.0.0.1:30131/v1/chat/completions"
MODEL = "gemini-3.1-flash-lite-preview"
KEY = open(os.path.join(WS, ".teacher_key")).read().strip()

SYS = ("You are given a coding problem and a correct Python solution. Write a brief "
       "explanation (2-4 sentences) of the ALGORITHMIC approach and why it works. "
       "Do NOT include any code. Do NOT mention 'class', 'function', 'stdin', input "
       "parsing, or output format. Focus only on the algorithm and data structures. "
       "Output only the explanation, no preamble.")


def desc_of(rec):
    # use the protocol-C prompt (clean description without starter block)
    p = rec["prompt_C"]
    p = p.replace("Solve the following coding problem in Python.", "").strip()
    p = p.split("Implement a top-level function")[0].strip()
    return p


def gen(rec, retries=4):
    user = f"Problem:\n{desc_of(rec)}\n\nCorrect solution:\n{rec['code_C']}"
    body = json.dumps({
        "model": MODEL,
        "messages": [{"role": "system", "content": SYS}, {"role": "user", "content": user}],
        "max_tokens": 220, "temperature": 0.3,
    }).encode()
    for k in range(retries):
        try:
            req = urllib.request.Request(URL, data=body,
                headers={"Authorization": f"Bearer {KEY}", "Content-Type": "application/json"})
            r = urllib.request.urlopen(req, timeout=90)
            d = json.load(r)
            txt = d["choices"][0]["message"]["content"].strip()
            if txt:
                return rec["idx"], txt
        except Exception as e:
            if k == retries - 1:
                return rec["idx"], None
            time.sleep(2 * (k + 1))
    return rec["idx"], None


def main():
    recs = [json.loads(l) for l in open(IN) if l.strip()]
    done = set()
    if os.path.exists(OUT):
        for l in open(OUT):
            if l.strip():
                done.add(json.loads(l)["idx"])
    todo = [r for r in recs if r["idx"] not in done]
    print(f"total={len(recs)} done={len(done)} todo={len(todo)}", flush=True)
    n_ok = 0
    n_fail = 0
    with open(OUT, "a") as out, ThreadPoolExecutor(max_workers=16) as ex:
        futs = [ex.submit(gen, r) for r in todo]
        for i, fu in enumerate(as_completed(futs)):
            idx, txt = fu.result()
            if txt:
                out.write(json.dumps({"idx": idx, "reasoning": txt}, ensure_ascii=False) + "\n")
                n_ok += 1
            else:
                n_fail += 1
            if (i + 1) % 200 == 0:
                out.flush(); print(f"  {i+1}/{len(todo)} ok={n_ok} fail={n_fail}", flush=True)
    print(f"DONE ok={n_ok} fail={n_fail} -> {OUT}", flush=True)


if __name__ == "__main__":
    main()
