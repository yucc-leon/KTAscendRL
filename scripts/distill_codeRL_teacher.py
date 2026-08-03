#!/usr/bin/env python
"""On-distribution verified distillation for code RL.

For each code_rl problem we sample N thinking traces from a strong teacher
(served by vLLM, raw /v1/completions so we keep the literal <think>...</think>),
DROP truncated traces (finish_reason != stop -> teaches termination discipline),
verify the rest against the SandboxFusion tests, and keep only fully-passing
traces. Output is an SFT jsonl in the same `conversations` schema the MindSpeed
SFT pipeline consumes (assistant content already carries <think>..</think>\n\n<answer>).

This doubles as a diagnostic: the teacher's own termination/pass rate on these
problems tells us whether 16K-within-budget solving is achievable at all.
"""
from __future__ import annotations
import argparse, importlib.util, json, os, random, sys, threading, time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pandas as pd
import requests
from transformers import AutoTokenizer

# ---- reuse the RL reward's extractor + sandbox verifier ----
_RW = Path(__file__).with_name("lcb_code_fence_reward.py")
_spec = importlib.util.spec_from_file_location("lcb_reward", _RW)
lcb_reward = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(lcb_reward)


def render_prompt(tok, user_content: str) -> str:
    msgs = [{"role": "user", "content": user_content}]
    return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True,
                                   enable_thinking=True)


def gen_one(base_url, model, prompt, n, max_tokens, temperature, top_p, timeout):
    r = requests.post(f"{base_url}/v1/completions", json={
        "model": model, "prompt": prompt, "n": n, "max_tokens": max_tokens,
        "temperature": temperature, "top_p": top_p,
    }, timeout=timeout)
    r.raise_for_status()
    d = r.json()
    return [(c["text"], c.get("finish_reason")) for c in d["choices"]]


def verify(data_source, full_text, ground_truth, sandbox_url, timeout, max_cases):
    res = lcb_reward.compute_score(data_source, full_text, ground_truth,
                                   sandbox_url=sandbox_url, timeout=timeout,
                                   max_cases=max_cases, parallel=4)
    if not isinstance(res, dict):
        return False, "non_dict", 0, 0
    return res.get("reason") == "all_passed", res.get("reason", "?"), \
        int(res.get("passed", 0) or 0), int(res.get("total", 0) or 0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--parquet", default="data/code_rl/train.parquet")
    ap.add_argument("--teacher-dir", required=True)
    ap.add_argument("--base-url", default="http://127.0.0.1:30141")
    ap.add_argument("--model-name", required=True)
    ap.add_argument("--sandbox-url", default="http://127.0.0.1:8080/run_code")
    ap.add_argument("--n-problems", type=int, default=256)
    ap.add_argument("--n-samples", type=int, default=4)
    ap.add_argument("--max-tokens", type=int, default=16384)
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--max-cases", type=int, default=20)
    ap.add_argument("--gen-timeout", type=int, default=1800)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    ap.add_argument("--stats", default="")
    args = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(args.teacher_dir)
    df = pd.read_parquet(args.parquet)
    # stratified sample across data_source
    random.seed(args.seed)
    by_src = defaultdict(list)
    for i in range(len(df)):
        by_src[df.iloc[i]["data_source"]].append(i)
    per = max(1, args.n_problems // max(1, len(by_src)))
    idxs = []
    for src, lst in by_src.items():
        random.shuffle(lst); idxs += lst[:per]
    random.shuffle(idxs); idxs = idxs[:args.n_problems]
    print(f"[distill] {len(idxs)} problems across {dict((s,len(v)) for s,v in by_src.items())}", flush=True)

    lock = threading.Lock()
    out_f = open(args.out, "w")
    stats = {"problems": len(idxs), "gens": 0, "stop": 0, "length": 0,
             "verified": 0, "solved_problems": 0,
             "reason": Counter(), "by_src_solved": Counter(), "by_src_total": Counter(),
             "verified_tok_len": [], "stop_tok_len": []}
    t0 = time.time()

    def work(idx):
        row = df.iloc[idx]
        src = row["data_source"]
        user = row["prompt"][0]["content"]
        gt = row["reward_model"]["ground_truth"]
        prompt = render_prompt(tok, user)
        try:
            outs = gen_one(args.base_url, args.model_name, prompt, args.n_samples,
                           args.max_tokens, args.temperature, args.top_p, args.gen_timeout)
        except Exception as e:
            return ("err", src, str(e)[:120], [])
        recs = []
        local = {"gens": 0, "stop": 0, "length": 0, "verified": 0,
                 "reason": Counter(), "stop_tok_len": [], "verified_tok_len": [], "solved": False}
        for text, fr in outs:
            local["gens"] += 1
            if fr != "stop":
                local["length"] += 1
                continue
            local["stop"] += 1
            local["stop_tok_len"].append(len(tok(text, add_special_tokens=False)["input_ids"]))
            ok, reason, p, t = verify(src, text, gt, args.sandbox_url, 10, args.max_cases)
            local["reason"][reason] += 1
            if ok:
                local["verified"] += 1
                local["verified_tok_len"].append(len(tok(text, add_special_tokens=False)["input_ids"]))
                local["solved"] = True
                # template prefilled "<think>\n" into the prompt, so the completion
                # only carries the closing </think>; re-attach the opening tag to match
                # the SFT data format (<think>\n..</think>\n\n<answer>, no <|im_end|>).
                asst = text.strip()
                if not asst.startswith("<think>"):
                    asst = "<think>\n" + asst
                recs.append({"conversations": [
                    {"role": "user", "content": user},
                    {"role": "assistant", "content": asst},
                ], "data_source": src, "src_idx": int(idx)})
        return ("ok", src, local, recs)

    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(work, i): i for i in idxs}
        done = 0
        for fut in as_completed(futs):
            done += 1
            tag, src, payload, recs = fut.result()
            with lock:
                stats["by_src_total"][src] += 1
                if tag == "err":
                    stats["reason"]["gen_error"] += 1
                else:
                    stats["gens"] += payload["gens"]; stats["stop"] += payload["stop"]
                    stats["length"] += payload["length"]; stats["verified"] += payload["verified"]
                    stats["reason"] += payload["reason"]
                    stats["stop_tok_len"] += payload["stop_tok_len"]
                    stats["verified_tok_len"] += payload["verified_tok_len"]
                    if payload["solved"]:
                        stats["solved_problems"] += 1; stats["by_src_solved"][src] += 1
                    for rec in recs:
                        out_f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    out_f.flush()
                if done % 10 == 0 or done == len(idxs):
                    el = time.time() - t0
                    print(f"[distill] {done}/{len(idxs)} | solved_prob={stats['solved_problems']} "
                          f"verified={stats['verified']}/{stats['gens']} stop={stats['stop']} "
                          f"len_trunc={stats['length']} | {el:.0f}s", flush=True)
    out_f.close()

    def dist(xs):
        if not xs: return {}
        xs = sorted(xs)
        q = lambda p: xs[min(len(xs)-1, int(len(xs)*p))]
        return {"n": len(xs), "min": xs[0], "p50": q(.5), "p90": q(.9), "max": xs[-1]}
    summary = {
        "problems": stats["problems"], "n_samples": args.n_samples,
        "gens": stats["gens"],
        "termination_rate": round(stats["stop"]/max(1,stats["gens"]), 4),
        "truncated(length)": stats["length"],
        "verified_traces": stats["verified"],
        "verified_rate_of_gens": round(stats["verified"]/max(1,stats["gens"]), 4),
        "solved_problems": stats["solved_problems"],
        "solved_problem_rate": round(stats["solved_problems"]/max(1,stats["problems"]), 4),
        "by_src_solved": dict(stats["by_src_solved"]), "by_src_total": dict(stats["by_src_total"]),
        "reason_dist": dict(stats["reason"]),
        "stop_trace_tok_len": dist(stats["stop_tok_len"]),
        "verified_trace_tok_len": dist(stats["verified_tok_len"]),
        "elapsed_s": round(time.time()-t0, 1),
        "out": args.out,
    }
    print("\n===== DISTILL PILOT SUMMARY =====")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    if args.stats:
        json.dump(summary, open(args.stats, "w"), ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
