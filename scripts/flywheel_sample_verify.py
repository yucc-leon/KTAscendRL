#!/usr/bin/env python
"""Flywheel (expert-iteration / ReST-EM) sampler: the CURRENT model solves its own
training problems, the sandbox verifies, we keep correct traces as SFT positives.

Differs from distill_codeRL_api.py (which distills a teacher in a forced two-section
format): here we sample from OUR served model in its NATIVE format — no system prompt is
imposed, the problem prompt is sent exactly as the model was RL-trained on, and we verify
whatever code the model emits (```python fence, extracted by lcb_code_fence_reward). The
full assistant output (including any <think>...</think>) is kept verbatim as the trace.

  - positives (>=1 sample all-passing) -> {out}/positives.jsonl   (conversations schema, SFT-ready)
  - negatives (sampled, finished, but failed) -> {out}/negatives.jsonl  (for Part D hint/preference)
  - per-problem pass-rate -> {out}/passrate.jsonl  (feeds curriculum frontier-move)
  - run summary -> {out}/summary.json

No external labels: the model bootstraps from its own verified-correct solutions => not hacking,
as long as the problem pool is v5/v6-disjoint (use data/decontam/code_rl_clean.parquet).

PROXY: requests must bypass ALL_PROXY (sandbox + local vLLM are on 127.0.0.1). This script
forces proxies={} per request; still run under `env -u http_proxy ... ALL_PROXY ...` to be safe.

Example (point --url at a flywheel- vLLM serving our model):
  env -u http_proxy -u https_proxy -u ALL_PROXY -u all_proxy no_proxy=127.0.0.1,localhost \
  python scripts/flywheel_sample_verify.py \
    --parquet data/decontam/code_rl_clean.parquet \
    --url http://127.0.0.1:30141/v1/chat/completions --model flywheel-cr8b-step200 \
    --n-problems 2000 --n-samples 8 --temperature 1.0 --workers 16 \
    --out data/flywheel/round0
"""
from __future__ import annotations
import argparse, importlib.util, json, os, random, threading, time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import pandas as pd, requests

_RW = Path(__file__).with_name("lcb_code_fence_reward.py")
_spec = importlib.util.spec_from_file_location("lcb_reward", _RW)
lcb_reward = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(lcb_reward)

NOPROXY = {"http": None, "https": None}


def call(url, key, model, problem, max_tokens, temperature, top_p, timeout, system, retries=6, rep_penalty=1.0):
    msgs = []
    if system:
        msgs.append({"role": "system", "content": system})
    msgs.append({"role": "user", "content": problem})
    body = {"messages": msgs, "max_tokens": max_tokens, "temperature": temperature, "top_p": top_p}
    if rep_penalty and rep_penalty != 1.0:
        body["repetition_penalty"] = rep_penalty  # vLLM SamplingParams ext: curb degenerate ramble-to-max
    h = {"Content-Type": "application/json"}
    if key:
        h["Authorization"] = f"Bearer {key}"
    models = [m.strip() for m in model.split(",")] if "," in model else [model]
    delay = 4.0
    for attempt in range(retries):
        mdl = models[attempt % len(models)]
        try:
            r = requests.post(url, headers=h, json={**body, "model": mdl}, timeout=timeout, proxies=NOPROXY)
            if r.status_code == 429:
                time.sleep(delay); delay = min(delay * 2, 60); continue
            r.raise_for_status()
            ch = r.json()["choices"][0]; m = ch["message"]
            return {"content": m.get("content") or "", "finish": ch.get("finish_reason")}
        except Exception:
            if attempt == retries - 1:
                return None
            time.sleep(delay); delay = min(delay * 2, 60)
    return None


def load_pool(path):
    df = pd.read_parquet(path)
    def get(row):
        if "prompt" in df.columns and row.get("prompt") is not None:
            user = row["prompt"][0]["content"]
        else:
            user = row["prompt_str"]
        if "reward_model" in df.columns and row.get("reward_model") is not None:
            gt = row["reward_model"]["ground_truth"]
        else:
            gt = row["ground_truth"]
        return user, gt
    return df, get


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--parquet", default="data/decontam/code_rl_clean.parquet")
    ap.add_argument("--url", default=os.environ.get("FLYWHEEL_URL", "http://127.0.0.1:30141/v1/chat/completions"))
    ap.add_argument("--key", default=os.environ.get("FLYWHEEL_KEY", ""))
    ap.add_argument("--model", default=os.environ.get("FLYWHEEL_MODEL", "flywheel-model"))
    ap.add_argument("--system", default="", help="optional system prompt; default none (native RL format)")
    ap.add_argument("--sandbox-url", default="http://127.0.0.1:8080/run_code")
    ap.add_argument("--n-problems", type=int, default=2000)
    ap.add_argument("--n-samples", type=int, default=8)
    ap.add_argument("--max-tokens", type=int, default=30720)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--repetition-penalty", type=float, default=1.0, help=">1.0 curbs degenerate ramble-to-max (e.g. 1.05)")
    ap.add_argument("--max-cases", type=int, default=20)
    ap.add_argument("--timeout", type=int, default=600)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-positives-per-problem", type=int, default=2,
                    help="cap kept positive traces per problem (dedup-ish, avoid over-weighting easy)")
    ap.add_argument("--keep-negatives", action="store_true", help="also dump failed finished samples")
    ap.add_argument("--no-early-stop", action="store_true",
                    help="keep sampling all n even after enough positives (needed for accurate pass-rate)")
    ap.add_argument("--exclude-idx-file", default="", help="JSON list of df indices to skip (e.g. held-out dev)")
    ap.add_argument("--include-idx-file", default="", help="JSON list of df indices to sample ONLY (e.g. frontier subset); still minus exclude")
    ap.add_argument("--shard", default="", help="R/N: split candidate problems across N replicas, this pod takes shard R (disjoint stride). For tp --replicas distributed sampling.")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    random.seed(args.seed)

    df, get = load_pool(args.parquet)
    exclude = set()
    if args.exclude_idx_file:
        exclude = set(json.load(open(args.exclude_idx_file)))
        print(f"[flywheel] excluding {len(exclude)} held-out indices", flush=True)
    if args.include_idx_file:  # frontier sampling: restrict to this subset (minus exclude)
        inc = [int(i) for i in json.load(open(args.include_idx_file))]
        base = [i for i in inc if 0 <= i < len(df) and i not in exclude]
        print(f"[flywheel] frontier mode: {len(base)} candidate problems from {args.include_idx_file}", flush=True)
    else:
        base = [i for i in range(len(df)) if i not in exclude]
    if args.shard:  # distributed: disjoint stride shard for this replica (sort first for determinism)
        r, nsh = (int(x) for x in args.shard.split("/"))
        base = sorted(base)[r::nsh]
        print(f"[flywheel] shard {r}/{nsh}: {len(base)} candidate problems for this replica", flush=True)
    idxs = base
    random.shuffle(idxs); idxs = idxs[:args.n_problems]
    print(f"[flywheel] pool={args.parquet} n_problems={len(idxs)} model={args.model} "
          f"n={args.n_samples} T={args.temperature}", flush=True)

    lock = threading.Lock()
    pos_f = open(out / "positives.jsonl", "w")
    neg_f = open(out / "negatives.jsonl", "w") if args.keep_negatives else None
    pr_f = open(out / "passrate.jsonl", "w")
    st = {"problems": len(idxs), "gens": 0, "stop": 0, "verified": 0, "solved": 0,
          "reason": Counter(), "by_src_solved": Counter(), "by_src_total": Counter()}
    t0 = time.time()

    # FLAT concurrency pool: each (problem, sample) is an independent task. This keeps `workers`
    # generation requests in flight at all times (saturates the GPU), instead of the old design
    # where one thread per problem ran its n samples SEQUENTIALLY (so wall = sum of 8 samples and
    # only ~n_problems requests were ever in flight => GPU under-fed). Early-stop is preserved via a
    # shared per-problem positive count checked at task start.
    prob = {}
    for idx in idxs:
        row = df.iloc[idx]; user, gt = get(row)
        prob[idx] = {"src": row.get("data_source", "?"), "user": user, "gt": gt,
                     "pos": [], "neg": [], "gens": 0, "stop": 0, "passes": 0,
                     "reason": Counter(), "remaining": args.n_samples}
    done_problems = [0]

    def finalize(idx):  # caller holds lock
        s = prob[idx]
        st["by_src_total"][s["src"]] += 1
        st["gens"] += s["gens"]; st["stop"] += s["stop"]; st["verified"] += len(s["pos"])
        st["reason"] += s["reason"]
        if s["passes"] > 0:
            st["solved"] += 1; st["by_src_solved"][s["src"]] += 1
        for rec in s["pos"][:args.max_positives_per_problem]:
            pos_f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        if neg_f is not None:
            for rec in s["neg"]:
                neg_f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        pr_f.write(json.dumps({"src_idx": idx, "data_source": s["src"],
                               "n_samples": s["gens"], "n_stop": s["stop"], "n_pass": s["passes"],
                               "pass_rate": round(s["passes"] / max(1, s["gens"]), 4)}) + "\n")
        pos_f.flush(); pr_f.flush()
        if neg_f is not None:
            neg_f.flush()
        done_problems[0] += 1
        s["pos"] = None; s["neg"] = None  # free memory

    def task(idx, k):
        s = prob[idx]
        with lock:  # early-stop: skip if this problem already has enough positives
            if (not args.no_early_stop) and s["pos"] is not None and \
               len(s["pos"]) >= args.max_positives_per_problem:
                s["remaining"] -= 1
                if s["remaining"] == 0:
                    finalize(idx)
                return
        o = call(args.url, args.key, args.model, s["user"], args.max_tokens,
                 args.temperature, args.top_p, args.timeout, args.system,
                 rep_penalty=args.repetition_penalty)  # slow part, no lock
        rec = None; reason = None; stopped = False; passed = False
        if o is None:
            reason = "api_error"
        elif o["finish"] != "stop":
            reason = "truncated"
        else:
            stopped = True; full = o["content"]
            code, _ = lcb_reward._extract_code(full)
            if not code:
                reason = "no_code"
            else:
                res = lcb_reward.compute_score(s["src"], full, s["gt"], sandbox_url=args.sandbox_url,
                                               timeout=10, max_cases=args.max_cases, parallel=4)
                reason = res.get("reason", "?") if isinstance(res, dict) else "non_dict"
                rec = {"conversations": [{"role": "user", "content": s["user"]},
                                         {"role": "assistant", "content": full}],
                       "data_source": s["src"], "src_idx": int(idx)}
                passed = (reason == "all_passed")
        with lock:
            s["gens"] += 1
            if stopped: s["stop"] += 1
            if reason: s["reason"][reason] += 1
            if rec is not None and s["pos"] is not None:
                (s["pos"] if passed else s["neg"]).append(rec)
                if passed: s["passes"] += 1
            s["remaining"] -= 1
            if s["remaining"] == 0:
                finalize(idx)

    tasks = [(idx, k) for idx in idxs for k in range(args.n_samples)]
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(task, i, k) for i, k in tasks]
        cnt = 0
        for fut in as_completed(futs):
            cnt += 1
            try:
                fut.result()
            except Exception:
                pass
            if cnt % 200 == 0 or cnt == len(tasks):
                with lock:
                    print(f"[flywheel] tasks {cnt}/{len(tasks)} | done_problems={done_problems[0]}/{len(idxs)} "
                          f"solved={st['solved']} verified={st['verified']} | {time.time()-t0:.0f}s", flush=True)
    pos_f.close(); pr_f.close()
    if neg_f is not None:
        neg_f.close()

    summary = {"pool": args.parquet, "problems": st["problems"], "n_samples": args.n_samples,
               "model": args.model, "temperature": args.temperature,
               "gens": st["gens"], "stop": st["stop"],
               "termination_rate": round(st["stop"] / max(1, st["gens"]), 4),
               "verified_positive_traces": st["verified"],
               "solved_problems": st["solved"],
               "solved_problem_rate": round(st["solved"] / max(1, st["problems"]), 4),
               "by_src_solved": dict(st["by_src_solved"]), "by_src_total": dict(st["by_src_total"]),
               "reason_dist": dict(st["reason"]),
               "elapsed_s": round(time.time() - t0, 1),
               "out_positives": str(out / "positives.jsonl")}
    with open(out / "summary.json", "w") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print("\n===== FLYWHEEL SUMMARY =====")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
