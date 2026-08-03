#!/usr/bin/env python
"""Bridge validation (clean re-run): on dead-hard TRAINING problems (stdin_stdout
only, to avoid the function_call confound; model fails 0/N unprefixed; free
reference solution; 0% LCB overlap), compare baseline / v0-bridge / v1-bridge.

Scoring is the SAME random+strict reward used in TRAINING (code_rl_reward defaults:
random case sample + early_stop) — NOT made deterministic, so the result is
apples-to-apples with what RL actually optimizes. To cut single-shot noise we take
--samples generations per (problem, condition) and report the average pass rate.
Bridges are injected as a privileged <think> prefix (POPE GUIDE_TMPL, prompt-only).
"""
import argparse, importlib.util, json, threading
from concurrent.futures import ThreadPoolExecutor, as_completed
import pandas as pd
import requests

GUIDE_TMPL = ("\n\n--- A correct solution approach begins below. Study this partial reasoning, continue "
              "from where it stops, and produce the COMPLETE solution (full reasoning in <think>...</think> "
              "then the final ```python code```). ---\n<think>\n{prefix}")

_spec = importlib.util.spec_from_file_location("lcb_reward", "scripts/lcb_code_fence_reward.py")
lcb = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(lcb)
_lock = threading.Lock()


def gen(endpoint, model, messages, max_tokens, temp, top_p):
    r = requests.post(f"{endpoint}/chat/completions",
                      json={"model": model, "messages": messages, "max_tokens": max_tokens,
                            "temperature": temp, "top_p": top_p}, timeout=2400)
    r.raise_for_status()
    return r.json()["choices"][0]["message"]["content"] or ""


def passed(sd):
    if not isinstance(sd, dict):
        return float(sd) >= 1.0
    return int(sd.get("total", 0)) > 0 and int(sd.get("passed", 0)) == int(sd.get("total", 0))


def build_msgs(base_msgs, bridge):
    msgs = [dict(m) for m in base_msgs]
    if bridge:
        for m in reversed(msgs):
            if m["role"] == "user":
                m["content"] = m["content"].rstrip() + GUIDE_TMPL.format(prefix=bridge.strip())
                break
    return msgs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--endpoint", default="http://127.0.0.1:30141/v1")
    ap.add_argument("--model", default="bridge-val")
    ap.add_argument("--set", default="data/pope/bridge_validation_clean.jsonl")
    ap.add_argument("--parquet", default="data/code_rl_deadhard/deadhard_clean.parquet")
    ap.add_argument("--sandbox-url", default="http://127.0.0.1:8080/run_code")
    ap.add_argument("--max-tokens", type=int, default=16384)
    ap.add_argument("--temp", type=float, default=0.8)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--n", type=int, default=30)
    ap.add_argument("--samples", type=int, default=3)
    ap.add_argument("--workers", type=int, default=24)
    ap.add_argument("--out", default="logs/bridge_validate_result.jsonl")
    args = ap.parse_args()

    dh = pd.read_parquet(args.parquet)
    rows = [json.loads(l) for l in open(args.set)][: args.n]

    tasks = []  # (idx, cond, base_msgs, bridge, gt, ds, sample_i)
    for row in rows:
        idx = int(row.get("row_idx", row.get("src_idx")))
        pr = dh.iloc[idx]
        po = pr["prompt"]; po = po.tolist() if hasattr(po, "tolist") else po
        base_msgs = [{"role": m["role"], "content": m["content"]} for m in po]
        rm = pr["reward_model"]; rm = rm.tolist() if hasattr(rm, "tolist") else rm
        gt = rm["ground_truth"] if isinstance(rm, dict) else rm
        ds = pr["data_source"]
        conds = [("baseline", None)]
        if row.get("bridge_v0"):
            conds.append(("v0", row["bridge_v0"]))
        if row.get("bridge_v1"):
            conds.append(("v1", row["bridge_v1"]))
        for cond, bridge in conds:
            for si in range(args.samples):
                tasks.append((idx, cond, base_msgs, bridge, gt, ds, si))

    outf = open(args.out, "w")
    # res[cond] = list of pass bools (over problem*sample); solved[cond][idx]=any pass
    res = {"baseline": [], "v0": [], "v1": []}
    solved = {"baseline": {}, "v0": {}, "v1": {}}
    done = 0

    def work(t):
        idx, cond, base_msgs, bridge, gt, ds, si = t
        try:
            out = gen(args.endpoint, args.model, build_msgs(base_msgs, bridge),
                      args.max_tokens, args.temp, args.top_p)
            # SAME random+strict reward as training (no max_cases/early_stop override)
            sc = lcb.compute_score(ds, out, gt, sandbox_url=args.sandbox_url)
            return idx, cond, bool(passed(sc))
        except Exception:
            return idx, cond, None

    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(work, t) for t in tasks]
        for f in as_completed(futs):
            idx, cond, p = f.result()
            done += 1
            with _lock:
                if p is not None:
                    res[cond].append(p)
                    solved[cond][idx] = solved[cond].get(idx, False) or p
                outf.write(json.dumps({"idx": idx, "cond": cond, "pass": p}, ensure_ascii=False) + "\n")
                outf.flush()
            if done % 10 == 0:
                print(f"[{done}/{len(tasks)}]", flush=True)

    print("\n==== CLEAN BRIDGE VALIDATION (stdin_stdout, fixed harness, training-consistent scoring) ====")
    print(f"samples/condition = {args.samples}")
    for cond in ("baseline", "v0", "v1"):
        r = res[cond]
        if not r:
            continue
        n_solved = sum(1 for v in solved[cond].values() if v)
        print(f"  {cond:9s}: 样本通过率 {sum(r)}/{len(r)} = {sum(r)/len(r):.3f} | 解出题数(任一采样) {n_solved}/{len(solved[cond])}")
    # rescued: baseline never solves but v0/v1 does (per problem)
    for cond in ("v0", "v1"):
        resc = sum(1 for i, v in solved[cond].items() if v and not solved["baseline"].get(i, False))
        print(f"  {cond} rescued (baseline 全挂 -> {cond} 解出): {resc}")


if __name__ == "__main__":
    main()
