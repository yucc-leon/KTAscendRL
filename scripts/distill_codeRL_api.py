#!/usr/bin/env python
"""API-based verified distillation for code SFT data (deliverable: SFT data + RL recipe).

Teacher = OpenAI-compatible API (e.g. qwen3.6-plus, has reasoning_content longCoT).
For each code_rl problem: sample n completions -> keep finish_reason==stop -> verify code
against SandboxFusion tests (reuse lcb_code_fence_reward) -> keep all-passing -> write
conversations-schema SFT jsonl with assistant = "<think>\n{reasoning}\n</think>\n\n{content}".

API-only (no NPU). Concurrency-limited + exponential backoff for 429s.
"""
from __future__ import annotations
import argparse, importlib.util, json, os, random, threading, time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import pandas as pd, requests

_RW = Path(__file__).with_name("lcb_code_fence_reward.py")
_spec = importlib.util.spec_from_file_location("lcb_reward", _RW)
lcb_reward = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(lcb_reward)

NOPROXY = {"http": None, "https": None}


# Two-section prompt: model writes a concise reasoning section then the code; we split and
# reassemble into <think>{reasoning}</think>\n\n{code}. Works with fast non-thinking models
# (gemini-flash-lite) and keeps reasoning short (~1.5K chars) -> short SFT samples, no 16K issues.
TWO_SECTION_SYS = (
    "You are an expert competitive programmer. Respond in EXACTLY two sections:\n"
    "## Reasoning\n(walk through the approach concisely: key insight, algorithm, complexity, edge "
    "cases — a few focused paragraphs)\n"
    "## Solution\n```python\n<complete program: read from stdin, print to stdout, as specified>\n```\n"
    "Do not add anything after the code block.")

_SOL_RE = __import__("re").compile(r"##\s*Solution", __import__("re").IGNORECASE)


def split_two_section(text):
    """-> (reasoning, full_text_for_verification). reasoning='' if no clean split."""
    parts = _SOL_RE.split(text, maxsplit=1)
    if len(parts) != 2:
        return "", text
    reasoning = __import__("re").sub(r"^\s*##\s*Reasoning\s*", "", parts[0], flags=__import__("re").IGNORECASE).strip()
    return reasoning, "## Solution" + parts[1]  # keep code section for fence extraction


def call(url, key, model, problem, max_tokens, temperature, timeout, retries=6):
    msgs = [{"role": "system", "content": TWO_SECTION_SYS}, {"role": "user", "content": problem}]
    body = {"messages": msgs, "max_tokens": max_tokens, "temperature": temperature}
    h = {"Authorization": f"Bearer {key}", "Content-Type": "application/json"}
    # dual-channel fallback: pass "modelA,modelB" to alternate channels on 429/error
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
            return {"content": m.get("content") or "", "reasoning": m.get("reasoning_content") or "",
                    "finish": ch.get("finish_reason")}
        except Exception:
            if attempt == retries - 1:
                return None
            time.sleep(delay); delay = min(delay * 2, 60)
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--parquet", default="data/code_rl/train.parquet")
    ap.add_argument("--url", default=os.environ.get("TEACHER_URL", "http://127.0.0.1:30131/v1/chat/completions"))
    ap.add_argument("--key", default=os.environ.get("TEACHER_KEY", ""))
    ap.add_argument("--model", default=os.environ.get("TEACHER_MODEL", "gemini-3.1-flash-lite-preview"))
    ap.add_argument("--sandbox-url", default="http://127.0.0.1:8080/run_code")
    ap.add_argument("--n-problems", type=int, default=3000)
    ap.add_argument("--n-samples", type=int, default=2)
    ap.add_argument("--max-tokens", type=int, default=6000)
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--max-cases", type=int, default=20)
    ap.add_argument("--timeout", type=int, default=300)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    ap.add_argument("--stats", default="")
    args = ap.parse_args()
    assert args.key, "set --key or TEACHER_KEY"

    df = pd.read_parquet(args.parquet)
    random.seed(args.seed)
    by = defaultdict(list)
    for i in range(len(df)):
        by[df.iloc[i]["data_source"]].append(i)
    per = max(1, args.n_problems // max(1, len(by)))
    idxs = []
    for s, lst in by.items():
        random.shuffle(lst); idxs += lst[:per]
    random.shuffle(idxs); idxs = idxs[:args.n_problems]
    print(f"[distill-api] {len(idxs)} problems, model={args.model}, n={args.n_samples}", flush=True)

    lock = threading.Lock()
    out_f = open(args.out, "w")
    st = {"problems": len(idxs), "gens": 0, "stop": 0, "verified": 0, "solved": 0,
          "reason": Counter(), "by_src_solved": Counter(), "by_src_total": Counter(),
          "vlen": []}
    t0 = time.time()

    def work(idx):
        row = df.iloc[idx]; src = row["data_source"]
        # tolerate both schemas: code_rl (nested prompt/reward_model) and LCB-flat (prompt_str/ground_truth)
        user = row["prompt"][0]["content"] if "prompt" in row and row.get("prompt") is not None else row["prompt_str"]
        gt = row["reward_model"]["ground_truth"] if "reward_model" in row and row.get("reward_model") is not None else row["ground_truth"]
        recs = []; loc = {"gens": 0, "stop": 0, "verified": 0, "reason": Counter(), "vlen": [], "solved": False}
        for _ in range(args.n_samples):
            o = call(args.url, args.key, args.model, user, args.max_tokens, args.temperature, args.timeout)
            loc["gens"] += 1
            if o is None: loc["reason"]["api_error"] += 1; continue
            if o["finish"] != "stop": loc["reason"]["truncated"] += 1; continue
            loc["stop"] += 1
            # two-section: split reasoning from solution; verify the solution section's code
            rc, sol = split_two_section(o["content"])
            if not rc:  # model didn't follow the 2-section format
                loc["reason"]["no_reasoning_section"] += 1; continue
            res = lcb_reward.compute_score(src, sol, gt, sandbox_url=args.sandbox_url,
                                           timeout=10, max_cases=args.max_cases, parallel=4)
            reason = res.get("reason", "?") if isinstance(res, dict) else "non_dict"
            loc["reason"][reason] += 1
            if reason == "all_passed":
                # extract just the code block for a clean assembled trace
                code, _ = lcb_reward._extract_code(sol)
                if not code:
                    loc["reason"]["no_code_after_pass"] += 1; continue
                loc["verified"] += 1; loc["solved"] = True
                asst = f"<think>\n{rc}\n</think>\n\n```python\n{code}\n```"
                loc["vlen"].append(len(asst))
                recs.append({"conversations": [{"role": "user", "content": user},
                                                {"role": "assistant", "content": asst}],
                             "data_source": src, "src_idx": int(idx)})
        return src, loc, recs

    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(work, i): i for i in idxs}
        done = 0
        for fut in as_completed(futs):
            done += 1
            try: src, loc, recs = fut.result()
            except Exception: continue
            with lock:
                st["by_src_total"][src] += 1
                st["gens"] += loc["gens"]; st["stop"] += loc["stop"]; st["verified"] += loc["verified"]
                st["reason"] += loc["reason"]; st["vlen"] += loc["vlen"]
                if loc["solved"]: st["solved"] += 1; st["by_src_solved"][src] += 1
                for rec in recs: out_f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                out_f.flush()
                if done % 25 == 0 or done == len(idxs):
                    print(f"[distill-api] {done}/{len(idxs)} | solved_prob={st['solved']} "
                          f"verified={st['verified']} stop={st['stop']}/{st['gens']} | {time.time()-t0:.0f}s", flush=True)
    out_f.close()
    vl = sorted(st["vlen"])
    summary = {"problems": st["problems"], "n_samples": args.n_samples, "model": args.model,
               "gens": st["gens"], "stop": st["stop"],
               "termination_rate": round(st["stop"]/max(1, st["gens"]), 4),
               "verified_traces": st["verified"],
               "verified_rate_of_gens": round(st["verified"]/max(1, st["gens"]), 4),
               "solved_problems": st["solved"],
               "solved_problem_rate": round(st["solved"]/max(1, st["problems"]), 4),
               "by_src_solved": dict(st["by_src_solved"]), "by_src_total": dict(st["by_src_total"]),
               "reason_dist": dict(st["reason"]),
               "verified_char_len": {"n": len(vl), "p50": vl[len(vl)//2] if vl else 0,
                                     "p90": vl[int(len(vl)*.9)] if vl else 0, "max": vl[-1] if vl else 0},
               "elapsed_s": round(time.time()-t0, 1), "out": args.out}
    print("\n===== DISTILL-API SUMMARY =====")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    if args.stats: json.dump(summary, open(args.stats, "w"), ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
