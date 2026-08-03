#!/usr/bin/env python
"""Augmentation A: multi-approach + skill-scaffold traces from a strong teacher (verified).

For each problem, ask the teacher for K solutions from DIFFERENT angles, each starting with a
'## Skill Analysis' (problem type + key technique + why) then a scaffolded solution. Verify each
code block against the problem's tests; keep all-passing. Assembles <think>{analysis+reasoning}
</think>\n\n{code}. Teaches skill decomposition + multiple solution paths, not rote answers.
"""
from __future__ import annotations
import argparse, importlib.util, json, re, time, threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import pandas as pd, requests

_RW = Path(__file__).with_name("lcb_code_fence_reward.py")
_spec = importlib.util.spec_from_file_location("lcb_reward", _RW); lcb = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(lcb)
NOPROXY = {"http": None, "https": None}

ANGLES = [
    ("direct", "Give the CLEAREST, most direct correct solution a strong contestant would write first."),
    ("efficient", "Give the most TIME/SPACE-EFFICIENT solution, even if it needs a cleverer algorithm or data structure."),
    ("alternative", "Give an ALTERNATIVE approach that uses a DIFFERENT algorithm/data structure than the most obvious one (e.g. if the obvious is DP, try greedy/binary-search/etc. if valid)."),
]
SYS = ("You are a competitive-programming coach. {angle}\n\n"
       "Respond in EXACTLY two sections:\n"
       "## Skill Analysis\n(2-4 sentences: what TYPE of problem this is, the KEY technique(s) it requires, "
       "and WHY they apply — frame it as a transferable skill, not specific to this problem)\n"
       "## Solution\n(brief reasoning: approach, complexity, edge cases; then ONE ```python code block that "
       "reads stdin and prints stdout)\nNothing after the code block.")
_SOL = re.compile(r"##\s*Solution", re.I)


def call(url, key, model, sysmsg, problem, max_tokens, timeout, retries=5):
    h = {"Authorization": f"Bearer {key}", "Content-Type": "application/json"}
    body = {"model": model, "messages": [{"role": "system", "content": sysmsg},
            {"role": "user", "content": problem}], "max_tokens": max_tokens, "temperature": 0.8}
    delay = 4.0
    for a in range(retries):
        try:
            r = requests.post(url, headers=h, json=body, timeout=timeout, proxies=NOPROXY)
            if r.status_code == 429: time.sleep(delay); delay = min(delay*2, 60); continue
            r.raise_for_status(); ch = r.json()["choices"][0]
            return ch["message"].get("content") or "", ch.get("finish_reason")
        except Exception:
            if a == retries-1: return None, None
            time.sleep(delay); delay = min(delay*2, 60)
    return None, None


def split(text):
    p = _SOL.split(text, maxsplit=1)
    if len(p) != 2: return "", text
    return re.sub(r"^\s*##\s*Skill Analysis\s*", "", p[0], flags=re.I).strip(), "## Solution" + p[1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--parquet", default="data/lcb_v13_distill/train.parquet")
    ap.add_argument("--url", default="http://127.0.0.1:30131/v1/chat/completions")
    ap.add_argument("--key", required=True)
    ap.add_argument("--model", default="gemini-3.1-pro-preview")
    ap.add_argument("--sandbox-url", default="http://127.0.0.1:8080/run_code")
    ap.add_argument("--n-problems", type=int, default=5)
    ap.add_argument("--prefer-hard", action="store_true")
    ap.add_argument("--max-tokens", type=int, default=12000)
    ap.add_argument("--timeout", type=int, default=400)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    df = pd.read_parquet(args.parquet)
    idxs = list(range(len(df)))
    if args.prefer_hard:
        idxs = [i for i in idxs if df.iloc[i].get("difficulty") == "hard"] + [i for i in idxs if df.iloc[i].get("difficulty") != "hard"]
    idxs = idxs[:args.n_problems]
    print(f"[augA] {len(idxs)} problems x {len(ANGLES)} angles, model={args.model}", flush=True)

    lock = threading.Lock(); out_f = open(args.out, "w")
    stat = {"calls": 0, "verified": 0, "by_angle": {}}

    def work(idx, angle_key, angle_txt):
        row = df.iloc[idx]
        user = row["prompt_str"] if "prompt_str" in row else row["prompt"][0]["content"]
        gt = row["ground_truth"] if "ground_truth" in row else row["reward_model"]["ground_truth"]
        c, fin = call(args.url, args.key, args.model, SYS.format(angle=angle_txt), user, args.max_tokens, args.timeout)
        if c is None or fin != "stop": return (idx, angle_key, "api_or_trunc", None)
        analysis, sol = split(c)
        if not analysis: return (idx, angle_key, "no_format", None)
        res = lcb.compute_score(row.get("data_source", "lcb_v13"), sol, gt, sandbox_url=args.sandbox_url, timeout=10, max_cases=12, parallel=4)
        if not (isinstance(res, dict) and res.get("reason") == "all_passed"):
            return (idx, angle_key, res.get("reason", "?") if isinstance(res, dict) else "fail", None)
        code, _ = lcb._extract_code(sol)
        if not code: return (idx, angle_key, "no_code", None)
        asst = f"<think>\n{analysis}\n\n{sol.split('```')[0].replace('## Solution','').strip()}\n</think>\n\n```python\n{code}\n```"
        return (idx, angle_key, "all_passed", {"conversations": [{"role": "user", "content": user}, {"role": "assistant", "content": asst}],
                "data_source": "lcb_v13_augA", "src_idx": int(idx), "angle": angle_key, "difficulty": row.get("difficulty", "")})

    jobs = [(i, k, t) for i in idxs for k, t in ANGLES]
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(work, i, k, t) for i, k, t in jobs]
        for f in as_completed(futs):
            idx, ak, reason, rec = f.result()
            with lock:
                stat["calls"] += 1; stat["by_angle"].setdefault(ak, [0, 0]); stat["by_angle"][ak][1] += 1
                if rec: stat["verified"] += 1; stat["by_angle"][ak][0] += 1; out_f.write(json.dumps(rec, ensure_ascii=False)+"\n"); out_f.flush()
                print(f"[augA] prob{idx} {ak}: {reason}", flush=True)
    out_f.close()
    print(f"\n[augA] DONE verified {stat['verified']}/{stat['calls']} -> {args.out}")
    print("by angle (pass/total):", {k: f"{v[0]}/{v[1]}" for k, v in stat["by_angle"].items()})


if __name__ == "__main__":
    main()
