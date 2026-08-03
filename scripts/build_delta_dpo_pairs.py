#!/usr/bin/env python
"""Delta-learning DPO pairs for治 overthinking: from RL rollout dumps, pair (short+correct ≻ long+wrong)
so the model implicitly learns to converge instead of overthinking-truncating.
Output = ms-swift DPO format: {"messages":[user, assistant=chosen], "rejected_response": rejected}.
Guardrail: main pairs require rejected LONGER than chosen (the delta IS length×correctness);
also mix (long+correct ≻ short+wrong) so it doesn't degenerate into "always shorter".
"""
import json, glob, re, hashlib, random, argparse
from collections import defaultdict

ROLLOUT_GLOBS = [
    "checkpoints/cr8b-rl-pope-step200-0618/rollout_logs/*.jsonl",
    "checkpoints/cr8b-rl-curriculum-step200-0617/rollout_logs/*.jsonl",
]

def clean_prompt(inp):
    s = inp
    if s.startswith("user\n"): s = s[len("user\n"):]
    s = re.sub(r'\nassistant\s*$', '', s)
    return s.strip()

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/delta_dpo/pairs.jsonl")
    ap.add_argument("--cap", type=int, default=40000)
    ap.add_argument("--min-out-chars", type=int, default=200)   # drop garbage-short outputs
    ap.add_argument("--min-delta-chars", type=int, default=2000) # rejected must be clearly longer
    args = ap.parse_args()

    groups = defaultdict(lambda: {"pass": [], "fail": []})
    n_row = 0
    for g in ROLLOUT_GLOBS:
        for f in glob.glob(g):
            for line in open(f):
                try:
                    d = json.loads(line)
                    out = d.get("output") or ""
                    if len(out) < args.min_out_chars: continue
                    p = clean_prompt(d.get("input", ""))
                    if not p: continue
                    key = hashlib.md5(p.encode()).hexdigest()
                    sc = float(d.get("score", 0) or 0)
                    rec = (len(out), out, p)
                    (groups[key]["pass"] if sc > 0 else groups[key]["fail"]).append(rec)
                    n_row += 1
                except Exception:
                    pass

    pairs, seen = [], set()
    n_mixed = n_main = n_anti = 0
    for key, gp in groups.items():
        P = sorted(gp["pass"], key=lambda x: x[0])           # correct, short→long
        F = sorted(gp["fail"], key=lambda x: x[0], reverse=True)  # wrong, long→short
        if not P or not F: continue
        n_mixed += 1
        prompt = P[0][2]
        cshort = P[0]  # shortest correct
        # MAIN: shortest-correct ≻ each of the longest-wrong (up to 3) — strong "converge, don't overthink" signal
        for r in F[:3]:
            if r[0] - cshort[0] >= args.min_delta_chars:
                sig = (key, hash(cshort[1]), hash(r[1]))
                if sig not in seen:
                    seen.add(sig); pairs.append((prompt, cshort[1], r[1])); n_main += 1
        # ANTI-degenerate (~≤20%): MID-length correct ≻ shortest-wrong (correct can be long; don't be sloppy).
        # use mid (not longest) correct so anti doesn't itself reward overthinking.
        if len(P) > 1 and len(F) > 1 and n_anti < (n_main // 4 + 1):
            cmid, rshort = P[len(P) // 2], F[-1]
            sig = (key, hash(cmid[1]), hash(rshort[1]))
            if sig not in seen:
                seen.add(sig); pairs.append((prompt, cmid[1], rshort[1])); n_anti += 1

    random.seed(0); random.shuffle(pairs)
    pairs = pairs[:args.cap]
    import os; os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as w:
        for prompt, chosen, rejected in pairs:
            # ms-swift messages-format DPO wants rejected_messages (full convo), NOT rejected_response
            w.write(json.dumps({
                "messages": [{"role": "user", "content": prompt},
                             {"role": "assistant", "content": chosen}],
                "rejected_messages": [{"role": "user", "content": prompt},
                                      {"role": "assistant", "content": rejected}],
            }, ensure_ascii=False) + "\n")

    print(f"scanned rows={n_row}, problems with both pass&fail={n_mixed}")
    print(f"pairs: main(短对≻长错)={n_main}, anti(长对≻短错)={n_anti}, written={len(pairs)} → {args.out}")

if __name__ == "__main__":
    main()
