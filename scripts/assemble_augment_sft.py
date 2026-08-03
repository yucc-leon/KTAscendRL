#!/usr/bin/env python
"""Assemble the augmentation SFT corpus from one or more augA-style jsonl files
(each line: {"conversations":[{role:user},{role:assistant}], data_source, src_idx, angle, difficulty}).

- merges all inputs
- drops exact-duplicate assistant traces and trivially-short ones
- light quality gate: assistant must contain a <think>...</think> block AND a ```python fenced block
- writes a single conversations jsonl ready for preprocess_distill_sft.sh
- prints a stats report (counts by source/difficulty/angle, assistant char-length percentiles)
"""
import argparse, json, re
from collections import Counter

THINK = re.compile(r"<think>.*?</think>", re.DOTALL)
PYFENCE = re.compile(r"```python\s*\n.*?\n```", re.DOTALL)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--inputs", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--min-chars", type=int, default=200)
    args = ap.parse_args()

    seen = set()
    kept = []
    stat = {"in": 0, "dup": 0, "no_think": 0, "no_code": 0, "too_short": 0,
            "by_src": Counter(), "by_diff": Counter(), "by_angle": Counter(), "alen": []}
    for fn in args.inputs:
        for l in open(fn):
            l = l.strip()
            if not l:
                continue
            r = json.loads(l)
            stat["in"] += 1
            conv = r.get("conversations") or []
            asst = next((m["content"] for m in conv if m.get("role") == "assistant"), "")
            if len(asst) < args.min_chars:
                stat["too_short"] += 1; continue
            if not THINK.search(asst):
                stat["no_think"] += 1; continue
            if not PYFENCE.search(asst):
                stat["no_code"] += 1; continue
            key = asst.strip()
            if key in seen:
                stat["dup"] += 1; continue
            seen.add(key)
            kept.append(r)
            stat["by_src"][r.get("data_source", "?")] += 1
            stat["by_diff"][r.get("difficulty", "?")] += 1
            stat["by_angle"][r.get("angle", "?")] += 1
            stat["alen"].append(len(asst))

    with open(args.out, "w") as f:
        for r in kept:
            # write only the fields preprocess needs (conversations); keep meta for traceability
            f.write(json.dumps({"conversations": r["conversations"]}, ensure_ascii=False) + "\n")

    al = sorted(stat["alen"])
    def pct(p): return al[int(len(al) * p)] if al else 0
    print(f"assembled {len(kept)}/{stat['in']} traces -> {args.out}")
    print(f"  dropped: dup={stat['dup']} no_think={stat['no_think']} no_code={stat['no_code']} too_short={stat['too_short']}")
    print("  by_source:", dict(stat["by_src"]))
    print("  by_difficulty:", dict(stat["by_diff"]))
    print("  by_angle:", dict(stat["by_angle"]))
    print(f"  assistant chars: p50={pct(.5)} p90={pct(.9)} max={al[-1] if al else 0}")


if __name__ == "__main__":
    main()
