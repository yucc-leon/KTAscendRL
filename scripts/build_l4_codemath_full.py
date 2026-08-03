#!/usr/bin/env python
"""Build a LARGE code+math SFT set from the full StepFun Step-3.5-Flash corpus.

Upgrades over build_l1_codemath_subset.py (which used ~10% of code data, single-turn only):
  - scans ALL chunks (not capped at 20)
  - KEEPS multi-turn conversations (merges reasoning_content into EACH assistant turn)
    -> recovers ~27% multi-turn data, incl. agent-style interactions
  - no per-class cap by default (take everything that qualifies)
Keeps the length cap (<= ~50K chars ~= 14K Qwen3 tokens) so examples are not truncated at the
16K SFT seq length.

Output: conversations-schema jsonl ready for MindSpeed-LLM data_convert (ReasoningTemplate reads
the thought from assistant `content`).
"""
from __future__ import annotations
import argparse, importlib.util, json, sys
from collections import Counter
from pathlib import Path

STEP_DIR = Path("/sharedata/sy/data/Step-3.5-Flash-SFT")
CHUNKS = STEP_DIR / "json" / "general"


def load_classifier():
    spec = importlib.util.spec_from_file_location("classify_tasks", STEP_DIR / "classify_tasks.py")
    m = importlib.util.module_from_spec(spec)
    sys.modules["classify_tasks"] = m
    spec.loader.exec_module(m)
    return m.classify


def valid_roles(convs):
    # must alternate user/assistant starting with user, even length, >=2
    if len(convs) < 2 or len(convs) % 2 != 0:
        return False
    for i, t in enumerate(convs):
        want = "user" if i % 2 == 0 else "assistant"
        if t.get("role") != want:
            return False
    return True


def merge_reasoning(convs):
    """Return new conversations with reasoning_content merged into each assistant turn,
    plus (sum_reasoning_chars, any_code, total_chars)."""
    out = []
    sum_rc = 0
    any_code = False
    total = 0
    for t in convs:
        role = t.get("role")
        ct = (t.get("content") or "").strip()
        if role == "assistant":
            rc = (t.get("reasoning_content") or "").strip()
            sum_rc += len(rc)
            merged = f"<think>\n{rc}\n</think>\n\n{ct}" if rc else ct
            if "```" in ct:
                any_code = True
            total += len(merged)
            out.append({"role": "assistant", "content": merged})
        else:
            total += len(ct)
            out.append({"role": "user", "content": ct})
    return out, sum_rc, any_code, total


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-chunks", type=int, default=0, help="0 = all")
    ap.add_argument("--min-reasoning-chars", type=int, default=300)
    ap.add_argument("--max-chars", type=int, default=50000)
    ap.add_argument("--code-cap", type=int, default=0, help="0 = no cap")
    ap.add_argument("--math-cap", type=int, default=0, help="0 = no cap")
    ap.add_argument("--keep-multiturn", type=int, default=1)
    args = ap.parse_args()

    classify = load_classifier()
    chunks = sorted(CHUNKS.glob("chunk_*.json"))
    if args.max_chunks > 0:
        chunks = chunks[: args.max_chunks]

    kept = {"code": 0, "math_reasoning": 0}
    cap = {"code": args.code_cap, "math_reasoning": args.math_cap}
    turns_hist = Counter()
    scanned = 0
    outp = Path(args.out)
    outp.parent.mkdir(parents=True, exist_ok=True)
    f = open(outp, "w")
    for fp in chunks:
        try:
            data = json.load(open(fp))
        except Exception:
            continue
        for ex in data:
            scanned += 1
            convs = ex.get("conversations", [])
            if not valid_roles(convs):
                continue
            if not args.keep_multiturn and len(convs) != 2:
                continue
            label = classify(ex)
            if label not in kept:
                continue
            if cap[label] and kept[label] >= cap[label]:
                continue
            merged, sum_rc, any_code, total = merge_reasoning(convs)
            if sum_rc < args.min_reasoning_chars:
                continue
            if total > args.max_chars:
                continue
            if label == "code" and not any_code:
                continue
            f.write(json.dumps({"conversations": merged}, ensure_ascii=False) + "\n")
            kept[label] += 1
            turns_hist[len(convs)] += 1
        print(f"  [{fp.name}] scanned={scanned} kept code={kept['code']} math={kept['math_reasoning']}", flush=True)
    f.close()
    print("\n===== BUILD SUMMARY =====")
    print(f"scanned={scanned}  kept_code={kept['code']}  kept_math={kept['math_reasoning']}  total={sum(kept.values())}")
    print(f"turn-count dist: {dict(sorted(turns_hist.items()))}")
    print(f"out: {outp}")


if __name__ == "__main__":
    main()
