"""Build an L1 code+math longCoT cold-start subset from Step-3.5-Flash-SFT.

Filters (quality gate for clean think->answer cold-start):
  - task label in {code, math_reasoning} via the dataset's own classify_tasks.classify
  - single-turn: exactly 1 user + 1 assistant
  - assistant has non-empty reasoning_content (the longCoT signal)
  - full rendered length within budget (no truncation at SFT seq-len)
  - code samples: assistant content contains a fenced code block

Writes a JSON list (conversations schema) ready for MindSpeed-LLM data_convert.
Usage:
  python build_l1_codemath_subset.py --n 2000 --code-frac 0.7 \
      --max-chars 50000 --out data/coderl_l1_codemath_2k/raw.json
"""
from __future__ import annotations
import argparse, json, importlib.util, sys
from pathlib import Path

STEP_DIR = Path("/sharedata/sy/data/Step-3.5-Flash-SFT")
CHUNKS = STEP_DIR / "json" / "general"


def load_classifier():
    spec = importlib.util.spec_from_file_location("classify_tasks", STEP_DIR / "classify_tasks.py")
    m = importlib.util.module_from_spec(spec)
    sys.modules["classify_tasks"] = m
    spec.loader.exec_module(m)
    return m.classify


def assistant_turn(convs):
    a = [t for t in convs if t.get("role") == "assistant"]
    return a[0] if a else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=2000)
    ap.add_argument("--code-frac", type=float, default=0.7)
    ap.add_argument("--min-reasoning-chars", type=int, default=300)
    ap.add_argument("--max-chars", type=int, default=50000, help="approx <= ~14K Qwen3 tokens")
    ap.add_argument("--max-chunks", type=int, default=20)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    classify = load_classifier()
    n_code_target = int(args.n * args.code_frac)
    n_math_target = args.n - n_code_target
    kept = {"code": [], "math_reasoning": []}
    seen = scanned = 0

    chunks = sorted(CHUNKS.glob("chunk_*.json"))[: args.max_chunks]
    for fp in chunks:
        if len(kept["code"]) >= n_code_target and len(kept["math_reasoning"]) >= n_math_target:
            break
        data = json.load(open(fp))
        for ex in data:
            scanned += 1
            convs = ex.get("conversations", [])
            if len(convs) != 2 or convs[0].get("role") != "user" or convs[1].get("role") != "assistant":
                continue
            label = classify(ex)
            if label not in kept:
                continue
            if len(kept[label]) >= (n_code_target if label == "code" else n_math_target):
                continue
            a = assistant_turn(convs)
            rc = (a.get("reasoning_content") or "").strip()
            ct = (a.get("content") or "").strip()
            if len(rc) < args.min_reasoning_chars or not ct:
                continue
            total_chars = len(convs[0].get("content", "")) + len(rc) + len(ct)
            if total_chars > args.max_chars:
                continue
            if label == "code" and "```" not in ct:
                continue
            kept[label].append(ex)
        seen += len(data)

    out_list = kept["code"] + kept["math_reasoning"]
    # MindSpeed-LLM ReasoningTemplate reads the thought from assistant `content`
    # (it does NOT read a separate reasoning_content field). So merge the CoT into
    # content as `<think>\n{reasoning}\n</think>\n\n{answer}` and drop the side field.
    merged = []
    for ex in out_list:
        convs = []
        for t in ex["conversations"]:
            t = dict(t)
            if t.get("role") == "assistant":
                rc = (t.pop("reasoning_content", "") or "").strip()
                ct = (t.get("content") or "").strip()
                t["content"] = f"<think>\n{rc}\n</think>\n\n{ct}" if rc else ct
            else:
                t.pop("reasoning_content", None)
            convs.append({"role": t["role"], "content": t["content"]})
        merged.append({"conversations": convs})
    outp = Path(args.out)
    outp.parent.mkdir(parents=True, exist_ok=True)
    with open(outp, "w") as f:
        for ex in merged:
            f.write(json.dumps(ex, ensure_ascii=False) + "\n")
    print(f"scanned_examples={scanned} chunks_used={len(chunks)}")
    print(f"kept code={len(kept['code'])} math={len(kept['math_reasoning'])} total={len(merged)}")
    print(f"wrote {outp} (jsonl, reasoning merged into content)")


if __name__ == "__main__":
    main()
