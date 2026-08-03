"""Verified per-extraction-variant pass@1 for the base Qwen3-8B v6 run.

Uses the official codegen_metrics (all-test-cases must pass). Run as a FILE
(not stdin) so codegen_metrics' spawn-based multiprocessing can re-import main.
"""
import sys, re, statistics, importlib.util
from pathlib import Path


def main():
    spec = importlib.util.spec_from_file_location("rs", "scripts/rescore_lcb_extraction_variants.py")
    rs = importlib.util.module_from_spec(spec)
    sys.modules["rs"] = rs
    spec.loader.exec_module(rs)

    run = Path("eval_results/diag_pilot100_fullv6/qwen3-8b-base/"
               "lcb_qwen3-8b-base_official_v6_20250201_20250531_0607_1702")
    pred = rs.read_jsonl(rs.find_single_file(run, "predictions/*/live_code_bench_*.jsonl"))
    rev = rs.read_jsonl(rs.find_single_file(run, "reviews/*/live_code_bench_*.jsonl"))
    pbi = {int(r["index"]): r for r in pred}
    rbi = {int(r["index"]): r for r in rev}
    idx = sorted(set(pbi) & set(rbi))
    refs = rs.load_dataset_samples(run, idx)

    CB = re.compile(r"```(?:python|py)?\s*\n(.*?)\n```", re.DOTALL | re.IGNORECASE)

    def raw(i):
        r = pbi[i]
        for k in ("prediction", "response", "gen", "content"):
            if r.get(k):
                return str(r[k])
        return ""

    def blocks(i):
        return [b.strip() for b in CB.findall(raw(i)) if b.strip()]

    nb = [len(blocks(i)) for i in idx]
    print("n:", len(idx), "avg blocks:", round(statistics.mean(nb), 2),
          ">1 block:", sum(b > 1 for b in nb), "0 block:", sum(b == 0 for b in nb))

    variants = {
        "official_extracted": lambda i: rs.official_extracted(rbi[i]),
        "first_block": lambda i: (blocks(i)[0] if blocks(i) else ""),
        "last_block": lambda i: (blocks(i)[-1] if blocks(i) else ""),
        "first_solution": lambda i: rs.first_solution_block(blocks(i)),
    }
    for name, fn in variants.items():
        preds = {i: fn(i) for i in idx}
        vs = rs.evaluate_variant(idx, refs, preds, timeout=12, debug=False)
        print(f"{name:20s} pass@1 = {vs.score}")


if __name__ == "__main__":
    main()
