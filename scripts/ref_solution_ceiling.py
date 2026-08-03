#!/usr/bin/env python
"""Ceiling control: do the dead-hard problems' OWN reference solutions pass our
sandbox/reward harness? If a known-correct reference fails, the test harness or
test-case format is broken and the whole 'dead-hard' + bridge experiment is
confounded. If references pass ~all, then the bridge result (model still fails
given the correct approach) reflects a genuine reason->code capability gap.
"""
import argparse, importlib.util, json
import pandas as pd

_spec = importlib.util.spec_from_file_location("lcb_reward", "scripts/lcb_code_fence_reward.py")
lcb = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(lcb)


def passed(sd):
    if not isinstance(sd, dict):
        return float(sd) >= 1.0
    return int(sd.get("total", 0)) > 0 and int(sd.get("passed", 0)) == int(sd.get("total", 0))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", default="data/pope/bridge_validation_set.jsonl")
    ap.add_argument("--parquet", default="data/code_rl_deadhard/deadhard_expanded.parquet")
    ap.add_argument("--sandbox-url", default="http://127.0.0.1:8080/run_code")
    ap.add_argument("--n", type=int, default=30)
    args = ap.parse_args()
    dh = pd.read_parquet(args.parquet)
    rows = [json.loads(l) for l in open(args.set)][: args.n]
    ok = 0; n = 0
    for row in rows:
        idx = int(row["src_idx"]); pr = dh.iloc[idx]
        rm = pr["reward_model"]; rm = rm.tolist() if hasattr(rm, "tolist") else rm
        gt = rm["ground_truth"] if isinstance(rm, dict) else rm
        ds = pr["data_source"]
        # try up to K reference solutions; a problem "ref-passes" if ANY of them passes.
        # solutions[] often already contain ```python fences (pass as-is, don't double-wrap)
        # and are a Py2/Py3 mix (some will fail on a Py3 sandbox -> try several).
        sols = pr["solutions"]; sols = sols.tolist() if hasattr(sols, "tolist") else sols
        sols = sols if isinstance(sols, list) else [sols]
        best = None; best_p = False
        for ref in sols[:5]:
            ref = str(ref)
            sol_str = ref if "```" in ref else f"```python\n{ref}\n```"
            try:
                sc = lcb.compute_score(ds, sol_str, gt, sandbox_url=args.sandbox_url)
            except Exception as e:
                print(f"src={idx} ERROR {str(e)[:80]}", flush=True); continue
            if best is None:
                best = sc
            if passed(sc):
                best = sc; best_p = True; break
        n += 1; ok += int(best_p)
        pp = best.get("passed") if isinstance(best, dict) else best
        tt = best.get("total") if isinstance(best, dict) else "?"
        print(f"src={idx} {ds} ref_pass={best_p} best={pp}/{tt} (tried {min(len(sols),5)} sols)", flush=True)
    print(f"\n==== REFERENCE-SOLUTION CEILING ====")
    print(f"参考解通过 harness: {ok}/{n} = {ok/max(n,1):.3f}")
    print("(若≈1.0 -> harness OK, 模型是真写不对; 若明显<1 -> harness/测例有问题)")


if __name__ == "__main__":
    main()
