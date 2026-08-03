"""Strict re-verification of SFT teaching traces: re-run each trace's code against
ALL of its test cases (not a 12-sample), keep only traces that pass EVERY case.
Tightens the quality gate so we don't SFT on subtly-wrong code that only passed a
random subset. Reads sft_teach_traces.jsonl, writes sft_teach_traces_strict.jsonl."""
import importlib.util, json, re, os
import pandas as pd
spec=importlib.util.spec_from_file_location("crr","scripts/code_rl_reward.py")
crr=importlib.util.module_from_spec(spec); spec.loader.exec_module(crr)
SB="http://127.0.0.1:8080/run_code"
dh=pd.read_parquet("data/code_rl_deadhard/deadhard_clean.parquet")
def gt_of(i):
    rm=dh.iloc[i]["reward_model"]; rm=rm.tolist() if hasattr(rm,"tolist") else rm
    return rm["ground_truth"] if isinstance(rm,dict) else rm
def ncases(gt):
    g=json.loads(gt) if isinstance(gt,str) else gt
    return len(g.get("input",[])) if isinstance(g,dict) else 0
rows=[json.loads(l) for l in open("data/pope/sft_teach_traces.jsonl")]
out=open("data/pope/sft_teach_traces_strict.jsonl","w")
kept=0; dropped=0
for r in rows:
    i=r["row_idx"]; gt=gt_of(i); nc=ncases(gt)
    code=r["messages"][1]["content"].split("```python",1)[1].rsplit("```",1)[0].strip()
    ds=r["data_source"]
    # run ALL cases, no early stop -> need passed==total over the full set
    sc=crr.compute_score(ds, f"```python\n{code}\n```", gt, sandbox_url=SB,
                         max_cases=max(nc,1), early_stop_on_fail=False)
    full_pass = isinstance(sc,dict) and sc.get("total",0)>0 and sc.get("passed",0)==sc.get("total",0)
    if full_pass:
        kept+=1; out.write(json.dumps(r,ensure_ascii=False)+"\n"); out.flush()
    else:
        dropped+=1
    if (kept+dropped)%50==0:
        print(f"[{kept+dropped}/{len(rows)}] kept={kept} dropped={dropped}",flush=True)
out.close()
print(f"\n=== STRICT RE-VERIFY (全量测例) ===")
print(f"输入 {len(rows)} | 全量过 {kept} ({100*kept/max(len(rows),1):.0f}%) | 剔除(只过子集/全跑挂) {dropped}")
print(f"-> data/pope/sft_teach_traces_strict.jsonl")
