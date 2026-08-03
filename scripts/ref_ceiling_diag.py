import importlib.util, json, pandas as pd
spec=importlib.util.spec_from_file_location("crr","scripts/code_rl_reward.py")
crr=importlib.util.module_from_spec(spec); spec.loader.exec_module(crr)
SB="http://127.0.0.1:8080/run_code"
def first_sol(row):
    s=row["solutions"]; s=s.tolist() if hasattr(s,"tolist") else s
    s=s if isinstance(s,list) else [s]
    return [str(x) for x in s[:3]]
def gt_of(row):
    rm=row["reward_model"]; rm=rm.tolist() if hasattr(rm,"tolist") else rm
    return rm["ground_truth"] if isinstance(rm,dict) else rm
def test(tag, df, idxs):
    ok=0
    for i in idxs:
        row=df.iloc[i]; gt=gt_of(row)
        best=None
        for ref in first_sol(row):
            sol = ref if "```" in ref else f"```python\n{ref}\n```"
            r=crr.compute_score(row["data_source"], sol, gt, sandbox_url=SB, max_cases=8, early_stop_on_fail=True)
            if isinstance(r,dict) and r.get("total",0)>0 and r.get("passed",0)==r.get("total",0): best=r; break
            best=best or r
        p = isinstance(best,dict) and best.get("total",0)>0 and best.get("passed",0)==best.get("total",0)
        ok+=int(p)
        print(f"  {tag} src={i} pass={p} {best.get('passed')}/{best.get('total')}")
    print(f"=> {tag}: {ok}/{len(idxs)}")
print("### LEARNABLE 对照 ###")
cur=pd.read_parquet("data/code_rl_curriculum/train.parquet"); test("learn", cur, range(5))
print("### DEAD-HARD ###")
dh=pd.read_parquet("data/code_rl_deadhard/deadhard_expanded.parquet"); test("dead", dh, range(5))
print("\n### 原始 sandbox 报错(dead src=0 第一条解)###")
row=dh.iloc[0]; ref=first_sol(row)[0]; sol=ref if "```" in ref else f"```python\n{ref}\n```"
import scripts as _  # noop
code,lang=crr._extract_code_and_language(sol)
print("抽到代码前120:",repr(code[:120]),"| lang:",lang)
import requests
gt=json.loads(gt_of(row)) if isinstance(gt_of(row),str) else gt_of(row)
inp=gt["input"][0]
resp=requests.post(SB,json={"code":code,"language":"python","stdin":inp,"run_timeout":10},timeout=30).json()
print("sandbox status:",resp.get("status"))
print("stdout:",repr(str(resp.get("run_result",{}).get("stdout",""))[:120]))
print("stderr:",repr(str(resp.get("run_result",{}).get("stderr",""))[:200]))
print("expected:",repr(str(gt["output"][0])[:120]))
