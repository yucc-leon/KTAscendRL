import importlib.util, json, requests, pandas as pd
spec=importlib.util.spec_from_file_location("crr","scripts/code_rl_reward.py")
crr=importlib.util.module_from_spec(spec); spec.loader.exec_module(crr)
SB="http://127.0.0.1:8080/run_code"
def sols(row): 
    s=row["solutions"]; s=s.tolist() if hasattr(s,"tolist") else s; return [str(x) for x in (s if isinstance(s,list) else [s])]
def gt(row):
    rm=row["reward_model"]; rm=rm.tolist() if hasattr(rm,"tolist") else rm
    g=rm["ground_truth"] if isinstance(rm,dict) else rm
    return json.loads(g) if isinstance(g,str) else g
def run(code,stdin):
    r=requests.post(SB,json={"code":code,"language":"python","stdin":stdin,"run_timeout":10},timeout=30).json()
    rr=r.get("run_result",{})
    return r.get("status"), rr.get("stdout",""), rr.get("stderr","")
cur=pd.read_parquet("data/code_rl_curriculum/train.parquet")
for idx in [2,3]:
    row=cur.iloc[idx]; g=gt(row)
    code,lang=crr._extract_code_and_language(sols(row)[0] if "```" in sols(row)[0] else f"```python\n{sols(row)[0]}\n```")
    print(f"\n===== learnable src={idx} ({row['data_source']}) type={g.get('type')} fn={g.get('fn_name')} =====")
    print("解前80:",repr(code[:80]))
    ins, outs = g.get("input",[]), g.get("output",[])
    fail=0
    for i,(inp,exp) in enumerate(zip(ins,outs)):
        st,out,err = run(code, inp if isinstance(inp,str) else json.dumps(inp))
        match = str(out).strip()==str(exp).strip()
        if not match:
            fail+=1
            if fail<=2:
                print(f"  [case{i}] status={st} match=False")
                print(f"    input :{repr(str(inp)[:90])}")
                print(f"    expect:{repr(str(exp)[:90])}")
                print(f"    actual:{repr(str(out)[:90])}")
                print(f"    stderr:{repr(str(err)[:120])}")
    print(f"  => {len(ins)-fail}/{len(ins)} cases match")
