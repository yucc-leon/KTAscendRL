import importlib.util, json, requests, pandas as pd
spec=importlib.util.spec_from_file_location("crr","scripts/code_rl_reward.py")
crr=importlib.util.module_from_spec(spec); spec.loader.exec_module(crr)
SB="http://127.0.0.1:8080/run_code"
def run(code,stdin=None):
    p={"code":code,"language":"python","run_timeout":10}
    if stdin is not None: p["stdin"]=stdin
    r=requests.post(SB,json=p,timeout=30).json()
    return r.get("status"), str(r.get("run_result",{}).get("stdout","")), str(r.get("run_result",{}).get("stderr",""))[:150]
cur=pd.read_parquet("data/code_rl_curriculum/train.parquet")
for idx in [2,3]:
    row=cur.iloc[idx]
    s=row["solutions"]; s=s.tolist() if hasattr(s,"tolist") else s
    code,_=crr._extract_code_and_language(s[0] if "```" in str(s[0]) else f"```python\n{s[0]}\n```")
    rm=row["reward_model"]; rm=rm.tolist() if hasattr(rm,"tolist") else rm
    g=json.loads(rm["ground_truth"]) if isinstance(rm["ground_truth"],str) else rm["ground_truth"]
    fn=g["fn_name"]; inp=g["input"][0]; exp=str(g["output"][0])
    print(f"\n===== src={idx} fn={fn} input={inp!r} expect={exp!r} =====")
    # 1) 现有 harness 包装器
    w_cur=crr._build_function_call_wrapper(code, fn, inp)
    st,out,err=run(w_cur); print(f"  [现有包装] status={st} out={out.strip()!r} err={err!r}")
    # 2) 正确解包: fn(*args)
    args=json.loads(inp)
    w_fix=code+f"\nimport json\n_a=json.loads({inp!r})\nprint({fn}(*_a))\n"
    st,out,err=run(w_fix); print(f"  [解包fn(*a)] status={st} out={out.strip()!r}  match_exp={out.strip()==exp.strip()}")
    # 3) 解包 + list包裹输出
    w_fix2=code+f"\nimport json\n_a=json.loads({inp!r})\nprint([{fn}(*_a)])\n"
    st,out,err=run(w_fix2); print(f"  [解包+[]] out={out.strip()!r}  match_exp={out.strip()==exp.strip()}")
