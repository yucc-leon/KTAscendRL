import importlib.util, json, requests, pandas as pd, random
spec=importlib.util.spec_from_file_location("crr","scripts/code_rl_reward.py")
crr=importlib.util.module_from_spec(spec); spec.loader.exec_module(crr)
SB="http://127.0.0.1:8080/run_code"
def runcode(code,stdin=None):
    p={"code":code,"language":"python","run_timeout":10}
    if stdin is not None: p["stdin"]=stdin
    r=requests.post(SB,json=p,timeout=30).json()
    return r.get("status"), str(r.get("run_result",{}).get("stdout",""))
df=pd.read_parquet("data/code_rl/train.parquet")
random.seed(0)
fn_probs=[]
for i in random.sample(range(len(df)),1500):
    rm=df.iloc[i]["reward_model"]; rm=rm.tolist() if hasattr(rm,"tolist") else rm
    g=rm["ground_truth"]; g=json.loads(g) if isinstance(g,str) else g
    if isinstance(g,dict) and g.get("type")=="function_call" and g.get("fn_name"):
        fn_probs.append((i,g))
    if len(fn_probs)>=10: break
print(f"取到 {len(fn_probs)} 道 function_call 题\n")
okc=0
for i,g in fn_probs:
    row=df.iloc[i]; s=row["solutions"]; s=s.tolist() if hasattr(s,"tolist") else s
    _rm=row["reward_model"]; _rm=_rm.tolist() if hasattr(_rm,"tolist") else _rm
    _gt=_rm["ground_truth"] if isinstance(_rm,dict) else _rm
    _sol = s[0] if "```" in str(s[0]) else f"```python\n{s[0]}\n```"
    sc=crr.compute_score(row["data_source"], _sol, _gt, sandbox_url=SB, max_cases=5, early_stop_on_fail=True)
    # 直接看 wrapper 实际输出 vs 期望(第一个 case)
    code,_=crr._extract_code_and_language(s[0] if "```" in str(s[0]) else f"```python\n{s[0]}\n```")
    w=crr._build_function_call_wrapper(code, g["fn_name"], g["input"][0])
    st,out=runcode(w); exp=str(g["output"][0])
    p = isinstance(sc,dict) and sc.get("total",0)>0 and sc.get("passed",0)==sc.get("total",0)
    okc+=int(p)
    print(f"src={i} fn={g['fn_name']} score_pass={p} | wrapper: status={st} actual={out.strip()[:50]!r} expect={exp.strip()[:50]!r}")
print(f"\n修复后 function_call 参考解通过: {okc}/{len(fn_probs)}")
