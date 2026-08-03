"""Pass-1 quality gate: for dead-hard (stdin_stdout) problems, find a Py3 reference
solution that actually PASSES the test cases via the FIXED harness. Reports yield
(how many problems have a verifiable-correct reference) and dumps (problem, code).
Only problems passing this gate are eligible to become SFT traces."""
import importlib.util, json, re
import pandas as pd
spec=importlib.util.spec_from_file_location("crr","scripts/code_rl_reward.py")
crr=importlib.util.module_from_spec(spec); spec.loader.exec_module(crr)
SB="http://127.0.0.1:8080/run_code"
PY2=re.compile(r"\braw_input\b|\bxrange\b|\bprint\s+[^(]|\.iteritems\(|\.has_key\(")
def sols(row):
    s=row["solutions"]; s=s.tolist() if hasattr(s,"tolist") else s
    return [str(x) for x in (s if isinstance(s,list) else [s])]
def extract(s): 
    m=re.search(r"```(?:python)?\s*\n(.*?)\n```",s,re.DOTALL); return m.group(1) if m else s
def gt_of(row):
    rm=row["reward_model"]; rm=rm.tolist() if hasattr(rm,"tolist") else rm
    return rm["ground_truth"] if isinstance(rm,dict) else rm
N=int(__import__("os").environ.get("N","150"))
dh=pd.read_parquet("data/code_rl_deadhard/deadhard_clean.parquet")
out=open("data/pope/sft_pass1_verified.jsonl","w")
ok=0; py2_only=0; tried=0
for i in range(min(N,len(dh))):
    row=dh.iloc[i]; gt=gt_of(row); tried+=1
    passing=None; had_py3=False
    for raw in sols(row)[:5]:
        code=extract(raw)
        if PY2.search(code): continue
        had_py3=True
        sc=crr.compute_score(row["data_source"], f"```python\n{code}\n```", gt, sandbox_url=SB, max_cases=12, early_stop_on_fail=True)
        if isinstance(sc,dict) and sc.get("total",0)>0 and sc.get("passed",0)==sc.get("total",0):
            passing=code; break
    if passing:
        ok+=1
        prompt=row["prompt"]; prompt=prompt.tolist() if hasattr(prompt,"tolist") else prompt
        out.write(json.dumps({"row_idx":i,"data_source":row["data_source"],
            "prompt":prompt[0]["content"] if isinstance(prompt,list) else prompt,
            "code":passing},ensure_ascii=False)+"\n"); out.flush()
    elif not had_py3:
        py2_only+=1
    if tried%25==0: print(f"[{tried}/{N}] verified={ok} py2only={py2_only}",flush=True)
out.close()
print(f"\n=== PASS-1 质量门 ===")
print(f"试 {tried} 题 | 有可验证正确 Py3 参考解: {ok} ({100*ok/tried:.0f}%) | 全是 Py2: {py2_only}")
print(f"-> data/pope/sft_pass1_verified.jsonl")
