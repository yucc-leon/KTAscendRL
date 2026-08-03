"""Verified-distillation for TEACHING solving ability (not memorization).
Test cases = oracle. Produce clean SFT traces: <think> crisp solving derivation </think>
+ test-case-VERIFIED code. Path A: teacher solves fresh (authentic CoT). Path B: teacher
repairs scraped ref -> verify -> regenerate a SOLVING CoT grounded on the verified code.
Quality gates (teaching-oriented): require <think>+code; reasoning length in bounds
(reject rambling/overthinking and empty); no code leak inside <think>; dedup; track
algorithm/source diversity. CPU only (flash-lite API + sandbox)."""
import importlib.util, json, os, re, threading, hashlib
from concurrent.futures import ThreadPoolExecutor, as_completed
import pandas as pd, requests
spec=importlib.util.spec_from_file_location("crr","scripts/code_rl_reward.py")
crr=importlib.util.module_from_spec(spec); spec.loader.exec_module(crr)
SB="http://127.0.0.1:8080/run_code"; KEY=open(".teacher_key").read().strip()
URL="http://127.0.0.1:30131/v1/chat/completions"; MODEL=os.environ.get("TEACHER","gemini-3.1-flash-lite-preview")
NP={"http":None,"https":None}
def ask(sysp,usr,mx=4096):
    body={"model":MODEL,"messages":[{"role":"system","content":sysp},{"role":"user","content":usr}],"max_tokens":mx,"temperature":0.7}
    for _ in range(3):
        try:
            r=requests.post(URL,headers={"Authorization":f"Bearer {KEY}"},json=body,timeout=240,proxies=NP)
            if r.status_code==200: return r.json()["choices"][0]["message"]["content"] or ""
        except: pass
    return ""
def code_of(t):
    m=re.findall(r"```(?:python)?\s*\n(.*?)\n```",t,re.DOTALL); return m[-1] if m else None
def think_of(t):
    m=re.search(r"<think>(.*?)</think>",t,re.DOTALL); return m.group(1).strip() if m else None
def verify(ds,code,gt):
    if not code: return False
    sc=crr.compute_score(ds, f"```python\n{code}\n```", gt, sandbox_url=SB, max_cases=int(os.environ.get("MAXCASES","60")), early_stop_on_fail=True)
    return isinstance(sc,dict) and sc.get("total",0)>0 and sc.get("passed",0)==sc.get("total",0)
def sols(row):
    s=row["solutions"]; s=s.tolist() if hasattr(s,"tolist") else s; return [str(x) for x in (s if isinstance(s,list) else [s])]
def getq(row):
    p=row["prompt"]; p=p.tolist() if hasattr(p,"tolist") else p; return p[0]["content"] if isinstance(p,list) else p
def gt_of(row):
    rm=row["reward_model"]; rm=rm.tolist() if hasattr(rm,"tolist") else rm; return rm["ground_truth"] if isinstance(rm,dict) else rm
SOLVE_SYS=("You are an expert competitive programmer. Solve the problem in Python 3. Reason CONCISELY and "
 "decisively inside <think> </think>: the key observation, the algorithm/data structure, why it is correct, "
 "complexity, edge cases — like an expert who already sees the path. Do NOT ramble, backtrack, or second-guess. "
 "Then give the FINAL solution as one ```python ... ``` block reading stdin / printing stdout as specified.")
REPAIR_SYS=("Given a PROBLEM and a BROKEN reference solution (maybe Python 2 or buggy), output a CORRECTED complete "
 "Python 3 solution as one ```python ... ``` block (reads stdin, prints stdout as specified). Brief <think> only.")
COT_SYS=("You are given a competitive-programming PROBLEM and a VERIFIED-CORRECT Python 3 solution. Write the expert's "
 "CONCISE first-person solving reasoning that leads to this solution: key observation, algorithm/data structure, why "
 "correct, complexity, edge cases. Decisive, no rambling/backtracking. Output ONLY the reasoning text, no code/fences. ~120-250 words.")
def qc_think(th):  # teaching quality gate on reasoning
    if not th: return False
    n=len(th)
    if n<150 or n>9000: return False           # too empty / too rambling
    if "```" in th: return False                # code leaked into reasoning
    doubt=len(re.findall(r"\b(wait|actually|hmm|let me reconsider|on second thought|but wait)\b",th,re.I))
    if doubt> n/400: return False               # overthinking-style density -> don't teach the habit
    return True
N=int(os.environ.get("N","1000")); SRC=os.environ.get("SRC","data/code_rl_deadhard/deadhard_clean.parquet")
dh=pd.read_parquet(SRC)
lock=threading.Lock(); st={"A":0,"B":0,"none":0,"qc_drop":0}; seen=set(); OUTF=os.environ.get("OUTFILE","data/pope/sft_teach_traces.jsonl"); outf=open(OUTF,"w")
def work(i):
    row=dh.iloc[i]; q=getq(row); gt=gt_of(row); ds=row["data_source"]
    a=ask(SOLVE_SYS,q[:6000]); ca=code_of(a); tha=think_of(a)
    if verify(ds,ca,gt) and qc_think(tha): return i,"A",tha,ca,ds
    ref=sols(row)[0][:4000]; b=ask(REPAIR_SYS,f"PROBLEM:\n{q[:5000]}\n\nBROKEN SOLUTION:\n{ref}"); cb=code_of(b)
    if verify(ds,cb,gt):
        cot=ask(COT_SYS,f"PROBLEM:\n{q[:5000]}\n\nVERIFIED-CORRECT SOLUTION:\n```python\n{cb}\n```")
        if qc_think(cot): return i,"B",cot,cb,ds
    return i,"none",None,None,ds
with ThreadPoolExecutor(max_workers=12) as ex:
    for f in as_completed([ex.submit(work,i) for i in range(min(N,len(dh)))]):
        i,path,think,code,ds=f.result()
        with lock:
            tot=st["A"]+st["B"]+st["none"]+1 if path=="none" else None
            if path=="none": st["none"]+=1
            else:
                h=hashlib.md5((code or "").encode()).hexdigest()
                if h in seen: st["qc_drop"]+=1
                else:
                    seen.add(h); st[path]+=1
                    asst=f"<think>\n{think}\n</think>\n\n```python\n{code}\n```"
                    outf.write(json.dumps({"row_idx":i,"path":path,"data_source":ds,
                        "messages":[{"role":"user","content":getq(dh.iloc[i])},{"role":"assistant","content":asst}]},ensure_ascii=False)+"\n"); outf.flush()
            done=st["A"]+st["B"]+st["none"]+st["qc_drop"]
            if done%50==0: print(f"[{done}/{N}] A={st['A']} B={st['B']} none={st['none']} qcdrop={st['qc_drop']}",flush=True)
outf.close()
import collections
src=collections.Counter()
for l in open(OUTF): src[json.loads(l)["data_source"]]+=1
tot=st["A"]+st["B"]+st["none"]+st["qc_drop"]
print(f"\n=== SFT-TEACH TRACES (teacher={MODEL}) ===")
print(f"题 {tot} | A解出 {st['A']} | B修复 {st['B']} | 干净trace {st['A']+st['B']} | none {st['none']} | qc/dup剔除 {st['qc_drop']}")
print(f"来源多样性: {dict(src)} -> "+OUTF)
