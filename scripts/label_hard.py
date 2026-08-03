"""Identify NEW hard problems: serve POPE step60, K samples per untapped code_rl
problem, verify each against gold tests (FIXED code_rl_reward + sandbox). 0/K pass
=> hard FOR step60 (the true remaining frontier). Expands the hard seed pool beyond
the ~2.6k we'd previously touched."""
import importlib.util, json, os, re, threading
from concurrent.futures import ThreadPoolExecutor, as_completed
import pandas as pd, requests
spec=importlib.util.spec_from_file_location("crr","scripts/code_rl_reward.py")
crr=importlib.util.module_from_spec(spec); spec.loader.exec_module(crr)
EP=os.environ.get("EP","http://127.0.0.1:30141/v1"); MODEL=os.environ.get("MODEL","step60")
SB="http://127.0.0.1:8080/run_code"; K=int(os.environ.get("K","4")); WORKERS=int(os.environ.get("WORKERS","32"))
def gen(messages):
    r=requests.post(f"{EP}/chat/completions",json={"model":MODEL,"messages":messages,"max_tokens":16384,"temperature":0.7,"top_p":0.95},timeout=2400)
    r.raise_for_status(); return r.json()["choices"][0]["message"]["content"] or ""
def gt_of(row):
    rm=row["reward_model"]; rm=rm.tolist() if hasattr(rm,"tolist") else rm; return rm["ground_truth"] if isinstance(rm,dict) else rm
def verify(ds,out,gt):
    sc=crr.compute_score(ds,out,gt,sandbox_url=SB,max_cases=20,early_stop_on_fail=True)
    return isinstance(sc,dict) and sc.get("total",0)>0 and sc.get("passed",0)==sc.get("total",0)
dh=pd.read_parquet("data/code_rl_untapped_sample.parquet")
N=int(os.environ.get("N",str(len(dh))))
lock=threading.Lock(); st={"hard":0,"solvable":0,"err":0}; outf=open("data/pope/new_hard_labeled.jsonl","w")
def work(i):
    row=dh.iloc[i]; po=row["prompt"]; po=po.tolist() if hasattr(po,"tolist") else po
    msgs=[{"role":m["role"],"content":m["content"]} for m in po]; gt=gt_of(row); ds=row["data_source"]
    try:
        for _ in range(K):
            if verify(ds, gen(msgs), gt): return i,"solvable"
        return i,"hard"
    except Exception: return i,"err"
with ThreadPoolExecutor(max_workers=WORKERS) as ex:
    for f in as_completed([ex.submit(work,i) for i in range(N)]):
        i,lab=f.result()
        with lock:
            st[lab]+=1
            if lab=="hard":
                outf.write(json.dumps({"src_idx":int(dh.iloc[i]["src_idx"]),"data_source":dh.iloc[i]["data_source"]},ensure_ascii=False)+"\n"); outf.flush()
            tot=sum(st.values())
            if tot%50==0: print(f"[{tot}/{N}] hard={st['hard']} solvable={st['solvable']} err={st['err']}",flush=True)
outf.close()
tot=sum(st.values())
print(f"\n=== NEW HARD LABELED (step60, K={K}) ===\n测 {tot} | 新难题(0/{K}过) {st['hard']} ({100*st['hard']/max(tot,1):.0f}%) | 可解 {st['solvable']} | err {st['err']}")
print("-> data/pope/new_hard_labeled.jsonl")
