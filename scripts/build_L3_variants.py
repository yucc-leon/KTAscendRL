"""L3 teaching variants (volume via diverse thinking). From a VERIFIED hard problem,
teacher creates a NEW variant exercising the SAME core technique. No gold tests exist
for generated variants -> consensus-lite verification: a 2nd independently-generated
solution must AGREE with the first on the sample inputs (both run, same stdout).
This is SFT-diversity data (per design: approximate-correct OK; strict gold reserved
for RL). CPU only (flash-lite + sandbox)."""
import importlib.util, json, os, re, threading, requests
from concurrent.futures import ThreadPoolExecutor, as_completed
spec=importlib.util.spec_from_file_location("crr","scripts/code_rl_reward.py")
crr=importlib.util.module_from_spec(spec); spec.loader.exec_module(crr)
SB="http://127.0.0.1:8080/run_code"; KEY=open(".teacher_key").read().strip()
URL="http://127.0.0.1:30131/v1/chat/completions"; MODEL="gemini-3.1-flash-lite-preview"; SOLVER2="gpt-5.1-chat"; NP={"http":None,"https":None}
def ask(sysp,usr,mx=3000,temp=0.8,model=None):
    body={"model":model or MODEL,"messages":[{"role":"system","content":sysp},{"role":"user","content":usr}],"max_tokens":mx,"temperature":temp}
    for _ in range(3):
        try:
            r=requests.post(URL,headers={"Authorization":f"Bearer {KEY}"},json=body,timeout=240,proxies=NP)
            if r.status_code==200: return r.json()["choices"][0]["message"]["content"] or ""
        except: pass
    return ""
def tag(t,name):
    m=re.search(rf"<{name}>(.*?)</{name}>",t,re.DOTALL); return m.group(1).strip() if m else None
def run(code,stdin):
    try:
        r=requests.post(SB,json={"code":code,"language":"python","stdin":stdin,"run_timeout":8},timeout=30).json()
        return r.get("status"), str(r.get("run_result",{}).get("stdout","")).strip()
    except: return "Err",""
VSYS=("Given a competitive-programming PROBLEM and a correct solution, create ONE NEW teaching VARIANT that "
 "exercises the SAME core algorithm/technique but a DIFFERENT scenario & numbers. Output EXACTLY:\n"
 "<problem>full new statement with clear stdin/stdout spec</problem>\n<think>concise solving reasoning</think>\n"
 "<code>complete Python3 solution reading stdin, printing stdout</code>\n<tests>3-5 valid sample stdin strings separated by |||</tests>")
SSYS=("Solve this competitive-programming PROBLEM in Python 3. Output ONLY a ```python ... ``` block reading stdin / printing stdout.")
src=[json.loads(l) for l in open("data/pope/sft_teach_traces.jsonl")]
N=int(os.environ.get("N","40")); src=src[:N]
lock=threading.Lock(); st={"ok":0,"gen_fail":0,"consensus_fail":0}; outf=open("data/pope/L3_variants.jsonl","w")
def code_of(t):
    m=re.findall(r"```(?:python)?\s*\n(.*?)\n```",t,re.DOTALL); return m[-1] if m else None
def work(r):
    prob=r["messages"][0]["content"]; sol=r["messages"][1]["content"].split("```python",1)[-1].rsplit("```",1)[0]
    v=ask(VSYS, f"PROBLEM:\n{prob[:4000]}\n\nCORRECT SOLUTION:\n```python\n{sol[:2500]}\n```")
    vp,vt,vc,vtests=tag(v,"problem"),tag(v,"think"),tag(v,"code"),tag(v,"tests")
    if not(vp and vt and vc and vtests): return "gen_fail",None
    tests=[x.strip() for x in vtests.split("|||") if x.strip()][:5]
    if len(tests)<3: return "gen_fail",None
    # 2nd independent solution
    s2=ask(SSYS, vp[:4000], temp=0.9, model=SOLVER2)  # 去相关:第2解换 gpt-5.1-chat
    c2=code_of(s2)
    if not c2: return "consensus_fail",None
    # consensus: both run + agree on all sample inputs
    agree=0; ran=0
    for inp in tests:
        st1,o1=run(vc,inp); st2,o2=run(c2,inp)
        if st1=="Success" and st2=="Success":
            ran+=1
            if o1==o2: agree+=1
    if ran>=3 and agree==ran:   # all runnable inputs agree
        return "ok", {"variant_problem":vp,"reasoning":vt,"code":vc,"n_agree":agree}
    return "consensus_fail",None
K=int(os.environ.get("K","1"))   # variants per seed (different temps -> diverse)
with ThreadPoolExecutor(max_workers=int(os.environ.get("WORKERS","10"))) as ex:
    for f in as_completed([ex.submit(work,r) for r in src for _ in range(K)]):
        k,res=f.result()
        with lock:
            st[k]+=1
            if res:
                asst=f"<think>\n{res['reasoning']}\n</think>\n\n```python\n{res['code']}\n```"
                outf.write(json.dumps({"messages":[{"role":"user","content":res["variant_problem"]},{"role":"assistant","content":asst}],"n_agree":res["n_agree"]},ensure_ascii=False)+"\n"); outf.flush()
            tot=sum(st.values())
            if tot%10==0: print(f"[{tot}/{N}] ok={st['ok']} genfail={st['gen_fail']} consfail={st['consensus_fail']}",flush=True)
outf.close()
print(f"\n=== L3 VARIANTS PILOT ===\n输入难题 {len(src)} | 共识通过变体 {st['ok']} ({100*st['ok']/max(len(src),1):.0f}%) | 生成失败 {st['gen_fail']} | 共识失败 {st['consensus_fail']}")
print("-> data/pope/L3_variants.jsonl")
