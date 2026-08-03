import json,time,requests,statistics as st
from concurrent.futures import ThreadPoolExecutor, as_completed
KEY=open(".teacher_key").read().strip(); URL="http://127.0.0.1:30131/v1/chat/completions"; NP={"http":None,"https":None}
probs=[json.loads(l)["messages"][0]["content"] for l in open("data/pope/sft_teach_traces.jsonl")][:10]
SSYS="Solve this competitive-programming problem in Python 3. Brief reasoning then one ```python``` block."
LOG=open("logs/bench_gpt51.log","w")
def out(s): LOG.write(s+"\n"); LOG.flush()
def call(model,prob):
    t0=time.time()
    try:
        r=requests.post(URL,headers={"Authorization":f"Bearer {KEY}"},json={"model":model,"messages":[{"role":"system","content":SSYS},{"role":"user","content":prob[:4000]}],"max_tokens":6000,"temperature":0.7},timeout=240,proxies=NP)
        dt=time.time()-t0
        if r.status_code!=200: return {"ok":0,"dt":dt,"code":r.status_code}
        u=r.json().get("usage",{}); return {"ok":1,"dt":dt,"out":u.get("completion_tokens",0),"inp":u.get("prompt_tokens",0)}
    except Exception as e: return {"ok":0,"dt":time.time()-t0,"err":str(e)[:40]}
out(f"{'model':<20} {'成功':>7} {'延迟均':>7} {'p90':>7} {'输出tok':>7} {'输入tok':>7} {'12并发':>7}")
for m in ["gpt-5.1-chat","gpt-5.5"]:
    reqs=(probs*2)[:12]; t0=time.time()
    with ThreadPoolExecutor(max_workers=12) as ex:
        res=[f.result() for f in as_completed([ex.submit(call,m,p) for p in reqs])]
    wall=time.time()-t0; ok=[r for r in res if r["ok"]]
    if ok:
        dts=[r["dt"] for r in ok]; ot=[r["out"] for r in ok if r.get("out")]; it=[r["inp"] for r in ok if r.get("inp")]
        p90=sorted(dts)[min(int(len(dts)*0.9),len(dts)-1)]
        out(f"{m:<20} {len(ok):>4}/{len(res):<2} {st.mean(dts):>6.1f}s {p90:>6.1f}s {st.mean(ot) if ot else 0:>7.0f} {st.mean(it) if it else 0:>7.0f} {wall:>6.1f}s")
    else: out(f"{m:<20} 0/{len(res)} 挂 {[r.get('code',r.get('err')) for r in res][:2]}")
out("DONE")
