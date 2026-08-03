import json, glob, re, sys
v6=[json.loads(l) for l in open("data/evalscope_lcb_local/official_v6_20250201_20250531.jsonl")]
by_prefix={(d.get("question_content") or "")[:80]:(d.get("platform"),d.get("difficulty")) for d in v6}
d=sys.argv[1]
fs=glob.glob(f"{d}/**/reviews/**/*.jsonl",recursive=True)
if not fs: print("no reviews in",d); sys.exit()
rows=[json.loads(l) for l in open(fs[0])]
from collections import defaultdict
diff=defaultdict(lambda:[0,0]); plat=defaultdict(lambda:[0,0]); tot=[0,0]
for r in rows:
    s=json.dumps(r,ensure_ascii=False); m=re.search(r'"acc"\s*:\s*([0-9.]+)',s)
    if not m: continue
    ok=float(m.group(1))>=0.99; tot[0]+=ok; tot[1]+=1
    msgs=json.dumps(r.get("messages",""),ensure_ascii=False); pd_=None
    for qc,(p,df) in by_prefix.items():
        if len(qc)>40 and qc[:70] in msgs: pd_=(p,df); break
    if pd_: diff[pd_[1]][0]+=ok; diff[pd_[1]][1]+=1; plat[pd_[0]][0]+=ok; plat[pd_[0]][1]+=1
print(f"  TOTAL: {tot[0]}/{tot[1]} = {tot[0]/max(1,tot[1]):.3f}")
for k in ("easy","medium","hard"):
    if diff[k][1]: print(f"  {k:7s}: {diff[k][0]:2d}/{diff[k][1]:2d} = {diff[k][0]/diff[k][1]:.3f}")
for k in plat: print(f"  {k:9s}: {plat[k][0]}/{plat[k][1]} = {plat[k][0]/plat[k][1]:.3f}")
