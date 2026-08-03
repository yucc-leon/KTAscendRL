"""Mix cold-start SFT dataset (ILP-informed): general code底料 + hard 教学/新难料(上权).
通用让 base 学会 follow 格式+通用 code;难料上权治 ⑤ 优化不足;全局 shuffle 治 ④。
全部测例验证过、纯 stdin/stdout。另存 150 道难题供 pass@N 诊断。"""
import json, os, random, hashlib
def load(p):
    try: return [json.loads(l) for l in open(p)]
    except FileNotFoundError: return []
general=load("data/pope/general_traces.jsonl")
teach=load("data/pope/sft_teach_dataset.jsonl")    # 2823 (L1 gold + L3 变体)
newhard=load("data/pope/newhard_traces.jsonl")     # ~838 新难料
hard = teach + newhard
UP=int(os.environ.get("HARD_UPWEIGHT","2"))
def msgs(r): return {"messages": r["messages"]}
data = [msgs(r) for r in general] + [msgs(r) for r in hard]*UP   # 上权:难料重复 UP 次
random.seed(0); random.shuffle(data)                              # 全局 shuffle
with open("data/pope/coldstart_train.jsonl","w") as f:
    for r in data: f.write(json.dumps(r,ensure_ascii=False)+"\n")
# pass@N 诊断集:150 道难题(取自 teach,带 row_idx→deadhard_clean 拿 gt)
passn=[{"row_idx":r.get("row_idx"),"data_source":r.get("data_source")} for r in teach if r.get("row_idx") is not None][:150]
with open("data/pope/coldstart_passn_hard.jsonl","w") as f:
    for r in passn: f.write(json.dumps(r)+"\n")
print(f"general={len(general)} hard={len(hard)}(教学{len(teach)}+新难{len(newhard)}) 上权x{UP}")
print(f"冷启训练集 = {len(data)} 条 (通用 {len(general)} + 难料 {len(hard)*UP}) -> coldstart_train.jsonl")
print(f"pass@N 诊断集 = {len(passn)} 道 -> coldstart_passn_hard.jsonl")
