#!/usr/bin/env python3
"""cr25 correction data builder — Phase 1: select + verify kodcode problems.

Produces protocol-B (class starter -> class Solution) and protocol-C (no protocol
-> bare function) variants of the SAME problems (paired), keeping only pairs whose
code passes the embedded `functional` asserts. Excludes decontam-flagged rows.

Out: data/cr25_correction/problems.jsonl  (one rec per kept problem:
     idx,title,fn,prompt_B,code_B,prompt_C,code_C)
"""
import json, re, textwrap, subprocess, sys, os, tempfile
from concurrent.futures import ThreadPoolExecutor, as_completed
import numpy as np, pandas as pd

WS = "/path/to/KTAscendRL"
FLAG = {2577, 2578, 2580}            # decontam near-dups (Jaccard>=0.6 vs LCB v5/v6)
TARGET = int(os.environ.get("CR25_N", "3700"))   # build a bit extra; trim later
PY = sys.executable

DRIVER = """
import sys as _sys
_g = globals()
if "__FN__" in _g: _cand = _g["__FN__"]
elif "Solution" in _g: _cand = getattr(Solution(), "__FN__")
else: print("CANDERR"); _sys.exit(2)
try:
    check(_cand); print("PASS")
except AssertionError: print("FAIL"); _sys.exit(1)
except Exception as _e: print("ERR", type(_e).__name__); _sys.exit(3)
"""


def as_list(v):
    return v.tolist() if isinstance(v, np.ndarray) else v


def fn_from_starter(sc):
    m = re.search(r"def\s+(\w+)\s*\(self", sc or "")
    return m.group(1) if m else None


def make_bare(sol, fn):
    lines = [l for l in sol.splitlines() if not re.match(r"\s*class\s+Solution", l)]
    code = textwrap.dedent("\n".join(lines))
    code = re.sub(r"def\s+" + re.escape(fn) + r"\s*\(\s*self\s*,\s*", "def " + fn + "(", code)
    code = re.sub(r"def\s+" + re.escape(fn) + r"\s*\(\s*self\s*\)", "def " + fn + "()", code)
    return code.strip()


def clean_check(check_src):
    return "\n".join(l for l in check_src.splitlines() if not l.lstrip().startswith("check("))


def verify(prefix, code, check_src, fn):
    src = prefix + "\n" + code + "\n" + check_src + "\n" + DRIVER.replace("__FN__", fn)
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as f:
        f.write(src); path = f.name
    try:
        r = subprocess.run([PY, path], capture_output=True, text=True, timeout=15)
        out = (r.stdout + r.stderr).strip().splitlines()
        return out[-1] if out else "NO_OUT"
    except subprocess.TimeoutExpired:
        return "TIMEOUT"
    except Exception as e:
        return "EXC_" + type(e).__name__
    finally:
        os.unlink(path)


def make_C_prompt(prompt, fn):
    p = re.sub(r"Use this starter code or class signature:.*?```python.*?```", "", prompt, flags=re.DOTALL).strip()
    p = re.sub(r"Return a complete Python solution\.?", "", p).strip()
    return p + f"\n\nImplement a top-level function `{fn}(...)` that solves this. Return only the function."


def process(rec):
    i, row = rec
    prompt = row["prompt"][0]["content"]
    sols = as_list(row["solutions"])
    if not sols:
        return None
    sol = sols[0]
    if "class Solution" not in sol:
        return None
    ei = row["extra_info"]; ei = ei if isinstance(ei, dict) else json.loads(ei)
    sc = ei.get("starter_code", "")
    fn = fn_from_starter(sc)
    if not fn or "Use this starter code" not in prompt:
        return None
    rm = row["reward_model"]; rm = rm if isinstance(rm, dict) else json.loads(rm)
    try:
        gt = json.loads(rm["ground_truth"])
        check_src = clean_check(gt["functional"])
    except Exception:
        return None
    prefix = ei.get("prefix", "")
    bare = make_bare(sol, fn)
    vb = verify(prefix, sol, check_src, fn)
    if vb != "PASS":
        return None
    vc = verify(prefix, bare, check_src, fn)
    if vc != "PASS":
        return None
    return {
        "idx": int(i), "title": ei.get("question_title", ""), "fn": fn,
        "prompt_B": prompt, "code_B": sol.strip(),
        "prompt_C": make_C_prompt(prompt, fn), "code_C": bare,
    }


def main():
    df = pd.read_parquet(os.path.join(WS, "data/kodcode_coder1_refined/train.parquet"))
    out_dir = os.path.join(WS, "data/cr25_correction")
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, "problems.jsonl")
    kept = 0
    checked = 0
    with open(out_path, "w") as out, ThreadPoolExecutor(max_workers=32) as ex:
        futs = []
        for i in range(len(df)):
            if i in FLAG:
                continue
            futs.append(ex.submit(process, (i, df.iloc[i])))
            # bound outstanding work
            if len(futs) >= 2000:
                for fu in as_completed(futs):
                    checked += 1
                    r = fu.result()
                    if r:
                        out.write(json.dumps(r, ensure_ascii=False) + "\n"); kept += 1
                futs = []
                out.flush()
                print(f"checked~{checked} kept={kept}", flush=True)
                if kept >= TARGET:
                    break
        for fu in as_completed(futs):
            checked += 1
            r = fu.result()
            if r:
                out.write(json.dumps(r, ensure_ascii=False) + "\n"); kept += 1
    print(f"DONE checked~{checked} kept={kept} -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
