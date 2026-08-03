"""Prove n-gram spec-decode is LOSSLESS: greedy outputs must be token-identical with spec on vs off."""
import os
os.environ.setdefault("VLLM_LOGGING_LEVEL", "WARN")
from vllm import LLM, SamplingParams

MODEL = "/path/to/KTAscendRL/models/rl_recovery_step200"
PROMPTS = [
    "Solve the following coding problem in python:\nRead two integers a b from stdin and print a+b.\nNow solve and return code.",
    "Write a python function to return the n-th Fibonacci number, reading n from stdin.",
    "Given an array on stdin (first line n, second line n ints), print the max subarray sum.",
    "Read a string from stdin and print it reversed.",
]
sp = SamplingParams(temperature=0.0, max_tokens=300, seed=0)  # greedy => must be deterministic & identical

def gen(spec):
    kw = dict(model=MODEL, tensor_parallel_size=2, gpu_memory_utilization=0.6,
              max_model_len=4096, enforce_eager=True, trust_remote_code=True, dtype="bfloat16")
    if spec:
        kw["speculative_config"] = {"method": "ngram", "num_speculative_tokens": 4,
                                    "prompt_lookup_max": 5, "prompt_lookup_min": 2}
    llm = LLM(**kw)
    outs = [o.outputs[0].token_ids for o in llm.generate(PROMPTS, sp)]
    del llm
    import gc, torch; gc.collect()
    try: torch.npu.empty_cache()
    except Exception: pass
    return outs

print("=== generating WITHOUT spec-decode (baseline greedy) ===", flush=True)
base = gen(False)
print("=== generating WITH n-gram spec-decode (greedy) ===", flush=True)
spec = gen(True)

ok = True
for i, (b, s) in enumerate(zip(base, spec)):
    same = list(b) == list(s)
    ok &= same
    print(f"prompt{i}: identical={same} len_base={len(b)} len_spec={len(s)}", flush=True)
print(f"\nLOSSLESS_VERIFIED={ok}", flush=True)
