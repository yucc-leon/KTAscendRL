# vLLM Ascend Runtime Handoff (2026-03-19)

## Scope

This note is intentionally scoped to `vllm / vllm-ascend / Ascend runtime` only.
It is separate from SynZh pipeline work and can be handed off to another project.

## Environment Summary

Machine/runtime baseline used in this investigation:

- `CANN 8.5.0`
- Python environments under `/path/to/workspace/miniforge3/envs`
- Smoke-test NPUs: `8` and `9`
- Test model: `/path/to/workspace/models/Qwen3-8B`

Environments created or updated:

1. `sglang-cann8.5`
   - Path: `/path/to/workspace/miniforge3/envs/sglang-cann8.5`
   - Status: usable

2. `vllm-ascend-cann8.5`
   - Intended as legacy line
   - Path: `/path/to/workspace/miniforge3/envs/vllm-ascend-cann8.5`
   - Current import status: usable
   - Current runtime status: not yet stably serving

3. `vllm-ascend-cann8.5-v013`
   - Intended as new/source-build line
   - Path: `/path/to/workspace/miniforge3/envs/vllm-ascend-cann8.5-v013`
   - Current import status: usable
   - Current runtime status: serving verified

## What Was Verified

### 1. `sglang-cann8.5` is usable

Verified:

- `python -m sglang.launch_server --help` works

No further runtime investigation was done here.

### 2. `vllm-ascend-cann8.5-v013` is fully serving

This line was built from source/PRs, not from clean release tags.

Installed stack:

- `torch 2.9.0+cpu`
- `torch_npu 2.9.0`
- `vllm 0.16.0rc2.dev55+g65bb4942b`
- `vllm_ascend 0.14.0rc2.dev119+g52aa9c006`
- `transformers 5.2.0.dev0`
- `huggingface_hub 1.3.0`

Build inputs used:

- `vllm`
  - checkout `a75a5b54c7f76bc2e15d3025d6`
  - merge `pull/34521`
- `vllm-ascend`
  - checkout `c63b7a11888e9e1caeeff8`
  - merge `pull/6742`
- `transformers`
  - reset `fc9137225880a9d03f130634c20f9dbe36a7b8bf`

Smoke test result on `NPU 9`:

- launched `vllm.entrypoints.openai.api_server`
- model weights loaded
- compile/cache warmup completed
- server started successfully
- `GET /v1/models` returned `200`

Observed healthy response:

```json
{"object":"list","data":[{"id":"/path/to/workspace/models/Qwen3-8B", ...}]}
```

Conclusion:

- this line is not only import-clean
- it can actually serve requests on this machine

### 3. `vllm-ascend-cann8.5` legacy line is import-clean but not stably serving

Current import-clean state:

- `torch 2.8.0+cpu`
- `torch_npu 2.8.0.post2`
- `vllm 0.11.0`
- `vllm_ascend 0.11.0rc1`
- `transformers 4.57.1`
- `huggingface_hub 0.36.2`
- `tokenizers 0.22.1`
- `numpy 2.2.6`

This line can now:

- import all major modules
- enter API server main flow
- initialize engine
- load `Qwen3-8B` weights
- build KV cache
- begin ACL graph capture / warmup

But it still fails before the server becomes healthy.

## Important Findings

### A. Release-tag dependency metadata is inconsistent upstream

Observed mismatch at tag level:

- `vllm 0.11.0` wants `torch==2.8.0`
- `vllm-ascend 0.11.0/0.11.0rc1` metadata points to older constraints such as `torch==2.7.1`

Similarly for `0.13.0`, release/documentation and actual package metadata do not line up cleanly.

Practical implication:

- `pip install vllm==... vllm-ascend==...` is not a reliable source of truth
- source-build / fixed-commit installation is safer

### B. Legacy `0.11` failure is now a runtime-path problem, not a basic packaging problem

After dependency cleanup, the legacy line no longer dies immediately on:

- missing Python modules
- tokenizer API mismatch
- `numba` vs `numpy` mismatch

It now dies much later, during the NPU warmup path.

Representative failure phase:

- `capture ACL graphs`
- dummy run / warmup / graph capture inside `vllm_ascend.worker.model_runner_v1`

This strongly suggests:

- the remaining problem is in runtime compatibility or warmup/capture behavior
- not in trivial package installation

### C. RL compatibility should not be inferred from the working `v013` serve env

Important distinction:

- the `v013` env that serves successfully here is a custom source/PR line with
  - `torch 2.9`
  - `transformers 5.2.0.dev0`
- this is not the same as the common RL/Ascend integration line promoted by `verl`

If an external RL project needs `v0.13` compatibility, it should likely build a separate env following the RL project's documented matrix instead of reusing this serve env directly.

## Legacy Failure Details

The last meaningful legacy failure happened after:

- weights loaded successfully
- KV cache size computed successfully
- ACL graph capture started

Then engine startup failed during warmup/capture.

Representative symptoms seen during the investigation:

- old early issue: `numba` rejecting `numpy 2.4`
  - fixed by returning to `numpy 2.2.6`
- later runtime issue:
  - failure inside `vllm_ascend.worker.model_runner_v1.capture_model`
  - failure occurs during ACL graph capture / dummy run path

This is why the current judgment is:

- legacy is not fundamentally dead
- but it is not yet stable enough to declare "serving works"

## Commands That Were Useful

### Import check

```bash
source /usr/local/Ascend/cann-8.5.0/bin/setenv.bash
TORCH_DEVICE_BACKEND_AUTOLOAD=0 \
/path/to/workspace/miniforge3/envs/vllm-ascend-cann8.5-v013/bin/python - <<'PY'
mods=['torch','torch_npu','vllm','vllm_ascend','transformers','huggingface_hub']
for m in mods:
    mod=__import__(m)
    print(m, getattr(mod, '__version__', 'n/a'))
PY
```

### Working `v013` smoke test

```bash
source /usr/local/Ascend/cann-8.5.0/bin/setenv.bash
ASCEND_RT_VISIBLE_DEVICES=9 \
/path/to/workspace/miniforge3/envs/vllm-ascend-cann8.5-v013/bin/python \
  -m vllm.entrypoints.openai.api_server \
  --model /path/to/workspace/models/Qwen3-8B \
  --tensor-parallel-size 1 \
  --dtype auto \
  --port 30132 \
  --host 127.0.0.1 \
  --max-model-len 4096 \
  --max-num-seqs 8 \
  --max-num-batched-tokens 4096 \
  --gpu-memory-utilization 0.85 \
  --disable-log-requests
```

Health check:

```bash
curl --noproxy '*' http://127.0.0.1:30132/v1/models
```

### Legacy `0.11` smoke test

```bash
source /usr/local/Ascend/cann-8.5.0/bin/setenv.bash
ASCEND_RT_VISIBLE_DEVICES=8 \
/path/to/workspace/miniforge3/envs/vllm-ascend-cann8.5/bin/python \
  -m vllm.entrypoints.openai.api_server \
  --model /path/to/workspace/models/Qwen3-8B \
  --tensor-parallel-size 1 \
  --dtype auto \
  --port 30131 \
  --host 127.0.0.1 \
  --max-model-len 4096 \
  --max-num-seqs 8 \
  --max-num-batched-tokens 4096 \
  --gpu-memory-utilization 0.85 \
  --disable-log-requests
```

This currently reaches runtime warmup but does not become healthy.

## Recommended Next Steps For The External Project

### If the goal is "make legacy `0.11` actually serve"

Do not spend the next cycle on more package churn first.
The remaining issue is more likely in runtime settings than in Python importability.

Recommended ablations:

1. disable chunked prefill
2. disable prefix caching
3. force the block-size expected by old NPU path
4. try eager / disable graph capture style optimizations
5. align startup args with the exact historical benchmark scripts that originally worked

### If the goal is "support RL training"

Do not assume the working `v013` serve env is the correct RL env.

Instead:

1. build a separate RL-focused env
2. follow the RL project's official Ascend matrix exactly
3. keep serve and RL envs separate

## Bottom Line

- `sglang-cann8.5`: usable
- `vllm-ascend-cann8.5-v013`: verified serving works
- `vllm-ascend-cann8.5` legacy `0.11`: import-clean, runtime gets deep into startup, but still fails before health endpoint comes up

That is the current hard state as of `2026-03-19`.
