# CodeRL Capability SFT Run - 2026-06-03

## Purpose

Build and test an API-labeled code capability SFT lane for the CodeRL pipeline. The goal was to check whether
small capability-oriented SFT on Qwen3-8B-Base can improve or stabilize downstream CodeRL/LCB behavior.

## Data

Builder:

```bash
scripts/build_coderl_capability_sft_data.py
```

API endpoint used an OpenAI-compatible company gateway via environment variables. `qwen3.6-plus` was tested but
batch latency was poor for this workload. The actual overnight dataset used `gpt-4o-mini` labels and rationales.

Dataset:

```bash
data/coderl_capability_sft_gpt4omini_n400_v0
```

Rows:

- train: 400
- validation: 50

Train mix:

- source family: taco 222, contest 69, kodcode 51, apps 35, leetcode 23
- capability: solve_algorithm 369, solve_math 16, implementation_io 11, simulation 2, string_processing 1, solve_data_structure 1
- difficulty: medium 291, easy 69, hard 40
- IO contract: stdin_stdout 292, function_signature 104, class_method 3, mixed 1

Quality checks:

- 0 malformed assistant responses in train/validation
- 0 rationale code fences
- 0 obvious meta-evaluation phrases after cleanup
- `capability=unknown` filtered out

## Training

Task:

```text
5849 / cr8b-cap-sft-gpt4omini-n400-0603
```

Backend:

- Megatron/MindSpeed via `scripts/submit_coderl_protocol_sft_megatron.sh`
- model: `/path/to/workspace/models/Qwen3-8B-Base`
- physical NPU: 8
- train steps: 25
- max length: 8192
- lr: 2e-6 cosine to 2e-7

Result:

- task status: success
- final train/loss at step 25: 0.602844
- val/loss: 0.583195
- HF checkpoint:

```bash
checkpoints/cr8b-cap-sft-gpt4omini-n400-0603/global_step_25/huggingface
```

## LCB Evaluation

Fixed sample:

```bash
eval_results/lcb_samples_coderl_v6_n20_seed42/official_v6_20250201_20250531.jsonl
```

Sample indices from local v6 set of 131:

```text
[7, 8, 13, 23, 29, 30, 34, 42, 46, 64, 65, 69, 85, 90, 117, 122, 123, 128, 129, 130]
```

Eval settings:

- EvalScope local LCB
- subset: `official_v6_20250201_20250531`
- sample size: 20
- temperature/top_p/top_k: 0.7/0.8/20
- max tokens: 16384
- 4 x TP=2 vLLM-Ascend backends

Results:

| model | score | avg output tokens | avg latency |
| --- | ---: | ---: | ---: |
| Qwen3-8B-Base | 0.15 | 418.75 | 9.44s |
| cr8b-cap-sft-gpt4omini-n400-step25 | 0.05 | 6819.90 | 134.44s |

Reports:

```bash
eval_results/lcb_qwen3-8b-base_official_v6_20250201_20250531_0603_2006/reports/qwen3-8b-base/live_code_bench.json
eval_results/lcb_cr8b-cap-sft-gpt4omini-n400-step25_official_v6_20250201_20250531_0603_2006/reports/cr8b-cap-sft-gpt4omini-n400-step25/live_code_bench.json
```

## Diagnosis

This SFT lane is technically wired through the correct Megatron backend, but the resulting model is not a good
CodeRL initialization.

Observed output shift on the LCB sample:

- base: every sample used exactly one code fence pair; average output 419 tokens
- SFT: 14/20 samples had more than one code block
- SFT: 6/20 samples contained placeholders such as `YOUR CODE HERE`
- SFT: several samples continued into synthetic `### Question` / `### Answer` patterns
- SFT: multiple samples hit the 16384 token cap

Interpretation:

The model did not just lose a few pass cases. The small API-rationale SFT changed generation style toward
benchmark-continuation / multi-block output. This conflicts with LCB extraction and is likely also bad as an RL
cold-start model, because rollouts would spend budget on format drift and long continuations instead of producing
more full-pass executable code.

## Next Recommendation

Do not use `cr8b-cap-sft-gpt4omini-n400-0603` as the next CodeRL RL initialization.

For the next attempt, keep the API labeler for metadata filtering, but change the supervised target:

- no free-form rationale in assistant output for this base-model SFT lane
- train answer-only or strict single-code-block outputs for executable solve data
- remove examples/starter prompt artifacts that encourage `### Question` continuation
- verify reference solutions with the reward runner before SFT
- use LCB sample20 as a required gate before any longer RL run

## Follow-up: Qwen3.5 Solver-Thinking Lane - 2026-06-04

Motivation:

The first API-rationale lane used annotation-style rationales and damaged the output distribution. The follow-up
kept the company post-train thinking-lane format, but regenerated only the middle solver rationale with a cheaper
Qwen model. The target format was:

````text
<think>
concise solver reasoning
</think>
<answer>
```python
complete solution
```
</answer>
````

Generator:

```bash
scripts/generate_coderl_solver_thinking.py
```

Dataset:

```bash
data/coderl_capability_sft_qwen35_think_n120_v1
```

Rows and QC:

- train: 120
- validation: 19
- generator model: `qwen3.5-flash`
- 0 malformed train rows
- train think length: min 133, avg 169.2, max 206 chars
- source mix: taco 56, contest 24, kodcode 20, apps 16, leetcode 4

Training:

```text
5890 / cr8b-cap-sft-qwen35-think-n120-0604
```

- backend: Megatron/MindSpeed via `scripts/submit_coderl_protocol_sft_megatron.sh`
- model: `/path/to/workspace/models/Qwen3-8B-Base`
- physical NPU: 8
- train steps: 7
- max length: 8192
- lr: 2e-6 cosine to 2e-7
- val/loss: 0.625542
- HF checkpoint:

```bash
checkpoints/cr8b-cap-sft-qwen35-think-n120-0604/global_step_7/huggingface
```

LCB v6 fixed sample20:

```text
5898 / lcb20-cr8b-q35think-s7-0604
```

Result:

| model | score | pass | avg output tokens | max output tokens | avg latency |
| --- | ---: | ---: | ---: | ---: | ---: |
| Qwen3-8B-Base | 0.15 | 3/20 | 418.75 | 711 | 9.44s |
| cr8b-cap-sft-gpt4omini-n400-step25 | 0.05 | 1/20 | 6819.90 | 16384 | 134.44s |
| cr8b-cap-sft-qwen35-think-n120-step7 | 0.15 | 3/20 | 2720.50 | 16384 | 52.69s |

Report:

```bash
eval_results/lcb_cr8b-cap-sft-qwen35-think-n120-step7-sample20_official_v6_20250201_20250531_0604_1046/reports/cr8b-cap-sft-qwen35-think-n120-step7-sample20/live_code_bench.json
```

Additional partial full-v6 diagnostic:

- task `5892 / eval-lcb-v6-cr8b-qwen35think-n120-step7-0604` was stopped after a mistaken full-v6 launch
- reviewed 128/131 rows
- partial score: 25/128 = 0.1953
- avg output tokens: 514.78
- max output tokens: 16384

Diagnosis:

The qwen3.5-flash solver-thinking lane repaired the severe score drop from the gpt-4o-mini rationale lane, but it
did not improve over the base model and still worsened the output distribution. On the fixed LCB sample, the model
hit the 16k token cap, emitted many repeated code fences, and frequently added explanation text. The sample20 score
is therefore not evidence of capability gain; it is at best a partial recovery from the previous bad format drift.

Current conclusion:

Do not use this n120 thinking-lane checkpoint as the CodeRL RL initialization. The next useful direction is not more
small generic SFT on reference answers. For a mergeable company CodeRL data lane, the data should be organized around
capability tags and post-train format compatibility, but the supervised target must be verified against downstream
generation behavior. In practice this means adding a format/output-distribution gate before RL and separating
metadata/rationale generation from the actual assistant target when the target encourages benchmark continuation.
