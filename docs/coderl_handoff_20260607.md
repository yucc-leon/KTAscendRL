# CodeRL Handoff 2026-06-07

This document records the current CodeRL experiments, negative results, and the next
positive-control plan. It is meant for a new engineer or AI agent taking over the CodeRL
workstream in `KTAscendRL`.

## Executive Summary

The CodeRL infrastructure is now runnable on the Ascend Megatron/MindSpeed path:

- Megatron actor/ref initializes.
- vLLM-Ascend async rollout runs.
- SandboxFusion reward executes code.
- PPO updates run.
- HF checkpoints are exported under `global_step_*/actor/huggingface`.
- EvalScope LCB checkpoint sweeps can serve and evaluate saved checkpoints.

The current problem is not "the pipeline cannot run". The current problem is that
Qwen3-8B-Base has not shown transferable LiveCodeBench improvement under the tested
CodeRL recipes. It can shorten outputs and overfit selected LCB prompts, but independent
LCB sample20 gains are weak and mostly explained by training-set overlap.

The next recommended experiment is a positive control:

- model: `Qwen/Qwen2.5-7B-Instruct-1M`
- data: `data/kodcode_coder1_refined`
- reward: `scripts/kodcode_code_r1_reward.py`
- prompt adapter: `CODE_R1_PROMPT=1`

This is intended to separate "our Megatron CodeRL stack is still wrong" from "Qwen3-8B-Base
is a bad/fragile base for this recipe".

## Current Boundaries

These are project constraints from the user and current repo policy:

- Formal CodeRL training must use Megatron/MindSpeed backend, not FSDP.
- Do not run training locally on this machine; use the platform `tp` CLI.
- Keep full-pass-only accuracy reward. Do not introduce partial pass accuracy reward as the
  main reward, because it is hackable.
- LCB sample subsets are diagnostics and evaluation gates, not the final training data recipe.
- Keep active MathRL, CodeRL, LCB eval, BrowseComp/DeepResearch assets; do not add new
  framework forks or mock data paths.

## Key Entrypoints

Training:

```bash
MODEL_SIZE=8b CHECK_ONLY=1 bash scripts/submit_code_rl_megatron.sh
MODEL_SIZE=8b CLUSTER_RUN=1 bash scripts/submit_code_rl_megatron.sh
```

Main implementation:

- `scripts/submit_code_rl_megatron.sh`
- `scripts/internal/code_rl_megatron_dense.sh`
- `scripts/internal/code_rl_megatron_30b_moe.sh`
- `verl/verl/trainer/ppo/ray_trainer.py`
- config: `verl/verl/trainer/config/ppo_megatron_trainer.yaml`

LCB checkpoint sweep:

```bash
CKPT_PATH=/path/to/KTAscendRL/checkpoints/<exp> \
CHECKPOINT_STEPS=20,40 \
LCB_SUBSETS=official_v6_20250201_20250531 \
LCB_SAMPLE_SIZE=20 LCB_SAMPLE_SEED=42 \
MAX_MODEL_LEN=12288 MAX_NUM_SEQS=16 MAX_NUM_BATCHED_TOKENS=12288 \
GPU_MEMORY_UTILIZATION=0.6 ENABLE_AUTO_TOOL_CHOICE=0 \
VLLM_EXTRA_ARGS='--enforce-eager' \
bash scripts/sweep_eval_lcb_coderl_ckpts.sh
```

Rollout reward-density diagnostics:

```bash
/path/to/workspace/miniforge3/envs/verl-rl-train/bin/python \
  scripts/analyze_coderl_rollout_density.py \
  --rollout-dir checkpoints/<exp>/rollout_logs \
  --output-dir outputs/coderl_density/<exp> \
  --pass-score 1.0
```

## Important Fixes Already Made

### `TOTAL_TRAINING_STEPS` Did Not Control Dataloader Exhaustion

Before the fix, setting `trainer.total_training_steps` did not force the outer epoch loop to
continue when a small dataset was exhausted. Small overfit experiments could silently stop early
after one epoch.

Fix:

- `scripts/internal/code_rl_megatron_dense.sh`
- `scripts/internal/code_rl_megatron_30b_moe.sh`

The scripts now auto-increase `TOTAL_EPOCHS` when `TOTAL_TRAINING_STEPS` is set.

### Skip Final Validation

Small diagnostics often need checkpoint save without an expensive final validation pass.

Fix:

- added `trainer.skip_final_validation` to
  `verl/verl/trainer/config/ppo_megatron_trainer.yaml`
- wired it in `verl/verl/trainer/ppo/ray_trainer.py`
- shell env knob: `SKIP_FINAL_VALIDATION=1`

### Rollout Density Tooling

Added:

- `scripts/analyze_coderl_rollout_density.py`
- `scripts/build_coderl_subset_from_density.py`

These tools measure full-pass-only reward density by `(step, prompt)` and can build a
diagnostic parquet subset ranked by `p * (1 - p)`.

## Experiment Log

### 1. Verified Megatron CodeRL Smoke

Task:

- `6065 / cr8b-lcb20-b8-kvlow`

Purpose:

- Verify the core CodeRL Megatron path on 8B, not prove model quality.

Result:

- Completed `initial val -> rollout -> LCB reward -> PPO update -> checkpoint save ->
  update_weights -> final val`.

Active preset:

```bash
CODE_RL_PRESET=lcb_smoke MODEL_SIZE=8b CLUSTER_RUN=1 \
bash scripts/submit_code_rl_megatron.sh
```

Useful low-KV settings from this path:

- `ROLLOUT_GPU_MEMORY_UTILIZATION=0.6`
- `ROLLOUT_MAX_NUM_SEQS=16`
- `ROLLOUT_MAX_MODEL_LEN=6144`
- `ROLLOUT_MAX_NUM_BATCHED_TOKENS=6144`

### 2. Qwen3-8B-Base Overfit8 RL Did Not Generalize

Task:

- `6103 / cr8rl-bin-of8`

Data:

- `data/coderl_lcb_v6_overfit8_evalscope_rl`

Setup:

- train and validation were the same 8 LCB tasks.
- Qwen3-8B-Base.
- strict full-pass reward.

Result:

- In-trainer validation reached `0.375` on the identical 8-task set.
- Independent EvalScope v6 sample20 score stayed `0.15`, same as base.
- Base passed `[1, 15, 17]`.
- Step40 passed `[1, 6, 15]`.
- Average output length dropped heavily.

Interpretation:

- The reward path and optimizer can change behavior.
- The run mostly shows same-set overfit / output shortening, not transferable ability.

### 3. Qwen3-8B-Base Sample20 RL Still Did Not Improve

Task:

- `6119 / cr8rl-s20fix`

Data:

- `data/coderl_lcb_v6_sample20_seed42_evalscope_rl`

Important settings:

- `TOTAL_TRAINING_STEPS=40`
- `ROLLOUT_N=4`
- `TRAIN_BATCH_SIZE=8`
- `PPO_MINI_BATCH_SIZE=8`
- strict full-pass reward
- `SKIP_FINAL_VALIDATION=1`

Checkpoints:

- `checkpoints/cr8rl-s20fix-0607/global_step_20/actor/huggingface`
- `checkpoints/cr8rl-s20fix-0607/global_step_40/actor/huggingface`

Independent LCB v6 sample20:

- base: `0.15`, passed `[1, 15, 17]`
- step20: `0.15`, passed `[15, 8, 17]`
- step40: `0.15`, passed `[1, 15, 17]`

Rollout density:

```json
{
  "rows": 1280,
  "prompt_count": 20,
  "step_group_count": 320,
  "mixed_step_groups": 30,
  "mixed_step_group_rate": 0.09375,
  "pass_rate": 0.1015625
}
```

Interpretation:

- Overall pass rate existed, but useful grouped advantage was sparse.
- Most `(step, prompt)` groups were all-zero or all-one.
- Training shortened/regularized outputs but did not improve independent LCB.

Known post-completion issue:

- After step40 checkpoint save, the job emitted a `DataLoader worker ... Killed`
  traceback. The checkpoint was usable, but shutdown is not clean.

### 4. Density-Filtered LCB RL Can Overfit Learnable Prompts But Still Does Not Generalize

Task:

- `6131 / cr8rl-den8`

Data:

- `data/coderl_lcb_v6_sample20_density8_rl`

How data was built:

```bash
/path/to/workspace/miniforge3/envs/verl-rl-train/bin/python \
  scripts/build_coderl_subset_from_density.py \
  --source-dir data/coderl_lcb_v6_sample20_seed42_evalscope_rl \
  --density-csv outputs/coderl_density/cr8rl-s20fix-0607/prompt_density.csv \
  --output-dir data/coderl_lcb_v6_sample20_density8_rl \
  --min-attempts 16 --min-pass-rate 0.0 --max-pass-rate 0.99 \
  --max-rows 8 --rank-by variance --validation-copy
```

Training settings:

- `TOTAL_TRAINING_STEPS=40`
- `ROLLOUT_N=8`
- `TRAIN_BATCH_SIZE=8`
- `PPO_MINI_BATCH_SIZE=8`
- strict full-pass reward

Training result:

- `critic/score/mean` moved from roughly `0.125-0.20` early to `0.5` by step40.
- Rollout density:

```json
{
  "rows": 2560,
  "prompt_count": 8,
  "step_group_count": 320,
  "mixed_step_groups": 61,
  "mixed_step_group_rate": 0.190625,
  "pass_rate": 0.320703125
}
```

Later steps saturated:

- step36/38/39/40 had `critic/advantages/max=0` and `critic/advantages/min=0`.
- This means those batches had no useful grouped advantage by the end.

Independent LCB v6 sample20:

- eval task: `6136 / eval-den8-lcb`
- step20 score: `0.20`
- step40 score: `0.20`

Pass set:

- base before this line of work: `[1, 15, 17]`
- density8 step40: `[1, 6, 8, 15]`

Passed step40 questions:

- `abc392_b / Who is Missing?`
- `abc396_d / Minimum XOR Path`
- `abc398_a / Doors in the Center`
- `3778 / transform-array-by-parity`

Interpretation:

- Three of the four step40 passes were in the density8 training subset.
- The model lost sample `17`, which base previously passed.
- The +1/20 is best interpreted as small-set overfit, not a robust recipe.

## SFT / Cold-Start Attempts

Several Qwen3-8B-Base protocol/cold-start SFT attempts are negative references:

- `data/coderl_cold_start_sft_api_think_qwen35_n100_v3_clean`
- `data/coderl_protocol_sft_v3_codeonly_n1k_v1`
- `data/coderl_robust_sft_mix_n1k_v1`
- `data/coderl_qwen_code_sft_mix_n30k_v1`
- `data/coderl_qwen_code_sft_mix_n30k_v2`

Main symptoms:

- Qwen3-8B-Base remains prone to benchmark-continuation outputs such as
  `### Response`, `### Answer`, `# YOUR CODE HERE`, repeated explanations, or long
  code/text mixtures.
- Small and medium SFT attempts did not reliably force the desired generation protocol.
- Larger code-instruction SFT did not clearly translate into LCB improvement.

Relevant docs:

- `docs/coderl_capability_sft_20260603.md`
- `docs/coderl_robust_cold_start_sft.md`

Current judgment:

- Do not spend more time on tiny Qwen3-8B-Base protocol SFT as the main fix.
- If Qwen3 must be used, use a stronger, larger, more natural code data recipe and treat LCB as
  eval, not as training data.

## Diagnosis So Far

What is likely true:

- The pipeline is alive.
- Strict full-pass reward is being applied.
- Rollout and update are connected.
- Qwen3-8B-Base can memorize or overfit selected tasks.
- Mixed full-pass reward density matters a lot for GRPO-style updates.

What is not yet true:

- We do not have a Qwen3-8B-Base recipe that transfers to independent LCB.
- We have not proven that the current Megatron stack reproduces a known positive CodeR1/coder1
  baseline.
- We have not separated model weakness from training-stack/config weakness.

Most important uncertainty:

- Is the failure mainly from Qwen3-8B-Base / prompt distribution, or is there still a subtle
  issue in the Megatron CodeRL training setup?

The positive-control experiment below is designed to answer this.

## Next Positive-Control Plan

### Model

Target model:

```text
Qwen/Qwen2.5-7B-Instruct-1M
```

Target local path:

```text
/path/to/workspace/models/Qwen2.5-7B-Instruct-1M
```

The model has been downloaded to this path and passed a basic local integrity check. The
four safetensor shards referenced by `model.safetensors.index.json` are present:

- `model-00001-of-00004.safetensors`: `3945441440` bytes
- `model-00002-of-00004.safetensors`: `3864726352` bytes
- `model-00003-of-00004.safetensors`: `3864726424` bytes
- `model-00004-of-00004.safetensors`: `3556377672` bytes

Tokenizer/config sanity:

- `model_type=qwen2`
- `hidden_size=3584`
- `num_hidden_layers=28`
- `num_attention_heads=28`
- `max_position_embeddings=1010000`
- tokenizer has a chat template

The initial download was started with:

```bash
HF_ENDPOINT=https://huggingface.co \
/path/to/workspace/miniforge3/envs/verl-rl-train/bin/python - <<'PY'
from pathlib import Path
from huggingface_hub import snapshot_download
repo_id = 'Qwen/Qwen2.5-7B-Instruct-1M'
local_dir = Path('/path/to/workspace/models/Qwen2.5-7B-Instruct-1M')
local_dir.mkdir(parents=True, exist_ok=True)
snapshot_download(repo_id=repo_id, local_dir=str(local_dir), resume_download=True, max_workers=8)
PY
```

The first shard stalled in Hugging Face Hub's local cache after a partial download. It was
completed by moving the partial `.incomplete` file to the final shard path and resuming with:

```bash
MODEL_DIR=/path/to/workspace/models/Qwen2.5-7B-Instruct-1M
curl -L -C - --retry 5 --retry-delay 5 --connect-timeout 30 \
  -o "$MODEL_DIR/model-00001-of-00004.safetensors" \
  'https://huggingface.co/Qwen/Qwen2.5-7B-Instruct-1M/resolve/main/model-00001-of-00004.safetensors'
```

To re-verify:

```bash
ls -lh /path/to/workspace/models/Qwen2.5-7B-Instruct-1M
test -f /path/to/workspace/models/Qwen2.5-7B-Instruct-1M/config.json
test -f /path/to/workspace/models/Qwen2.5-7B-Instruct-1M/tokenizer_config.json
test -f /path/to/workspace/models/Qwen2.5-7B-Instruct-1M/model.safetensors.index.json
```

If the exact 1M model is unavailable, do not silently switch to Qwen3. A temporary diagnostic can use
`/path/to/workspace/models/Qwen2.5-3B-Instruct`, but document it as a cheaper runtime check, not
the intended CodeR1-aligned control.

### Data

Use:

```text
data/kodcode_coder1_refined
```

Current schema check:

- train rows: `19878`
- validation rows: `415`
- columns: `prompt`, `solutions`, `reward_model`, `data_source`, `extra_info`
- reward ground truth style: CodeR1/coder1 functional tests

Reward script:

```text
scripts/kodcode_code_r1_reward.py
```

Prompt adapter:

```text
CODE_R1_PROMPT=1
```

### Smoke / Check-Only

Run locally only as a path/config check:

```bash
MODEL_SIZE=8b \
MODEL_PATH=/path/to/workspace/models/Qwen2.5-7B-Instruct-1M \
MODEL_LABEL=qwen25-7b-1m \
CODE_RL_DATA_DIR=/path/to/KTAscendRL/data/kodcode_coder1_refined \
REWARD_SCRIPT=/path/to/KTAscendRL/scripts/kodcode_code_r1_reward.py \
CODE_R1_PROMPT=1 \
TRAIN_MAX_SAMPLES=64 VAL_MAX_SAMPLES=16 \
TRAIN_BATCH_SIZE=8 PPO_MINI_BATCH_SIZE=8 ROLLOUT_N=2 \
MAX_PROMPT_LENGTH=2048 MAX_RESPONSE_LENGTH=4096 \
ROLLOUT_MAX_MODEL_LEN=6144 ROLLOUT_MAX_NUM_BATCHED_TOKENS=8192 \
REWARD_MAX_CASES=100000 REWARD_PARALLEL=8 \
CHECK_ONLY=1 bash scripts/submit_code_rl_megatron.sh
```

This check has passed with the downloaded Qwen2.5-7B-Instruct-1M path, `data/kodcode_coder1_refined`,
`scripts/kodcode_code_r1_reward.py`, and `CODE_R1_PROMPT=1`.

### Platform Smoke

Use the platform, not local training. The platform uses a historical resource mapping where
`--gpu 4` gives the actual 8-NPU shape used by prior successful jobs.

Suggested short smoke:

```bash
tp task submit --name cr25-1m-kod-smk --dc 19 --image 346 \
  --cpu 64 --mem 512 --gpu 4 --replicas 1 --max-run-seconds 21600 -y \
  --cmd "cd /path/to/KTAscendRL && \
MODEL_SIZE=8b \
MODEL_PATH=/path/to/workspace/models/Qwen2.5-7B-Instruct-1M \
MODEL_LABEL=qwen25-7b-1m \
EXP_NAME=cr25-1m-kod-smk-0607 \
CODE_RL_DATA_DIR=/path/to/KTAscendRL/data/kodcode_coder1_refined \
REWARD_SCRIPT=/path/to/KTAscendRL/scripts/kodcode_code_r1_reward.py \
CODE_R1_PROMPT=1 \
TRAIN_MAX_SAMPLES=512 VAL_MAX_SAMPLES=64 \
TOTAL_TRAINING_STEPS=20 \
TRAIN_BATCH_SIZE=8 PPO_MINI_BATCH_SIZE=8 ROLLOUT_N=4 \
MAX_PROMPT_LENGTH=2048 MAX_RESPONSE_LENGTH=4096 \
ROLLOUT_MAX_MODEL_LEN=6144 ROLLOUT_MAX_NUM_BATCHED_TOKENS=8192 \
ROLLOUT_MAX_NUM_SEQS=16 ROLLOUT_GPU_MEMORY_UTILIZATION=0.6 \
ACTOR_LR=5e-7 \
REWARD_MAX_CASES=100000 REWARD_PARALLEL=8 \
SAVE_FREQ=20 TEST_FREQ=10 SKIP_FINAL_VALIDATION=1 \
CLUSTER_RUN=1 bash scripts/submit_code_rl_megatron.sh"
```

If smoke succeeds and reward rises, run a longer pilot:

- `TRAIN_MAX_SAMPLES=4096`
- `VAL_MAX_SAMPLES=128`
- `TOTAL_TRAINING_STEPS=100`
- `ROLLOUT_N=8` or `16` if memory/time allow
- `SAVE_FREQ=50`
- independent LCB sample20 checkpoint sweep at step50/100

Do not call this positive until independent LCB improves against the same fixed sample and at least
one broader sample.

## How To Evaluate Positive-Control Checkpoints

Use:

```bash
CKPT_PATH=/path/to/KTAscendRL/checkpoints/<exp> \
EXP_NAME=<exp> \
CHECKPOINT_STEPS=20,50,100 \
LCB_SUBSETS=official_v6_20250201_20250531 \
LCB_SAMPLE_SIZE=20 LCB_SAMPLE_SEED=42 \
LCB_MAX_TOKENS=8192 LCB_EVAL_BATCH_SIZE=16 \
MAX_MODEL_LEN=12288 MAX_NUM_SEQS=16 MAX_NUM_BATCHED_TOKENS=12288 \
GPU_MEMORY_UTILIZATION=0.6 ENABLE_AUTO_TOOL_CHOICE=0 \
VLLM_EXTRA_ARGS='--enforce-eager' \
bash scripts/sweep_eval_lcb_coderl_ckpts.sh
```

Compare against:

- Qwen3-8B-Base baseline sample20: `0.15`
- `cr8rl-s20fix` step20/40 sample20: `0.15`
- `cr8rl-den8` step20/40 sample20: `0.20`, but mostly training-overlap explained

For Qwen2.5-7B-1M, also run a pre-training LCB sample20 baseline before RL if possible. Without
the pre-training score, improvement attribution is weak.

## Known Runtime Pitfalls

- `TRAIN_BATCH_SIZE=4` fails async rollout chunking because the agent loop has 8 workers. Use
  batch 8 or a multiple of 8.
- High vLLM KV settings can initialize and then OOM when `update_weights` wakes KV cache. For
  smoke, use:
  - `ROLLOUT_GPU_MEMORY_UTILIZATION=0.6`
  - `ROLLOUT_MAX_NUM_SEQS=16`
  - `ROLLOUT_MAX_MODEL_LEN=6144`
  - `ROLLOUT_MAX_NUM_BATCHED_TOKENS=8192`
- Platform task status can be stale. Several completed jobs still showed "resource preparing" in
  `tp task get`; shared logs/checkpoints are more reliable.
- W&B and vLLM can emit shutdown-time `BrokenPipeError`, `resource_tracker`, or shared-memory
  `KeyError` after training/eval is complete. Check whether checkpoint and reports were already
  written before treating these as fatal.
- Do not set `os.modelarts.node/npu.firmware.driver.version`; leave driver selection to the
  system default.

## Evidence Paths

Main logs:

- `logs/cr8rl-s20fix-0607.log`
- `logs/cr8rl-den8-0607.log`
- `logs/eval_cr8rl-den8-0607_global_step_20_eval_20260607_154631.log`
- `logs/eval_cr8rl-den8-0607_global_step_40_eval_20260607_155126.log`

Checkpoints:

- `checkpoints/cr8rl-s20fix-0607/global_step_20/actor/huggingface`
- `checkpoints/cr8rl-s20fix-0607/global_step_40/actor/huggingface`
- `checkpoints/cr8rl-den8-0607/global_step_20/actor/huggingface`
- `checkpoints/cr8rl-den8-0607/global_step_40/actor/huggingface`

Rollout density outputs:

- `outputs/coderl_density/cr8rl-s20fix-0607/summary.json`
- `outputs/coderl_density/cr8rl-s20fix-0607/prompt_density.csv`
- `outputs/coderl_density/cr8rl-den8-0607/summary.json`
- `outputs/coderl_density/cr8rl-den8-0607/prompt_density.csv`

LCB eval outputs:

- `eval_results/coderl_ckpt_sweep/cr8rl-s20fix-0607`
- `eval_results/coderl_ckpt_sweep/cr8rl-den8-0607`

Training/eval datasets:

- `data/coderl_lcb_v6_sample20_seed42_evalscope_rl`
- `data/coderl_lcb_v6_sample20_density8_rl`
- `data/kodcode_coder1_refined`
- `data/code_rl`

## Current Recommendation

Stop spending cycles on more Qwen3-8B-Base LCB-sample overfit variants. They have served their
diagnostic purpose.

Run the Qwen2.5-7B-Instruct-1M + KodCode/coder1 positive control. If it improves LCB in this
Megatron stack, the current stack is probably usable and Qwen3-8B-Base is the main issue. If it
also fails, inspect the Megatron PPO/reward/prompt settings against CodeR1 much more aggressively
before trying larger data or longer training.
