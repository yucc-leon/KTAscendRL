# AI Quickstart For KTAscendRL

This is the first document a new AI agent should read after `AGENTS.md`.

## Current Goal

The current OKR focus is:

1. CodeRL: keep the existing CodeRL workflows and LiveCodeBench evaluation usable.
2. DeepResearch RL: use a Search-R1-style local search baseline first; keep BrowseComp-family
   benchmarks for final score checks and occasional trend validation.
3. Avoid repo drift: do not add mock data paths, hidden online-search fallbacks, or new framework forks unless explicitly requested.

Current CodeRL training uses the Megatron backend through `scripts/submit_code_rl_megatron.sh`. Do not start new
CodeRL work from the old `RECIPE=code_rl bash scripts/cluster_entrypoint.sh` branch; deprecated attempts and their
failure modes are recorded in `docs/code_rl_failed_experiments.md`.

The current verified LCB CodeRL smoke is:

```bash
CODE_RL_PRESET=lcb_smoke MODEL_SIZE=8b CHECK_ONLY=1 bash scripts/submit_code_rl_megatron.sh
```

On the platform, submit the same preset with `CLUSTER_RUN=1`. Task `6065 / cr8b-lcb20-b8-kvlow` on
2026-06-05 completed the full Megatron path:
`initial val -> rollout -> LCB reward -> PPO update -> checkpoint save -> update_weights -> final val`.
It uses `data/coderl_lcb_v6_sample20_seed42_evalscope_rl`, `scripts/lcb_code_fence_reward.py`, and
`LCB_REWARD_EARLY_STOP_ON_FAIL=1`. Keep the low-KV rollout settings from this preset for 8B smoke runs:
`ROLLOUT_GPU_MEMORY_UTILIZATION=0.6`, `ROLLOUT_MAX_NUM_SEQS=16`,
`ROLLOUT_MAX_MODEL_LEN=6144`, and `ROLLOUT_MAX_NUM_BATCHED_TOKENS=6144`.

The 2026-06-07 follow-up on `6103 / cr8rl-bin-of8` is a negative generalization check, not a new
positive baseline. It trained Qwen3-8B-Base for 40 steps on
`data/coderl_lcb_v6_overfit8_evalscope_rl`, where train and validation are the same 8 LCB tasks.
The final in-trainer validation reached 0.375 on that identical 8-task set, but an independent
EvalScope v6 `LCB_SAMPLE_SIZE=20 LCB_SAMPLE_SEED=42` comparison scored both the step40 checkpoint
and the original base model at 0.15. The strict reward path is connected, but this run only shows
small-set overfit signal and shorter outputs, not transferable LCB improvement.

The later 20-task overfit smoke `6119 / cr8rl-s20fix` fixed a real launch-script issue but did
not change the CodeRL conclusion. `trainer.total_training_steps` only affects trainer bookkeeping;
the outer loop still stops when `TOTAL_EPOCHS` exhausts the dataloader. The CodeRL Megatron scripts
now auto-increase `TOTAL_EPOCHS` when `TOTAL_TRAINING_STEPS` is set, so small datasets do not
silently stop after one epoch. With this fix, `cr8rl-s20fix` reached all 40 requested steps on
`data/coderl_lcb_v6_sample20_seed42_evalscope_rl`, saved complete HF checkpoints at
`checkpoints/cr8rl-s20fix-0607/global_step_{20,40}/actor/huggingface`, and skipped final validation.
Rollout reward still fluctuated rather than overfitting: step30 in-trainer val was 0.15, step40
rollout reward was 0.125, and independent EvalScope v6 sample20 scored 0.15 for both step20 and
step40. On the exact same sample, base passed `[1, 15, 17]`, step20 passed `[15, 8, 17]`, and
step40 passed `[1, 15, 17]`. Treat this as output-shortening/format regularization, not accuracy
improvement. The job still emitted a post-completion `DataLoader worker ... Killed` traceback after
step40 save; the checkpoint is usable, but the training shutdown path needs cleanup before relying
on platform success status.

The density-filtered follow-up `6131 / cr8rl-den8` is a useful diagnosis, not a positive
generalization recipe. It trained on `data/coderl_lcb_v6_sample20_density8_rl`, selected from the
same sample20 rollout density and run with `ROLLOUT_N=8`. Training reward did rise:
`critic/score/mean` moved from roughly `0.125-0.20` in early steps to `0.5` by step40, and rollout
density improved to 61/320 mixed `(step, prompt)` groups versus 30/320 in `cr8rl-s20fix`.
Independent EvalScope v6 sample20 still only improved from 0.15 to 0.20 for both step20 and step40.
The step40 passed positions were `[1, 6, 8, 15]`: three of them (`abc392_b`, `abc396_d`,
`abc398_a`) were in the density8 training subset, while base previously passed `[1, 15, 17]`.
Treat this as evidence that full-pass-only RL can overfit learnable prompts when mixed signal exists,
but still does not establish transferable CodeRL improvement on Qwen3-8B-Base.

Two recent failure boundaries matter:

- `TRAIN_BATCH_SIZE=4` fails async rollout chunking because the agent loop has 8 workers; use batch 8 or another
  multiple of 8.
- `gpu_memory_utilization=0.8` with `max_num_seqs=64` can initialize vLLM but OOM when `update_weights`
  wakes KV cache after the actor update.
- For post-train EvalScope LCB on 8B dense checkpoints, prefer an independent checkpoint sweep with explicit
  conservative serve knobs. If `LCB_MAX_TOKENS=8192`, keep `MAX_MODEL_LEN` larger than the output
  budget, for example `MAX_MODEL_LEN=12288`, `MAX_NUM_SEQS=16`, `MAX_NUM_BATCHED_TOKENS=12288`,
  `GPU_MEMORY_UTILIZATION=0.6`, `ENABLE_AUTO_TOOL_CHOICE=0`, and `VLLM_EXTRA_ARGS='--enforce-eager'`.
  Setting `MAX_MODEL_LEN=LCB_MAX_TOKENS` can fail because no room is left for the prompt; disabling eager
  can hit vLLM-Ascend/Triton compile crashes in the current env. The automatic `RUN_LCB_AFTER_TRAIN`
  hook is useful, but the old 30B long-serve defaults can fail after training has already saved checkpoints.

## Read Order

1. `AGENTS.md`: repository rules and Context Hub requirements.
2. `.context-hub/context-packs/KTAscendRL.md`: recent project memory.
3. `scripts/README.md`: executable commands and launch wrappers.
4. `docs/deepresearch_search_r1_baseline.md`: selected DeepResearch baseline and upgrade plan.
5. `docs/browsecomp_evaluation.md`: BrowseComp harness, comparability limits, and cost controls.
6. `stage2plan.md`: broader training options and research direction.

## Current DeepResearch State

Search-R1 baseline is the selected first baseline. Training uses local wiki-18 retrieval through `/retrieve`.
BrowseComp and BrowseComp-Plus are evaluation-only gates, not the current optimization target.

Verified local 4B runs:

- `scripts/submit_deepresearch_search_4b_smoke.sh`: one-step Search-R1 smoke passed.
- `scripts/run_deepresearch_search_r1_4b_node.sh`: 4B short train passed for 3 steps.
- Latest known 4B short-train checkpoint:
  `verl/checkpoints/deepresearch_search_r1_like/search_r1_nq_hotpotqa_4b_short_0521_1310/global_step_3`
- Latest known 4B short-train log:
  `logs/deepresearch_search_4b_train_20260521_131000.log`

The 4B short run reached non-zero reward/update signal at step 2:

- `critic/score/mean=0.0625`
- `critic/score/max=1.0`
- `actor/pg_loss=0.0715`
- `grad_norm=2.64`

Current target scale:

- use 4B for quick validation and ablations;
- use 8B as the main deliverable scale on the available two-NPU machine;
- keep 30B records as historical calibration/diagnostics only unless enough cards become available again.
- latest 8B short train passed for 3 steps:
  `logs/deepresearch_search_8b_train_20260527_150759.log`

## LiveCodeBench Evaluation Notes

Use `LCB_LIMIT` only for smoke checks: it takes the first N rows in the local EvalScope JSONL and can be
biased by benchmark ordering. For low-cost trend checks, prefer deterministic uniform sampling:

```bash
LCB_SAMPLE_SIZE=20 LCB_SAMPLE_SEED=42 bash scripts/eval_remote_sft_benchmarks.sh
```

For Step-3.5 code/agent SFT checkpoints trained from Qwen3 compiled chat records, the assistant side starts
with a `<think>` block. `LCB_ASSISTANT_PREFILL=$'<think>\n'` is available as a diagnostic format-alignment
knob. It is not the same as `/no_think` or `enable_thinking=false`, and should not be mixed into official
score comparisons unless the comparison explicitly names that inference format.

The 2026-05-28 first-20 v6 diagnosis on `qwen3-30b-code-agent-sft-4160` found:

- default 16k: score 0.35, average output about 11122 tokens, many empty code extractions;
- `<think>` prefill 16k: score 0.40, average output about 7110 tokens, fewer empty extractions;
- 30k/32k output windows are not the first fix: 32k can exceed the 32768 context limit, and 30k amplified
  long-thinking stalls on small samples.

The same day deterministic `LCB_SAMPLE_SIZE=20 LCB_SAMPLE_SEED=42` checks found:

- v6 default: score 0.35, 7/20 pass, 10 empty extractions, average output about 11434 tokens;
- v6 with `LCB_ASSISTANT_PREFILL=$'<think>\n'`: score 0.40, 8/20 pass, 6 empty extractions, average
  output about 8081 tokens;
- v5 with `<think>` prefill: score 0.25, 5/20 pass, 8 empty extractions, average output about 8549 tokens.

For Qwen3-8B-Base CodeRL cold-start, the tiny n400/n120 SFT attempts and the larger n1k robust SFT attempt are
negative references. The n1k mix documented in `docs/coderl_robust_cold_start_sft.md` trained successfully
(`5913 / cr8b-robust-sft-mix-n1k-0604`) but failed fixed LCB v6 sample20 at 4k max tokens (`5924`): 0/20, average
output 2362.4 tokens, many `### Response` / `### Answer` / `# YOUR CODE HERE` continuations. Do not use it as RL
initialization.

Before rerunning CodeRL SFT, audit the actual supervised targets and generation-prefix match:

```bash
/path/to/workspace/miniforge3/envs/verl-megatron/bin/python \
  scripts/audit_coderl_sft_masks.py \
  --data-dir data/coderl_robust_sft_mix_n1k_v1 \
  --limit 32 \
  --disable-enable-thinking-key
```

The Megatron SFT wrapper now defaults `DATA_ENABLE_THINKING_KEY=__disabled_enable_thinking__`, because reading
the boolean `enable_thinking=False` column with Qwen3 inserts an empty `<think></think>` in the generation prompt
while the dataset's per-message tokenization trains no such prefix. The loss mask target itself was verified to
hit assistant tokens (`target_mismatch=0` on the audited sample), but the old setting created train/inference
prefix mismatch (`generation_prompt_mismatch=8/8` on the n1k sample).

## Recommended DeepResearch Order

Do not plan new work around 30B. Use this sequence:

1. Run/check 4B smoke if the environment changed.
2. Run 4B short train or inspect the latest 4B short-train result.
3. Run 8B smoke on the local two-NPU machine.
4. Run 8B pilot training.
5. Evaluate selected checkpoints on the fixed Search-R1 benchmark suite and local process diagnostics.
6. Run BrowseComp/BrowseComp-Plus only as final score checks, or after stable Search-R1 improvement.

## 4B Commands

One-step smoke:

```bash
bash scripts/submit_deepresearch_search_4b_smoke.sh
```

Short train with auto-started retriever:

```bash
RUN_MODE=short bash scripts/run_deepresearch_search_r1_4b_node.sh
```

Default short-train settings:

- `TOTAL_TRAINING_STEPS=3`
- `SMOKE_TRAIN_MAX_SAMPLES=64`
- `SMOKE_VAL_MAX_SAMPLES=8`
- `TEST_FREQ=0`
- `SAVE_FREQ=1`

## 8B Commands

One-step smoke:

```bash
RUN_MODE=smoke bash scripts/run_deepresearch_search_r1_8b_node.sh
```

Short train with auto-started retriever:

```bash
RUN_MODE=short bash scripts/run_deepresearch_search_r1_8b_node.sh
```

Pilot train:

```bash
ROLLOUT_N=2 MAX_ASSISTANT_TURNS=4 MAX_RESPONSE_LENGTH=1024 \
SAVE_FREQ=10 TEST_FREQ=10 TOTAL_EPOCHS=1 \
RUN_MODE=train bash scripts/run_deepresearch_search_r1_8b_node.sh
```

The default 8B model path is:

```bash
/path/to/workspace/models/Qwen3-8B
```

The verified two-NPU 8B settings are conservative:

- `TP_SIZE=2`
- `TRAIN_BATCH_SIZE=1`
- `PPO_MINI_BATCH_SIZE=1`
- `ROLLOUT_N=2`
- `FSDP_MODEL_DTYPE=bfloat16`
- `ACTOR_PARAM_OFFLOAD=true`
- `ACTOR_OPTIMIZER_OFFLOAD=true`
- `ROLLOUT_UPDATE_WEIGHTS_BUCKET_MEGABYTES=4096`

Latest 8B short-train checkpoint:

```bash
verl/checkpoints/deepresearch_search_r1_like/search_r1_nq_hotpotqa_8b_short_0527_1507/global_step_3
```

The 8B short train reached non-zero reward/update signal at step 3:

- `critic/score/mean=0.5`
- `critic/score/max=1.0`
- `grad_norm=7.625`
- `response/aborted_ratio=0`

## 30B Historical Commands

30B is not the current target scale. These commands are kept only for historical diagnosis or future runs
with enough cards.

The 30B Instruct model path is:

```bash
/path/to/workspace/models/Qwen3-30B-A3B-Instruct-2507
```

Local/workspace machine should only run `CHECK_ONLY`:

```bash
CHECK_ONLY=1 bash scripts/submit_deepresearch_search_30b_instruct_smoke.sh
CHECK_ONLY=1 bash scripts/submit_deepresearch_search_r1_30b_instruct.sh
```

On a submitted 8-card training task node:

```bash
RUN_MODE=smoke bash scripts/run_deepresearch_search_r1_30b_instruct_node.sh
RUN_MODE=train bash scripts/run_deepresearch_search_r1_30b_instruct_node.sh
```

Common pilot overrides:

```bash
ROLLOUT_N=4 MAX_ASSISTANT_TURNS=4 MAX_RESPONSE_LENGTH=2048 \
SAVE_FREQ=10 TEST_FREQ=10 TOTAL_EPOCHS=1 \
RUN_MODE=train bash scripts/run_deepresearch_search_r1_30b_instruct_node.sh
```

The direct 30B wrapper has a guard and should refuse to run on the local workspace machine unless `CHECK_ONLY=1`, `CLUSTER_RUN=1`, or `ALLOW_LOCAL_30B=1`.

## BrowseComp Cost Controls

Serper credits are limited. Do not run full BrowseComp during routine training.

Use the fixed dev subset:

```bash
export OPENAI_BASE_URL=http://<target-host>:<port>/v1
export OPENAI_API_KEY=EMPTY
export BROWSECOMP_MODEL=<served-model-name>
export SERPER_API_KEY=<serper_api_key>
export BROWSECOMP_SCORER_BASE_URL=http://<judge-host>:30131/v1
export BROWSECOMP_SCORER_API_KEY=<judge_api_key>
export BROWSECOMP_SCORER_MODEL=<judge-model-name>
bash scripts/eval_browsecomp_dev_subset.sh
```

Defaults:

- `BROWSECOMP_LIMIT=20`
- `BROWSECOMP_SEED=20260521`
- `BROWSECOMP_SEARCH_PROVIDER=serper`
- `BROWSECOMP_MAX_SEARCH_CALLS=5`
- `BROWSECOMP_SEARCH_CACHE=eval_results/search_cache/serper_browsecomp_dev.sqlite`

Only expand to 50 questions or full BrowseComp after a fixed Search-R1/local benchmark suite shows stable improvement.

## BrowseComp-Plus Local Fixed Corpus

BrowseComp-Plus is available locally for reproducibility-focused final-score evaluation:

```bash
external/BrowseComp-Plus
```

Local assets are prepared with the official repository and fixed corpus/indexes:

```bash
bash scripts/check_browsecomp_plus_local.sh
```

Expected local state:

- 830 queries in `external/BrowseComp-Plus/topics-qrels/queries.tsv`
- 100195 corpus documents in `external/BrowseComp-Plus/Tevatron/browsecomp-plus-corpus`
- official BM25 and Qwen3-Embedding indexes in `external/BrowseComp-Plus/indexes`
- OpenResearcher-compatible symlinks under `external/OpenResearcher/Tevatron`

If setup needs to be recreated:

```bash
HF_ENDPOINT=https://huggingface.co DOWNLOAD_INDEXES=all \
  bash scripts/setup_browsecomp_plus_local.sh
```

The data/index layer is local and the lightweight local runner has been smoke-tested. Keep this benchmark
out of the routine training loop for now; use it as a final score/retrieval sanity gate after the current
Search-R1 pipeline improves.

Before interpreting BrowseComp-Plus agent scores, run retrieval-only calibration with
`scripts/eval_browsecomp_plus_retrieval.py`. The first validated 50-query Qwen3-Embedding-0.6B dense run
(`seed=20260527`, `depth=1000`) reached evidence recall@1000 `0.6349` and gold recall@1000 `0.6507`.
The local agent runner now accepts `BROWSECOMP_PLUS_RETRIEVER=dense`; BM25 remains useful for smoke tests,
but deeper BM25 retrieval is slow on the local ARM/JDK compatibility path.

## Important Boundaries

- Search-R1 local retrieval training is the active DeepResearch pipeline.
- Search-R1 local retrieval training is not BrowseComp training.
- BrowseComp is a live-web evaluation path and is not directly comparable across search backends.
- BrowseComp-Plus is fixed-corpus local retrieval, but its official answer evaluation uses Qwen3-32B as judge.
- `bing_rss`/`free` search is useful for smoke tests only, not score alignment.
- Do not put API keys, proxy hosts, or private tokens into scripts or docs.
- Do not delete active MathRL, CodeRL, LCB, BrowseComp, or DeepResearch assets. Deprecated CodeRL diagnostics should
  be consolidated into `docs/code_rl_failed_experiments.md` rather than kept as runnable top-level scripts.
- Treat `SandboxFusion/`, `cann-recipes-train/`, and `third_party_megatron/` as vendored unless explicitly targeted.

## Validation Before Handoff

For script-only changes:

```bash
bash -n scripts/<changed-script>.sh
/path/to/workspace/miniforge3/envs/verl-rl-train/bin/python -m py_compile scripts/<changed-python>.py
```

For DeepResearch runner changes:

```bash
bash scripts/check_search_r1_env.sh
CHECK_ONLY=1 bash scripts/submit_deepresearch_search_30b_instruct_smoke.sh
```

If a 4B or 30B DeepResearch job exits during vLLM worker startup with
`libtbe_adapter.so: undefined symbol` or `libop_plugin_atb.so` load errors,
check the top of the training log for Ray `runtime_env.env_vars.LD_LIBRARY_PATH`.
The verified path uses `/usr/local/Ascend/nnal/atb/latest/atb/cxx_abi_1/...`.
The 2026-05-21 failed 4B task used `cxx_abi_0` on the submitted node and died
before model/data/retriever code ran. `scripts/run_deepresearch_search_grpo.sh`
now sources Ascend/NNAL and prepends `ATB_CXX_ABI=1` before Ray starts; keep that
behavior unless the torch-npu/vLLM stack is rebuilt for another ABI.

For local Search-R1/BM25 training, the shared runner sets
`TOOL_ENABLE_GLOBAL_RATE_LIMIT=false` by default. The local retriever does not
need a detached Ray rate-limiter actor, and disabling it avoids noisy
`SearchExecutionWorker`/Ray `SIGABRT` shutdown traces seen in one 4B run. Set it
to `true` only when a real external search backend needs process-wide throttling.

For Context Hub changes:

```bash
python .context-hub/scripts/validate.py
```
