# DeepResearch Search-R1 Baseline And Upgrade Plan

## Scope

The baseline for this repository is Search-R1-style local search RL:

- policy: Qwen3 4B for flow validation, then Qwen3 8B as the active target scale;
- trainer: the existing Ascend-adapted `verl` GRPO runner;
- data: upstream Search-R1 `PeterJinGo/nq_hotpotqa_train`;
- environment: local wiki-18 BM25/e5 retriever served through `/retrieve`;
- reward: exact-match answer reward through the existing `search_r1_like_qa_em` path.

This is intentionally not BrowseComp training and not live-web training. BrowseComp remains an evaluation path.

## Current Verified State

As of 2026-05-21:

- 4B one-step smoke passed with Search-R1 official data and local wiki-18 BM25 retriever.
- 4B short train passed for 3 steps via `scripts/run_deepresearch_search_r1_4b_node.sh`.
- The 4B short run wrote `global_step_1`, `global_step_2`, and `global_step_3`.
- Step 2 had non-zero training signal (`critic/score/mean=0.0625`, `critic/score/max=1.0`, non-zero policy loss and grad norm).
- Search tool calls hit the local `/retrieve` server with HTTP 200 responses.
- 8B wrappers exist for the current two-NPU target scale. 30B scripts exist, but are historical/future-only
  unless enough cards become available.
- A standalone fixed-corpus QA evaluator now exists at `scripts/eval_search_r1_qa.py` with
  `EVAL_TASK=search_r1` in `scripts/run_eval.sh`.
- The fixed-corpus Search-R1 benchmark suite is exposed through `scripts/eval_search_r1_benchmarks.sh`
  and `EVAL_TASK=search_r1_suite`. It splits the upstream test parquet by data source:
  `nq`, `hotpotqa`, `triviaqa`, `popqa`, `2wikimultihopqa`, `musique`, and `bamboogle`.
- The lightweight endpoint evaluator now loads the official-compatible Search-R1 EM reward implementation
  directly from `verl/verl/utils/reward_score/search_r1_like_qa_em.py`. Treat
  `official_em_score_rate` as the primary score; `contains`, `relaxed_*`, `mixed_actions`, and
  `invalid_actions` are diagnostics for protocol/debug analysis.
- `scripts/eval_search_r1_qa.py` supports three protocols. `SEARCH_R1_PROTOCOL=tool_call` is for the
  veRL Search-R1-like `<tool_call>/<tool_response>` prompt format. `SEARCH_R1_PROTOCOL=search_r1`
  is for the original Search-R1 checkpoint protocol from `external/Search-R1`, using
  `<search>/<information>/<answer>` over OpenAI `/v1/completions`. `SEARCH_R1_PROTOCOL=openai_tools`
  uses OpenAI-compatible native function calls with a `search` tool, and is the first SFT-native
  eval profile for checkpoints trained toward Qwen/OpenAI tool-calling rather than XML actions.
- The official Search-R1 checkpoint downloaded for alignment is
  `PeterJinGo/SearchR1-nq_hotpotqa_train-qwen2.5-3b-em-ppo-v0.3`, stored at
  `models/search_r1/SearchR1-nq_hotpotqa_train-qwen2.5-3b-em-ppo-v0.3`.
- On the local two-NPU machine, `npu-smi` shows physical `/dev/davinci6` and `/dev/davinci7`, but
  `torch_npu` exposes logical devices `0` and `1`. Use `ASCEND_RT_VISIBLE_DEVICES=0` for a single-card
  vLLM serve. `ASCEND_RT_VISIBLE_DEVICES=3`, `6`, or `7` causes `Invalid device ID`.
- `scripts/serve_qwen3_30b_sft.sh` sets `PYTHONNOUSERSITE=1`; without it, `/path/to/root/.local` can shadow the
  conda env with `numpy 2.4.x`, causing vLLM-Ascend's `numba` import to fail.
- Remote Qwen3-30B-A3B-Instruct served at `192.168.44.61:30141` responded to manual curl smoke, but the
  first samples showed Search-R1 protocol failures: malformed `(answer) ... </answer>` and mixed
  `<tool_call>` plus `<answer>` in one assistant message. Treat this as a format/tool-use diagnostic,
  not as a BrowseComp/live-search issue.

Key artifacts:

- `logs/deepresearch_search_4b_train_20260521_131000.log`
- `verl/checkpoints/deepresearch_search_r1_like/search_r1_nq_hotpotqa_4b_short_0521_1310/global_step_3`

Standalone fixed-corpus evaluation:

```bash
bash scripts/launch_search_r1_retriever.sh

OPENAI_BASE_URL=http://<host>:<port>/v1 \
OPENAI_API_KEY=EMPTY \
SEARCH_R1_EVAL_MODEL=<served-model-name> \
EVAL_TASK=search_r1 \
bash scripts/run_eval.sh
```

Standalone suite evaluation:

```bash
bash scripts/launch_search_r1_retriever.sh

OPENAI_BASE_URL=http://<host>:<port>/v1 \
OPENAI_API_KEY=EMPTY \
SEARCH_R1_EVAL_MODEL=<served-model-name> \
SEARCH_R1_LIMIT_PER_BENCHMARK=20 \
EVAL_TASK=search_r1_suite \
bash scripts/run_eval.sh
```

Official Search-R1 checkpoint alignment:

```bash
# On a serving node with Ascend devices visible.
ASCEND_RT_VISIBLE_DEVICES=0 \
MODEL_PATH=/path/to/KTAscendRL/models/search_r1/SearchR1-nq_hotpotqa_train-qwen2.5-3b-em-ppo-v0.3 \
SERVED_MODEL_NAME=searchr1-qwen25-3b-em-ppo-v03 \
TENSOR_PARALLEL_SIZE=1 \
ENABLE_AUTO_TOOL_CHOICE=0 \
SERVE_PROFILE=short \
PORT=30141 \
bash scripts/serve_qwen3_30b_sft.sh

# On the eval node.
bash scripts/launch_search_r1_retriever.sh

OPENAI_BASE_URL=http://<serve-host>:30141/v1 \
OPENAI_API_KEY=EMPTY \
SEARCH_R1_EVAL_MODEL=searchr1-qwen25-3b-em-ppo-v03 \
SEARCH_R1_PROTOCOL=search_r1 \
SEARCH_R1_CHAT_TEMPLATE_ENABLE_THINKING=unset \
SEARCH_R1_LIMIT_PER_BENCHMARK=20 \
EVAL_TASK=search_r1_suite \
bash scripts/run_eval.sh
```

2026-05-25 local suite20 alignment run:

- command output root: `eval_results/search_r1_official_model_suite20_0525`
- model served on local NPU with `ASCEND_RT_VISIBLE_DEVICES=0`, port `30141`
- protocol: `SEARCH_R1_PROTOCOL=search_r1`
- all splits had `error_count=0` and `avg_invalid_actions=0.0`
- `official_em_score_rate`: NQ 0.15, HotpotQA 0.40, TriviaQA 0.35, PopQA 0.55,
  2WikiMultiHopQA 0.55, MuSiQue 0.15, Bamboogle 0.25
- This is a protocol/alignment smoke over 20 examples per split, not a full benchmark score.

2026-05-25 local suite50 calibration run:

- command output root: `eval_results/search_r1_official_model_suite50_temp1_0525`
- checkpoint: `models/search_r1/SearchR1-nq_hotpotqa_train-qwen2.5-3b-em-ppo-v0.3`
- protocol: original Search-R1 `<search>/<information>/<answer>` over OpenAI `/v1/completions`
- sampling aligned closer to upstream evaluation: `SEARCH_R1_TEMPERATURE=1.0`,
  `SEARCH_R1_MAX_TOKENS=500`, `SEARCH_R1_MAX_TURNS=4`, retriever `topk=3`
- all splits had `error_count=0`
- `official_em_score_rate`: NQ 0.22, TriviaQA 0.36, PopQA 0.42, HotpotQA 0.44,
  2WikiMultiHopQA 0.38, MuSiQue 0.22, Bamboogle 0.22
- macro/micro average across the 7 x 50 sampled examples: 0.323
- paper reference for Qwen2.5-3B Search-R1 reports `Search-R1-base` average 0.292 and
  `Search-R1-instruct` average 0.327 over full benchmark evaluation. This suite50 run is close
  in average but not distribution-identical: it uses the first 50 rows per split, the local BM25
  retriever, and the OpenAI-compatible endpoint runner instead of upstream veRL validation.
- Treat this as score calibration good enough to validate the local endpoint runner and official
  checkpoint scale. Do not report it as the official reproduced full benchmark score.

2026-05-25 local random suite50 calibration run:

- command output root: `eval_results/search_r1_official_model_suite50_random_seed20260525_0525`
- same checkpoint/protocol/sampling settings as the suite50 run above
- sampling: `SEARCH_R1_RANDOM_SEED=20260525`, 50 random rows per split after `data_source` filtering
- all splits had `error_count=0`
- `official_em_score_rate`: NQ 0.26, TriviaQA 0.64, PopQA 0.30, HotpotQA 0.36,
  2WikiMultiHopQA 0.26, MuSiQue 0.06, Bamboogle 0.26
- macro/micro average across the 7 x 50 random examples: 0.306
- Compared with the first-50 run average 0.323, the aggregate is stable around the Search-R1
  paper's Qwen2.5-3B range, while individual splits have high 50-sample variance. Use at least
  multiple random subsets or a full run for model-to-model conclusions.

2026-05-25 local Qwen3-30B-A3B-Instruct random suite50 run:

- command output root: `eval_results/search_r1_qwen3_30b_instruct_searchr1_random_suite50_0525`
- model served locally from `/path/to/workspace/models/Qwen3-30B-A3B-Instruct-2507` on two Ascend
  NPUs with tensor parallel size 2, port `30141`
- protocol/sampling matched the official-checkpoint random suite50 calibration:
  `SEARCH_R1_PROTOCOL=search_r1`, `SEARCH_R1_RANDOM_SEED=20260525`,
  `SEARCH_R1_TEMPERATURE=1.0`, `SEARCH_R1_MAX_TOKENS=500`, `SEARCH_R1_MAX_TURNS=4`, retriever
  `topk=3`
- all splits had `error_count=0`
- `official_em_score_rate`: NQ 0.30, TriviaQA 0.76, PopQA 0.42, HotpotQA 0.48,
  2WikiMultiHopQA 0.16, MuSiQue 0.14, Bamboogle 0.38
- macro/micro average across the 7 x 50 random examples: 0.377
- diagnostics: macro finish rate 0.837, macro average search calls 1.29, macro invalid actions 0.02
- Compared with the official Search-R1 checkpoint on the identical random suite50 split
  (macro/micro 0.306, macro finish 0.934, macro search calls 2.30), Qwen3-30B-A3B-Instruct has
  stronger parametric QA ability, especially on TriviaQA and HotpotQA, but less reliable
  Search-R1-style search behavior. The main shortfall is multi-hop convergence: 2WikiMultiHopQA
  drops to 0.16 with finish rate 0.58, below the official checkpoint's 0.26 and 0.78.

2026-05-26 local 30B SFT iter11000 random suite50 run:

- command output root: `eval_results/search_r1_qwen3_30b_sft_iter11000_searchr1_random_suite50_0526`
- checkpoint: `/sharedata/sy/code/rl/model/Qwen3-30B-A3B-Base-sft-new-full-iter_0011000-hf`
- model served locally on two Ascend NPUs with tensor parallel size 2, port `30141`, and
  `ENABLE_AUTO_TOOL_CHOICE=0`
- protocol/sampling matched the official-checkpoint and Qwen3-30B-Instruct random suite50 runs:
  `SEARCH_R1_PROTOCOL=search_r1`, `SEARCH_R1_RANDOM_SEED=20260525`,
  `SEARCH_R1_TEMPERATURE=1.0`, `SEARCH_R1_MAX_TOKENS=500`, `SEARCH_R1_MAX_TURNS=4`, retriever
  `topk=3`
- all splits had `error_count=0`
- `official_em_score_rate`: NQ 0.12, TriviaQA 0.58, PopQA 0.14, HotpotQA 0.18,
  2WikiMultiHopQA 0.02, MuSiQue 0.06, Bamboogle 0.24
- macro/micro average across the 7 x 50 random examples: 0.191
- diagnostics: macro finish rate 0.486, macro average search calls 1.97, macro invalid actions 0.67,
  macro mixed actions 0.19
- This checkpoint is not a good Search-R1/DeepResearch agent initialization in the current protocol.
  It searches more often than Qwen3-30B-Instruct but fails to converge, mixes answer/search/thinking
  boundaries, and emits many invalid actions. The most diagnostic failures are 2WikiMultiHopQA
  (0.02 EM, 0.36 finish) and PopQA (0.14 EM, 0.30 finish), both far below the Instruct baseline and
  the official Search-R1 checkpoint on the identical random split.

Failure analysis for the 30B SFT iter11000 run:

- The failure does not look like a bad export or a broken evaluator. The same evaluator, retriever,
  protocol, random seed, and sampling settings produce stable results for the official Search-R1
  checkpoint and Qwen3-30B-A3B-Instruct, while the iter11000 config/tokenizer family and training log
  look normal.
- The saved traces show a protocol-distribution mismatch. Across the 350 random-suite examples,
  iter11000 had first actions `answer=35`, `search=195`, `invalid=104`, `mixed=16`; all actions
  included `invalid=171` and `mixed=65`. It emitted a dangling `</think>` in 86.6% of examples but
  did not start with `<think>` in the sampled traces; 84.6% of examples started with plain reasoning
  text such as "We need to", and 32.9% included meta comments about the search engine or retrieved
  documents. By contrast, Qwen3-30B-A3B-Instruct mostly emitted clean `<search>`/`<answer>` actions
  with almost no invalid/mixed actions, and the official Search-R1 checkpoint emitted matched
  `<think>...</think>` plus clean Search-R1 actions.
- The likely root cause is the prior general Step-3.5 SFT distribution, not raw model capability.
  The iter11000 training log points at the compiled Qwen3 general SFT data under
  `/sharedata/sy/data/Step-3.5-Flash-SFT/compiled/qwen3/general`. Raw and decoded samples from that
  dataset are dominated by hidden `reasoning_content`, OpenHands/repo-agent trajectories, and
  `<tool_call>` style actions, not Search-R1 `<search>/<information>/<answer>` trajectories. In a
  1000-example raw sample, assistant turns contained thousands of `reasoning_content` fields and
  many tool calls, but very few Search-R1-style `<answer>` tags.
- The no-prefill Search-R1 harness was also mismatched with the SFT mask convention. The compiled
  Step-3.5 Qwen3 data stores assistant turns as `<|im_start|>assistant\n<think>\n...`, but labels
  mask out the assistant header and `<think>\n`; supervision starts at the first reasoning token
  such as `We`. That is a valid convention if inference always appends `<think>\n` as the assistant
  prefill. The previous suite50 run stopped the prompt at `<|im_start|>assistant\n`, so dangling
  `</think>` and plain `We need...` starts are partly a harness-entry mismatch, not proof of a
  corrupt checkpoint.
- `scripts/eval_search_r1_qa.py` now has a diagnostic `SEARCH_R1_ASSISTANT_PREFILL` /
  `--search-r1-assistant-prefill` switch. Use `SEARCH_R1_ASSISTANT_PREFILL=$'<think>\n'` when
  evaluating checkpoints trained with the Step-3.5 Qwen3 loss-mask convention. Keep the no-prefill
  results only as "current harness compatibility" numbers. Re-run iter11000 on a small random subset
  with this prefill before deciding whether it is a bad RL initialization.

2026-05-26 follow-up prefill diagnostic:

- `Qwen3-30B-A3B-Base-sft-code-agent-v2-iter_0001040-hf` was evaluated on the same random suite5
  shape with and without `SEARCH_R1_ASSISTANT_PREFILL=$'<think>\n'`. Without prefill, macro official
  EM was 0.071, macro finish 0.457, macro invalid 0.914, macro mixed 0.457. With prefill, on the 6
  completed non-error splits, macro official EM was 0.042, macro finish 0.433, macro invalid 0.733,
  macro mixed 0.300. Prefill improved format somewhat but did not improve QA/search convergence.
- `Qwen3-30B-A3B-Base-sft-new-full-iter_0011000-hf` was re-run on random suite5 with
  `SEARCH_R1_ASSISTANT_PREFILL=$'<think>\n'`: macro official EM 0.143, macro finish 0.343,
  macro invalid 0.343, macro mixed 0.114, macro search calls 2.66. This is much cleaner than the
  no-prefill iter11000 suite50 format diagnostics, so the old no-prefill score should not be used to
 claim a loss-mask bug or fully corrupted checkpoint. However, the model still fails to converge on
  PopQA, 2WikiMultiHopQA, and MuSiQue, usually searching until max turns without answering. Treat the
  remaining issue as Search-R1 agent policy/search-stop mismatch, not primarily a `<think>` boundary
  issue.

2026-05-27 official small-model route reset:

- The `Qwen3-30B-A3B-Base-sft-code-agent-v2-iter_0004160-hf` checkpoint was checked against an
  SFT-native `openai_tools` endpoint protocol. It can call search under a friendlier protocol, but
  it still over-searches, often fails to stop, and hits context limits. Combined with the data audit
  of the Step-3.5 code/agent SFT mix, this checkpoint should not be used as the DeepResearch/Search-R1
  starting point.
- The code/agent SFT selection does contain `tool_agent` data, including `web_research_qa`, but the
  distribution is broad tool use: shell/file-edit/repo issue/API workflows dominate, and the data is
  not aligned with Search-R1/BrowseComp search-read-stop-answer trajectories. The compiled loss mask
  does supervise tool calls in sampled records, so the observed gap is better treated as a data and
  protocol distribution mismatch than as a proven conversion bug.
- The route is reset to official/small models: use `Qwen3-4B-Instruct-2507` to validate local RL wiring
  and `Qwen3-8B` as the active deliverable-scale DeepResearch starting point. The previously recorded
  30B Instruct random suite50 score (`0.377`) remains a historical calibration row, while code-agent
  SFT results are diagnostic only.
- A fresh local 4B Instruct short run completed:
  `verl/checkpoints/deepresearch_search_r1_like/search_r1_qwen3_4b_instruct_short_0527_1036/global_step_3`.
  It ran 3 GRPO steps with local wiki-18 retrieval, no aborts or tracebacks, and non-zero signal at
  step 2 (`critic/score/mean=0.125`, `critic/score/max=1.0`, `grad_norm=3.378`). This confirms the
  official-Instruct Search-R1 training path is alive on the current two-NPU machine.
- After the hardware constraint was clarified, near-term work moved from 30B to 4B/8B. The 8B
  one-step smoke passed on 2026-05-27 with `MODEL_PATH=/path/to/workspace/models/Qwen3-8B`,
  `N_GPUS=2`, `TP_SIZE=2`, `TRAIN_BATCH_SIZE=1`, `ROLLOUT_N=2`,
  `FSDP_MODEL_DTYPE=bfloat16`, actor param/optimizer offload, and
  `ROLLOUT_UPDATE_WEIGHTS_BUCKET_MEGABYTES=4096`. Log:
  `logs/deepresearch_search_8b_train_20260527_113459.log`; checkpoint:
  `verl/checkpoints/deepresearch_search_r1_like/search_r1_nq_hotpotqa_8b_smoke_0527_1134/global_step_1`.
  Earlier 8B attempts found two necessary settings: the rollout weight bucket must exceed the
  embedding shard size, and FSDP model dtype must be bfloat16 rather than the default fp32 to avoid
  Adam-state NPU OOM.
- A fresh local 8B short run then completed 3 GRPO steps:
  `verl/checkpoints/deepresearch_search_r1_like/search_r1_nq_hotpotqa_8b_short_0527_1507/global_step_3`.
  It ran with local wiki-18 retrieval, no aborts or tracebacks, and non-zero signal at step 3
  (`critic/score/mean=0.5`, `critic/score/max=1.0`, `grad_norm=7.625`). Log:
  `logs/deepresearch_search_8b_train_20260527_150759.log`; summary:
  `logs/deepresearch_search_8b_train_20260527_150759.summary.txt`.

## SFT Boundary

There are three different "SFT" meanings that should not be mixed:

- The existing `30b_sft` model path is a policy initialization checkpoint already produced by prior company SFT. It is not a new Search-R1 SFT stage.
- The official verl Search-R1-like example starts from an instruction model and runs GRPO with tool use; it does not require a separate SFT stage for the baseline.
- A new tool-use SFT stage is only a cold-start fallback if the chosen policy cannot reliably follow the tool-call or final-answer format.

For the first baseline, skip new SFT and run:

1. Qwen3-4B-Instruct-2507 Search-R1 GRPO to validate the full RL flow.
2. Qwen3-8B Search-R1 GRPO for the target model.
3. Optionally compare against historical 30B rows only when enough cards are available.

Add SFT only if diagnostics show format/tool-call failure, for example:

- the model rarely emits valid tool calls;
- the model does not produce `<answer>...</answer>`;
- rollout reward is dominated by format failures rather than wrong answers;
- search actions collapse to empty or malformed queries.

If needed, cold-start SFT should be built from successful Search-R1/OpenSeeker-style trajectories and kept small. Its purpose is to teach interaction format and tool-use behavior, not to solve the task by imitation.

## Baseline Wiring

The integration is deliberately narrow and reuses verl's official Search-R1-like example:

- `scripts/download_search_r1_assets.sh`: downloads optional wiki-18 retriever assets.
- `scripts/prepare_search_r1_official_data.sh`: thin wrapper around `verl/examples/data_preprocess/preprocess_search_r1_dataset.py`.
- `scripts/launch_search_r1_retriever.sh`: starts `verl/examples/sglang_multiturn/search_r1_like/local_dense_retriever/retrieval_server.py`.
- `scripts/submit_deepresearch_search_r1_4b.sh`: runs the Search-R1 baseline on Qwen3-4B.
- `scripts/run_deepresearch_search_r1_4b_node.sh`: starts the retriever and runs 4B smoke/short/train modes.
- `scripts/submit_deepresearch_search_r1_8b.sh`: runs the Search-R1 baseline on Qwen3-8B.
- `scripts/submit_deepresearch_search_8b_smoke.sh`: one-step 8B smoke wrapper.
- `scripts/run_deepresearch_search_r1_8b_node.sh`: starts the retriever and runs 8B smoke/short/train modes.
- `scripts/submit_deepresearch_search_r1_30b_instruct.sh`: runs the same baseline on Qwen3-30B-A3B-Instruct-2507.
- `scripts/submit_deepresearch_search_30b_instruct_smoke.sh`: one-step 30B Instruct smoke wrapper.
- `scripts/run_deepresearch_search_r1_30b_instruct_node.sh`: 8-card task-node entrypoint for 30B Instruct.
- `scripts/submit_deepresearch_search_r1_30b_sft.sh`: runs the same baseline on the 30B SFT checkpoint.

`scripts/run_deepresearch_search_grpo.sh` is the shared GRPO runner. It supports `PREBUILT_PARQUET=1`
for Search-R1 official parquet and explicitly prepares Ascend/NNAL ATB before Ray starts. Keep
`ATB_CXX_ABI=1` unless the torch-npu/vLLM stack is rebuilt for another ABI; a 2026-05-21 4B task
failed during vLLM worker init because the submitted node inherited `cxx_abi_0`.

## Upgrade Slots

### ZeroSearch

What it changes: replace real-time retrieval with a simulated search module that returns relevant and noisy documents, reducing external search cost and making the environment controllable.

Where it attaches here:

- replace or wrap `RETRIEVAL_SERVICE_URL`;
- keep the same `SearchTool` schema;
- add difficulty/noise controls to the retriever service;
- use the same GRPO runner and EM reward at first.

First implementation target: a local simulated retriever behind `/retrieve` with `difficulty`, `noise_ratio`, and `gold_in_topk` knobs.

### LiteResearcher

What it changes: train in a local virtual search/browse world rather than live web, with explicit Search/Browse primitives and tasks that exercise direct retrieval, aggregation, enumeration, cross-verification, and statistics.

Where it attaches here:

- extend the current search-only tool set to `search` plus `open` after the baseline is stable;
- replace wiki-18-only corpus with a local virtual world corpus;
- add task taxonomy fields to parquet `extra_info`;
- add per-task metrics for search breadth, browse depth, and evidence coverage.

First implementation target: add an `open(doc_id)` tool and evidence coverage metrics, not a full 32M-page web clone.

### DR Tulu

What it changes: moves beyond short-form QA RLVR by using evolving rubrics for open-ended long-form research answers.

Where it attaches here:

- keep Search-R1 QA as stage 1;
- add a stage 2 reward manager that can call a rubric/judge model;
- store rubric state in `extra_info` or a sidecar run artifact;
- evaluate with BrowseComp/GAIA-style tasks, not train directly on BrowseComp private labels.

First implementation target: static rubric scoring for citation quality and evidence sufficiency before evolving rubrics.

### Atom-Searcher / Research-Venus

What it changes: adds process reward over atomic thoughts such as plan, observe, verify, and synthesize, reducing reward sparsity.

Where it attaches here:

- add optional structured thought tags to the prompt;
- add a custom reward function combining outcome EM with process scores;
- start with cheap rule/process heuristics, then optionally plug in an RRM.

First implementation target: reward schedule `process_weight -> outcome_weight` across training steps.

### MiroThinker

What it changes: treats interaction depth as a scaling axis: more tool calls, longer context, and deeper verification improve research-agent performance.

Where it attaches here:

- increase `MAX_ASSISTANT_TURNS`, context length, and tool budget after 4B stability;
- track tool calls per successful episode;
- use BrowseComp/GAIA-style evaluations to measure whether deeper interaction actually helps.

First implementation target: controlled ablation over `MAX_ASSISTANT_TURNS` and `TOOL_TOPK`, not immediate 300+ tool-call agents.

## Near-Term Order

1. Search-R1 local baseline on 4B with a one-step smoke; disable validation during the smoke to avoid full val-set rollout. Done.
2. Search-R1 local baseline on 4B short train to verify multi-step reward/update/checkpoint behavior. Done.
3. Search-R1 local baseline on 8B with a one-step smoke, then pilot training.
4. Evaluate selected checkpoints on the fixed BrowseComp dev subset with Serper cache and search budget.
5. Add ZeroSearch-style simulated retriever as a drop-in `/retrieve` replacement.
6. Add LiteResearcher-style `open` tool and evidence coverage metrics.
7. Add process/rubric reward after the environment and metrics are stable.

## References

- Search-R1: https://arxiv.org/abs/2503.09516
- ZeroSearch: https://arxiv.org/abs/2505.04588
- LiteResearcher: https://arxiv.org/abs/2604.17931
- DR Tulu: https://arxiv.org/abs/2511.19399
- Atom-Searcher: https://arxiv.org/abs/2508.12800
- MiroThinker: https://github.com/MiroMindAI/MiroThinker
