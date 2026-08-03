# DeepResearch Iteration Roadmap

Date: 2026-05-27

## Current Decision

Use small official Qwen3 models as the DeepResearch/Search-R1 starting point:

- `Qwen3-4B-Instruct-2507` for fast local wiring, reward, and instrumentation iteration.
- `Qwen3-8B` for the main deliverable checkpoint if it fits the available two-NPU machine.

Do not use `Qwen3-30B-A3B-Base-sft-code-agent-v2` as the main agent initialization.
Do not plan near-term work around 30B, because the current available hardware does not have enough cards.

Reason:

- 4B Instruct has already completed a fresh short GRPO run on the local two-NPU machine and produced
  non-zero signal at step 2.
- 8B is the largest currently practical local target and should be used for the reportable model once
  4B wiring and diagnostics are stable.
- Qwen3-30B-A3B-Instruct has a useful historical Search-R1 random suite50 score (`0.377`), but it is
  now only a calibration/reference row rather than the active training target.
- `iter11000` and code-agent SFT checkpoints show search-stop and protocol-distribution mismatch.
- The code-agent SFT data is broad tool-use data, not Search-R1/BrowseComp search-read-stop-answer data.

## Target Deliverables

The final output should have three concrete parts.

### Deliverable 1: Search-Capable DeepResearch Model

Goal: produce one checkpoint that works under local fixed-corpus evaluation and also behaves as a free-form search
agent with external search APIs such as Serper.

Minimum acceptance:

- Search-R1 fixed 7-benchmark suite is reported with exact config, checkpoint path, seed/subset, and retriever;
- BrowseComp/BrowseComp-Plus or OpenResearcher-style final score is reported with fixed scorer and fixed search backend;
- the serving path supports the intended search-agent protocol, including external web search;
- traces show valid search-read-answer behavior rather than only lucky direct-answer cases;
- failures are labeled by parser, retrieval, context, stop policy, or answer extraction.

### Deliverable 2: High-Quality SFT Trajectory Set

Goal: preserve successful and instructive search-agent rollouts as reusable supervised data.

Minimum acceptance:

- trajectories use a stable schema for prompt, tool calls, observations, final answer, reward, and metadata;
- each trajectory records model checkpoint, dataset, qid, search backend, scorer, and pass/fail reason;
- successful trajectories are separated from failed but diagnostic trajectories;
- loss-mask conversion is explicitly verified for tool calls, thinking/prefill tokens, and final answers;
- data is versioned by generation run, not mixed silently across harness variants.

Preferred sources:

- correct Search-R1 and HotpotQA/NQ-style local-corpus rollouts;
- correct BrowseComp/OpenResearcher-style external-search rollouts;
- selected failure-repair traces only when they teach useful search or stop behavior.

### Deliverable 3: Complete Iteration Record

Goal: make the training path reproducible and auditable.

Minimum acceptance:

- every baseline, training run, checkpoint evaluation, and harness change has a dated note;
- run records include exact command, model path, data path, git state, NPU topology, and service endpoints;
- metrics include both final accuracy and agent process metrics;
- negative results are recorded when they change direction;
- documentation states whether a number is local-harness, Search-R1-aligned, OpenResearcher-aligned, or BrowseComp dev.

## Iteration Lanes

### Lane A: 4B/8B Official-Model Search-R1 RL

Purpose: get a stable, reportable DeepResearch RL curve on hardware we can actually use.

This is the main line.

Immediate steps:

1. Keep 4B Instruct as the fast local wiring and ablation model.
2. Run 8B smoke on the local two-NPU machine.
3. Run 8B pilot training on Search-R1 NQ/HotpotQA.
4. Evaluate checkpoints on the fixed Search-R1 7-benchmark suite.
5. Only after Search-R1 improves, run BrowseComp-family final score checks.

First training target:

- `Qwen3-4B-Instruct-2507` for quick changes
- `Qwen3-8B` for the main checkpoint
- local wiki-18 retrieval
- Search-R1 official parquet
- GRPO through the existing Ascend-adapted verl stack

Recommended pilot shape:

- 4B: `ROLLOUT_N=4`
- 8B: `ROLLOUT_N=2`
- `MAX_ASSISTANT_TURNS=4`
- `MAX_RESPONSE_LENGTH=1024`
- `SAVE_FREQ=10`
- `TEST_FREQ=10`
- `TOTAL_EPOCHS=1`

Verified 8B memory-critical settings:

- `FSDP_MODEL_DTYPE=bfloat16`
- `ACTOR_PARAM_OFFLOAD=true`
- `ACTOR_OPTIMIZER_OFFLOAD=true`
- `ROLLOUT_UPDATE_WEIGHTS_BUCKET_MEGABYTES=4096`

Promotion criteria:

- training has non-zero reward on more than isolated steps;
- no abnormal rollout aborts;
- Search-R1 7-suite checkpoint beats the base Instruct endpoint baseline on at least macro average or selected multi-hop sets;
- no large regression in finish rate or invalid action rate.

Exit criteria:

- if 8B pilot cannot produce non-zero reward despite 4B working, debug rollout/training config before adding new algorithms;
- if 8B improves NQ/HotpotQA but regresses multi-hop badly, move to Lane B instrumentation before scaling steps.

### Lane B: SearchAgent-Zero Style Instrumentation And Loop Control

Purpose: make agent failures measurable before adding heavier reward or long-horizon training.

This is the first upgrade line after Lane A smoke works.

Backport order:

1. Abnormal trajectory metrics:
   - searched query count
   - tool parser error count
   - too many tool calls
   - too many turns
   - response truncation
   - too long sequence
   - duplicate query / duplicate result
2. Loop controls:
   - max queries per tool call
   - duplicate query accounting
   - turn-limit schedule
3. Only then add penalties or credit assignment.

Why this comes before summary compression:

- Current failures are often over-searching, not just context length.
- If we compress observations before measuring behavior, we hide the actual failure mode.

Promotion criteria:

- every training/eval run reports action-level diagnostics;
- Search-R1 7-suite summaries include format, finish, search budget, and truncation metrics;
- the metrics explain whether failures are search recall, answer extraction, stop policy, or parser failures.

### Lane C: Reward Densification

Purpose: reduce sparse EM-only learning failure.

This should be tested on 4B before 8B.

Candidate reward additions:

1. Exact match stays the primary outcome metric.
2. Add normalized F1 / substring as a training reward component.
3. Add final-answer-format reward only if format failures dominate.
4. Add search-budget penalty only after Lane B metrics prove over-searching.

Do not add all at once. Run ablations:

- EM only
- EM + F1
- EM + F1 + stop/search budget

Promotion criteria:

- 4B reward becomes non-zero more often without raising invalid action rate;
- 8B pilot shows better reward density without collapsing into short guesses;
- evaluation EM improves, not only training reward.

### Lane D: Search Result Summary Compression

Purpose: support longer-horizon tasks after short Search-R1 behavior is stable.

This is not the first fix for current failures.

Add after:

- 8B Search-R1 pilot has a stable baseline;
- Lane B metrics show context/truncation is a limiting factor;
- BrowseComp dev or BrowseComp-Plus needs longer interaction horizon.

Implementation direction:

- backport SearchAgent-Zero style `enable_tool_response_summary`;
- support self-summary first;
- keep external summarizer optional;
- log raw and summarized observation sizes.

Promotion criteria:

- context overflow decreases;
- answer accuracy does not drop on short Search-R1;
- BrowseComp dev evidence-reading cases improve.

### Lane E: Search-Agent SFT Cold Start

Purpose: repair data/protocol mismatch if official Instruct or RL alone cannot learn stable tool behavior.

This is a fallback or later transferability line, not the current main line.

Use only if:

- official Instruct has format/tool-call failures under the training loop;
- RL needs too many steps to learn valid action boundaries;
- we need a reusable internal SFT recipe for another base model.

Data requirements:

- successful Search-R1/OpenSeeker/OpenResearcher-style trajectories;
- search/read/stop/final-answer structure;
- loss mask verified on tool calls and final answers;
- small, high-precision set before large noisy mix.

Avoid:

- broad code-agent tool data as a substitute for search-agent data;
- mixing repo-edit/shell/customer-service tool tasks and expecting BrowseComp behavior;
- training a large SFT before fixed eval baselines exist.

Promotion criteria:

- format success improves against Instruct;
- Search-R1 7-suite macro improves, especially multi-hop;
- BrowseComp dev improves under the same search/scorer settings.

### Lane F: BrowseComp / OpenResearcher Alignment

Purpose: make external DeepResearch numbers meaningful.

This is an evaluation and product-facing line, not the first training loop.

Use BrowseComp dev only after:

- Search-R1 local suite improves;
- agent loop metrics are stable;
- scorer and search backend are fixed.

Keep:

- Serper search cache;
- strong external judge;
- fixed dev subset first;
- no full BrowseComp until there is stable subset improvement.

Promotion criteria:

- dev subset improves on same qids/search cache/scorer;
- traces show better evidence reading, not just different search luck;
- results are clearly labeled as local harness or OpenResearcher-aligned.

### Lane G: CodeRL + DeepResearch Merge

Purpose: final delivery as one model, not two separate task models.

Do not start until both task-specific RL lines have useful checkpoints.

Preferred order:

1. Validate merge mechanics on 4B.
2. Try task arithmetic / TIES on 4B/8B deltas if both RL deltas are small and stable.
3. If merge is unstable, switch to rejection-sampled SFT from successful CodeRL and DeepResearch rollouts.

Promotion criteria:

- merged model preserves most CodeRL gain;
- merged model preserves most DeepResearch gain;
- no severe general instruction regression in smoke tests.

## Recommended Execution Order

### Phase 0: Lock Baselines

Status: mostly done for Search-R1 endpoint calibration, but the active scale has changed to 4B/8B.

Remaining:

- keep `Qwen3-4B-Instruct-2507` as the fast iteration row;
- keep `Qwen3-8B` as the active target row; 8B smoke and 3-step short train have both passed locally;
- keep `Qwen3-30B-A3B-Instruct-2507` as a historical calibration row only;
- keep `iter11000` and code-agent SFT as diagnostic rows, not candidate starts;
- refresh docs whenever a random suite50 or full suite result is added.

### Phase 1: 8B Smoke And Pilot

Run:

```bash
RUN_MODE=smoke bash scripts/run_deepresearch_search_r1_8b_node.sh
```

Then:

```bash
ROLLOUT_N=2 MAX_ASSISTANT_TURNS=4 MAX_RESPONSE_LENGTH=1024 \
SAVE_FREQ=10 TEST_FREQ=10 TOTAL_EPOCHS=1 \
RUN_MODE=train bash scripts/run_deepresearch_search_r1_8b_node.sh
```

Decision after pilot:

- reward non-zero and stable: continue to 100-300 steps;
- reward sparse: test Lane C on 4B, then 8B;
- invalid/search-stop failures: implement Lane B before scaling.

### Phase 2: Instrument First Upgrade

Backport Lane B metrics into the current local `tool_agent` path.

Do not replace local verl.

Decision after instrumentation:

- failures mostly parser/format: consider Lane E small SFT;
- failures mostly over-search/turn-limit: add loop controls;
- failures mostly context/truncation: add Lane D summary compression;
- failures mostly wrong answer despite good evidence: add reward/evidence shaping.

### Phase 3: Long-Horizon / Final-Score Evaluation

Run BrowseComp and BrowseComp-Plus only after Phase 1/2 produces a better Search-R1 checkpoint.

Keep BrowseComp-family benchmarks as:

- final score checks;
- occasional trend monitors after Search-R1 improves;
- trace-quality audit;
- final external-facing benchmark.

Not as:

- the first training signal;
- the current pipeline optimization target;
- the only measure of early agent progress.

## Near-Term Priority

1. Run 8B Search-R1 smoke on the local two-NPU machine.
2. Run 8B pilot.
3. Add SearchAgent-Zero-style diagnostics.
4. Decide reward densification vs loop-control based on metrics.
5. Only then add summary compression or BrowseComp-family final-score evaluation.

## Non-Priorities For Now

- more code-agent SFT on the same broad data mix;
- near-term 30B training without enough cards;
- full BrowseComp/BrowseComp-Plus runs before local Search-R1 improvement;
- wholesale SearchAgent-Zero repo replacement;
- multi-task CodeRL + DeepResearch RL in one training run;
- MoE merge experiments before both source RL checkpoints are useful.
