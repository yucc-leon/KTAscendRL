# LCB Sentinel v0

## Purpose

LCB Sentinel is a fast correlated execution set for reasoning-model iteration. It answers one narrow question:

> Is this checkpoint likely moving in the same direction as the target LiveCodeBench score?

It is not a capability diagnosis benchmark and it is not a replacement for formal LCB.

## Separation of Roles

| layer | primary question | output | failure mode |
|---|---|---|---|
| LCB Sentinel | should we spend a full LCB run? | fast trend score | can overfit to target-like artifacts |
| Capability Spectrum | what training capability is missing? | ability vector and bottleneck deltas | may not predict formal score |
| Formal LCB | what is the reportable score? | pass@1 / pass@k | expensive and slow |

The sentinel may look closer to LCB than the capability spectrum, but it must stay frozen, held out from training, and
reported as a monitor rather than a score claim.

## Data Rules

- Do not build sentinel items from the final LCB lockbox.
- Prefer old LCB windows, clean decontaminated CodeRL/KodCode pools, and synthetic variants whose source is outside
  the lockbox.
- Keep item provenance, source window, task type, and capability tags.
- Do not train on sentinel items or on model failures from sentinel items.
- Refreshing the sentinel requires re-running historical checkpoints and documenting the old-vs-new correlation.

## Candidate Pool

Initial target size:

- 100-300 deterministic execution items.
- Each item should run with a small token budget such as 2048-4096 tokens.
- Include both stdin and call-based protocol items if the target LCB slice includes both.
- Include cheap metadata: `task_type`, `domain_level`, `capability_tags`, `source_window`, and estimated runtime.

Avoid items that are:

- solved by every checkpoint,
- failed by every checkpoint,
- dominated by formatting only unless protocol following is the explicit target,
- generated from the target lockbox.

## Calibration Inputs

Use at least 6-10 checkpoints when possible:

- base model,
- SFT checkpoints,
- RL early/mid/late checkpoints,
- POPE or exploration variants,
- known bad or regressed checkpoints.

For each checkpoint collect:

- per-item deterministic pass score on the candidate pool,
- target LCB score on a fixed calibration slice or full formal run,
- optional latency, output length, truncation, extraction error, and protocol error.

With fewer than 6 checkpoints, treat item selection as provisional.

## Selection Metrics

The selector ranks candidate items by:

- positive Spearman correlation with target scores,
- Kendall rank agreement,
- pairwise checkpoint-order accuracy,
- non-zero variance across checkpoints,
- optional bucket diversity.

The selected set is evaluated by aggregate mean score across selected items, then compared against target LCB using:

- Spearman correlation,
- Kendall tau,
- pairwise checkpoint-order accuracy,
- bootstrap confidence interval over selected items.

## Current Tool

`scripts/select_lcb_sentinel.py` consumes existing scorer details files:

```bash
python scripts/select_lcb_sentinel.py \
  --target-scores data/lcb_sentinel/target_scores.json \
  --score-file base=outputs/candidate_pool/base.details.jsonl \
  --score-file step200=outputs/candidate_pool/step200.details.jsonl \
  --score-file pope60=outputs/candidate_pool/pope60.details.jsonl \
  --metadata data/lcb_sentinel/candidate_pool.jsonl \
  --max-items 30 \
  --max-per-bucket 8 \
  --min-models 6 \
  --output outputs/lcb_sentinel/selection.json \
  --report outputs/lcb_sentinel/selection.md
```

Accepted target score formats:

```json
{
  "base": 0.206,
  "step200": 0.313,
  "pope60": 0.3435
}
```

or JSONL rows with `model_id` and `target_score`.

Accepted per-checkpoint details rows use `sample_id` or `item_id` plus `score`, matching
`scripts/score_lcb_semantic_proxy.py` output.

EvalScope LCB review files can be converted with:

```bash
python scripts/convert_evalscope_lcb_reviews.py \
  --review eval_results/<run>/reviews/<model>/live_code_bench_official_v5_20240801_20250131.jsonl \
  --model-id <model> \
  --output outputs/lcb_sentinel/<model>.details.jsonl
```

## Empirical Check 2026-07-07

Two offline checks were run from existing EvalScope outputs.

### Old-Window Sentinel

Candidate items: full official v5 window, 279 items.

Target: full official v6 score.

Historical checkpoints: 10 paired full-v5/full-v6 runs.

Selected output:

- data file: `data/evalscope_lcb_sentinel_v0/official_v5_20240801_20250131.jsonl`
- manifest: `data/evalscope_lcb_sentinel_v0/manifest.json`
- selection report: `outputs/lcb_sentinel_v0_v5_to_fullv6/selection_v5_items_predict_fullv6.md`

Result:

| set | items | Spearman vs full-v6 | Kendall | pairwise order acc |
|---|---:|---:|---:|---:|
| all v5 | 279 | 0.826 | 0.667 | 0.837 |
| random v5 subsets | 30 | median 0.792 | - | - |
| selected sentinel | 30 | 0.972 | 0.929 | 0.953 |

Bootstrap over selected items: Spearman p05/p50/p95 = 0.916 / 0.966 / 0.972.

Interpretation:

- Old-window execution items can form a useful internal fast gate for full-v6 movement.
- The 30-item set is provisional because it was selected on only 10 historical checkpoints.
- Treat it as a run gate, not a reportable score.

### External Holdout Check

Two checkpoints that were not part of the 10-checkpoint selection set were run on the frozen 30-item sentinel.

| model | formal full-v6 score | sentinel score | sentinel correct items | runtime | avg output tokens |
|---|---:|---:|---|---:|---:|
| `rl-step200-sentinel` | 0.3130 | 0.2667 | 8/30 | 5m01s | 3439 |
| `pope-step60-sentinel` | 0.3435 | 0.2667 | 8/30 | 5m10s | 3459 |

Artifacts:

- `eval_results/lcb_rl-step200-sentinel_official_v5_20240801_20250131_0707_1029`
- `eval_results/lcb_pope-step60-sentinel_official_v5_20240801_20250131_0707_1040`

Item-level comparison:

- Shared correct items: 16, 18, 25, 26, 27, 28, 29.
- `rl-step200-sentinel` only: 6.
- `pope-step60-sentinel` only: 13.

Interpretation:

- This is a negative holdout result for fine-grained ranking: the sentinel did not reproduce the formal full-v6
  ordering `pope-step60 > rl-step200`.
- It is not a cache or server issue; the two runs differ on one item each and tie in aggregate.
- The score gap on formal full-v6 is only 0.0305, so a 30-item sentinel has coarse resolution and substantial
  item-sampling variance for small checkpoint deltas.
- The selected set is still useful as a cheap smoke/run gate, but it is not yet reliable enough to decide between
  close POPE/RL variants without either more items, repeated sampling, or a more exploration-sensitive candidate pool.
- More than half of generations hit the 4096-token cap, so reasoning-model quick tests should track truncation and may
  need a separate `8192`-token sensitivity pass.

### Same-Window Fast Sanity Check

Candidate items: fast official v6, 64 items.

Target: fast official v5 score on the same 16 checkpoint variants.

Result:

| set | items | Spearman vs v5-fast | Kendall | pairwise order acc |
|---|---:|---:|---:|---:|
| all v6-fast | 64 | 0.073 | 0.045 | 0.523 |
| selected v6-fast | 20 | 0.222 | 0.175 | 0.581 |

Interpretation:

- Directly selecting from the target-like v6 fast window is not robust across windows.
- For anti-overfitting purposes, old-window sentinel construction is the better default.

## Sentinel v1 Stratified 80-Item Check

The v0 30-item set had too little resolution for close checkpoints. v1 keeps the same old-window construction but:

- expands from 30 to 80 items,
- adds metadata buckets from the original EvalScope rows,
- caps selection concentration by `platform:difficulty:protocol`,
- keeps target selection on historical full-v6 scores only.

Artifacts:

- metadata: `outputs/lcb_sentinel_v1_stratified/metadata_v5.jsonl`
- selection: `outputs/lcb_sentinel_v1_stratified/selection_v5_items80_predict_fullv6.json`
- report: `outputs/lcb_sentinel_v1_stratified/selection_v5_items80_predict_fullv6.md`
- EvalScope subset: `data/evalscope_lcb_sentinel_v1/official_v5_20240801_20250131.jsonl`
- manifest: `data/evalscope_lcb_sentinel_v1/manifest.json`

Selection command:

```bash
python scripts/select_lcb_sentinel.py \
  --target-scores outputs/lcb_sentinel_v0_v5_to_fullv6/target_scores_full_v6.json \
  --metadata outputs/lcb_sentinel_v1_stratified/metadata_v5.jsonl \
  --max-items 80 \
  --max-per-bucket 18 \
  --min-models 10 \
  --min-variance 0.05 \
  --min-mean 0.05 \
  --max-mean 0.95 \
  --output outputs/lcb_sentinel_v1_stratified/selection_v5_items80_predict_fullv6.json \
  --report outputs/lcb_sentinel_v1_stratified/selection_v5_items80_predict_fullv6.md \
  --score-file ...
```

Historical calibration:

| set | items | Spearman vs full-v6 | Kendall | pairwise order acc | bootstrap Spearman p05/p50/p95 |
|---|---:|---:|---:|---:|---:|
| selected v0 | 30 | 0.972 | 0.929 | 0.953 | 0.916 / 0.966 / 0.972 |
| selected v1 | 80 | 0.966 | 0.907 | 0.953 | 0.884 / 0.939 / 0.976 |

v1 bucket distribution:

| bucket | items |
|---|---:|
| `atcoder:medium:stdin` | 18 |
| `atcoder:easy:stdin` | 18 |
| `leetcode:easy:call` | 16 |
| `atcoder:hard:stdin` | 14 |
| `leetcode:medium:call` | 11 |
| `leetcode:hard:call` | 3 |

External holdout validation:

| model | formal full-v6 score | fast-v6 score | v0 30-item score | v1 80-item score | v1 correct items | v1 runtime | avg output tokens | p50 output tokens |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `rl-step200` | 0.3130 | - | 0.2667 | 0.4250 | 34/80 | 10m37s | 2858 | 4096 |
| `pope-step60` | 0.3435 | 0.3125 | 0.2667 | 0.4500 | 36/80 | 11m15s | 2924 | 4096 |
| `pope-exp-step80` | - | 0.2031 | - | 0.4625 | 37/80 | 18m22s on 2-card serve | 2485 | 2188 |

Item-level comparison:

- Shared correct items: 28.
- `rl-step200` only: 6 selected positions.
- `pope-step60` only: 8 selected positions.

Interpretation:

- v1 reproduces the formal full-v6 direction `pope-step60 > rl-step200`, unlike v0.
- The margin is still small: 2/80 = 0.025. With the current 3-item decision margin this is an `uncertain` gate, not
  a positive decision. Treat differences below 3 items as noisy unless repeated or supported by a formal run.
- `pope-exp-step80` is a direct caution against ranking by raw sentinel score: it scores 37/80 on v1, one item above
  `pope-step60`, while its fast-v6 score is only 0.2031. The pairwise gate still returns `uncertain` because the
  margin is only 1 item, but raw score sorting would be a false-positive checkpoint-selection signal.
- v1 is roughly 2x the v0 wall time, but still much cheaper than full-v6.
- p50 output length is still exactly 4096 for both holdout checkpoints, so truncation remains a real confound.
  The `8192` sensitivity pass was not run because v1 already recovered the target ordering; run it only when v1
  disagrees with a high-priority checkpoint decision.

## Diagnostic Summary Layer

`scripts/summarize_lcb_sentinel.py` summarizes execution-only sentinel runs into a gate verdict and coarse diagnosis.
It does not judge correctness with an LLM. Correctness still comes from the EvalScope LCB execution result in the
review files.

Current diagnostic artifact:

- markdown: `outputs/lcb_sentinel_v1_stratified/diagnostic_step200_vs_pope60.md`
- json: `outputs/lcb_sentinel_v1_stratified/diagnostic_step200_vs_pope60.json`
- three-model markdown: `outputs/lcb_sentinel_v1_stratified/diagnostic_step200_vs_pope60_vs_popeexp80.md`
- step60-vs-step80 gate: `outputs/lcb_sentinel_v1_stratified/diagnostic_pope60_vs_popeexp80.md`

Command:

```bash
python scripts/summarize_lcb_sentinel.py \
  --dataset data/evalscope_lcb_sentinel_v1/official_v5_20240801_20250131.jsonl \
  --review rl-step200=eval_results/lcb_rl-step200-sentinel-v1_official_v5_20240801_20250131_0707_1118/reviews/rl-step200-sentinel-v1/live_code_bench_official_v5_20240801_20250131.jsonl \
  --review pope-step60=eval_results/lcb_pope-step60-sentinel-v1_official_v5_20240801_20250131_0707_1132/reviews/pope-step60-sentinel-v1/live_code_bench_official_v5_20240801_20250131.jsonl \
  --eval-report rl-step200=eval_results/lcb_rl-step200-sentinel-v1_official_v5_20240801_20250131_0707_1118/reports/rl-step200-sentinel-v1/live_code_bench.json \
  --eval-report pope-step60=eval_results/lcb_pope-step60-sentinel-v1_official_v5_20240801_20250131_0707_1132/reports/pope-step60-sentinel-v1/live_code_bench.json \
  --gate-margin-items 3 \
  --min-bucket-n 4 \
  --output-json outputs/lcb_sentinel_v1_stratified/diagnostic_step200_vs_pope60.json \
  --output-md outputs/lcb_sentinel_v1_stratified/diagnostic_step200_vs_pope60.md
```

Current output:

| model | pass | score | Wilson 95% | error codes | p50 output tokens | truncation risk |
|---|---:|---:|---:|---|---:|---|
| `rl-step200` | 34/80 | 0.4250 | 0.3226..0.5343 | `-2:4, -4:42, none:34` | 4096 | true |
| `pope-step60` | 36/80 | 0.4500 | 0.3458..0.5588 | `-2:4, -4:40, none:36` | 4096 | true |
| `pope-exp-step80` | 37/80 | 0.4625 | 0.3575..0.5710 | `-2:8, -4:35, none:37` | 2188 | false |

Gate verdict: `uncertain`, because `pope-step60` is ahead by only 2 items and the margin is 3 items.
For `pope-step60` vs `pope-exp-step80`, the gate is also `uncertain`: `pope-exp-step80` is ahead by only 1 item
despite being much lower on fast-v6. Do not use raw sentinel score as a ranking metric.

Largest execution-backed bucket deltas currently point to:

- `leetcode:medium:call`: `pope-step60` +0.0909.
- `atcoder:hard:stdin`: `pope-step60` +0.0714.
- `leetcode:easy:call`: `rl-step200` +0.0625.
- `atcoder:medium:stdin`: `pope-step60` +0.0556.

The script also emits heuristic semantic tags from problem text, such as `search`, `data_structure`, `grid`, or
`geometry`. These tags are diagnostic hints only: they are useful for routing manual inspection or choosing follow-up
training probes, but they are not a correctness oracle and should not be used as repair labels from sentinel failures.

## Running the Current Sentinel

Use the v1 selected v5 old-window subset as the local LCB path:

```bash
LCB_LOCAL_PATH=$PWD/data/evalscope_lcb_sentinel_v1 \
LCB_SUBSETS=official_v5_20240801_20250131 \
LCB_MAX_TOKENS=4096 \
LCB_EVAL_BATCH_SIZE=8 \
bash scripts/eval_remote_sft_benchmarks.sh
```

Recommended policy:

- Run this before full formal LCB.
- Do not train on `data/evalscope_lcb_sentinel_v1` or any earlier sentinel subset.
- Do not use item-level failures from this set as repair data.
- If two consecutive formal LCB runs disagree with the sentinel direction, rebuild and revalidate the sentinel.

## Decision Policy

Use the sentinel as a run gate:

- If sentinel improves and bootstrap correlation is stable, schedule formal LCB.
- If sentinel regresses, inspect output-length, truncation, protocol, and capability-spectrum deltas before burning a
  full formal run.
- If sentinel is ahead by fewer than 3/80 items, treat the decision as `uncertain`; do not rank checkpoints by raw
  sentinel score.
- If sentinel and known fast/full LCB direction disagree, run a formal target eval or mark the checkpoint as requiring
  rebuild/refresh validation. Do not use the sentinel as a positive selection signal in that case.
- If sentinel and formal LCB disagree twice in a row, freeze use of the sentinel and rebuild the candidate pool.

Minimum bar before operational use:

- at least 6 checkpoints,
- Spearman >= 0.7 on the calibration set,
- pairwise checkpoint-order accuracy >= 0.75,
- leave-one-checkpoint-out ranking is not dominated by one checkpoint,
- selected items are not all from one task type or protocol.

## Relationship to Capability Spectrum

LCB Sentinel should stay small and target-correlated. Capability Spectrum should stay broader and explanatory.

When sentinel moves but spectrum does not, the gain may be target/task-format-specific. When spectrum moves but
sentinel does not, the training likely improved a non-bottleneck capability or the sentinel is missing that capability.
