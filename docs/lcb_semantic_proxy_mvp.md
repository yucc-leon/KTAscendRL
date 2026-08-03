# LCB Semantic Proxy MVP

## Goal

Validate within one week whether a deterministic semantic proxy can partially replace frequent LiveCodeBench
evaluation while providing useful diagnosis and repair guidance.

The proxy is not a new LCB score. It is a cheap, structured evaluation layer that should answer three questions:

1. Does the proxy predict LCB pass@1 or checkpoint ordering?
2. Does it identify the main capability bottleneck behind failures?
3. Do targeted repairs suggested by the diagnosis improve the target proxy slice and the related LCB calibration slice?

## Non-Goals

- Do not use an LLM judge to decide whether a proxy answer is correct.
- Do not train on, tune against, or repeatedly inspect the final LCB lockbox.
- Do not build a large benchmark before the small deterministic MVP shows signal.
- Do not reduce this to output artifact checks such as fenced-code rate or extraction format; those are only protocol diagnostics.

## Data Splits

Use three logically separate data sets.

### LCB-Lockbox

Purpose: final official-score validation only.

Rules:

- Run formal LCB only at major checkpoints.
- Do not generate proxy tasks from lockbox problems.
- Do not use lockbox failures to choose repair data.
- Do not tune probe schema, thresholds, or scoring weights on lockbox results.

### LCB-Calibration

Purpose: measure whether proxy scores relate to real LCB outcomes.

Rules:

- A small fixed LCB subset may be used for analysis and correlation.
- Proxy tasks generated from this split must be marked `eval_only`.
- Outputs and failure analyses from this split may inform whether the proxy works, but must not become training data.

### Proxy-Dev

Purpose: cheap daily evaluation, diagnosis, and repair loop.

Sources:

- Old LCB windows not used for final reporting.
- Clean CodeRL/KodCode-style pools after decontamination against LCB lockbox windows.
- Synthetic variants whose source problem is outside lockbox.

Rules:

- All proxy tasks must have deterministic scoring.
- Any generated repair data must come from proxy-dev-compatible sources.
- Keep provenance fields so contaminated or ambiguous samples can be removed later.

## LLM Usage Policy

Allowed:

- Generate candidate decompositions, labels, skeletons, reference solutions, flawed solutions, and counterexample tasks.
- Verify task quality before release.
- Produce post-hoc diagnosis and repair suggestions from deterministic failure evidence.

Forbidden:

- Online judging of model correctness.
- Changing a proxy score based on free-form judge preference.
- Using LCB-lockbox problem content to generate proxy or repair samples.

## Probe Types

The MVP keeps only probes that can be scored by text/schema matching or execution.

### 1. Semantic Labels

Measures semantic understanding and abstraction.

Input: problem statement.

Expected output:

```json
{
  "input_protocol": "stdin|call_based",
  "objective_type": "count|minimize|maximize|construct|decide|simulate",
  "core_objects": ["array", "graph", "string"],
  "constraint_class": "constant|linear|n_log_n|quadratic_ok|exponential_small",
  "edge_case_tags": ["empty_allowed", "single_element", "duplicates", "large_values"]
}
```

Scoring:

- Exact match for single-label fields.
- Set F1 for tag fields.
- No LLM judge.

### 2. Principle Labels

Measures algorithm knowledge, complexity reasoning, and high-level planning.

Input: problem statement plus constrained JSON schema.

Expected output:

```json
{
  "algorithm_schema": "dp|greedy|graph|binary_search|string_matching|prefix_sum|data_structure|math|simulation",
  "key_property": "monotonicity|optimal_substructure|invariant|decomposition|frequency_counting",
  "complexity": "O(n)|O(n log n)|O(n^2)|O(log n)|other",
  "bruteforce_failure": "too_many_subsets|quadratic_too_large|state_explosion|not_applicable"
}
```

Scoring:

- Canonical-label exact match or accepted-label set match.
- Complexity class match.
- Optional partial credit for accepted alternative algorithms.
- No free-text explanation required for MVP scoring.

### 3. Core Implementation

Measures whether the model can implement the central algorithm without LCB protocol noise.

Input: a typed function signature and a concise docstring.

Expected output: only the function body or complete function, depending on task format.

Scoring:

- Execute hidden unit tests against a reference solution.
- Record pass ratio and first failing case category.
- No LLM judge.

### 4. Counterexample Debug

Measures verification and self-check ability.

Input: problem summary plus a flawed solution or flawed principle.

Expected output:

```json
{
  "is_correct": false,
  "counterexample": "...",
  "failure_type": "boundary_case|wrong_greedy|wrong_state|overflow|protocol|complexity"
}
```

Scoring:

- Execute reference solution and flawed solution on the submitted counterexample.
- Correct if outputs differ and the reference input parser accepts the example.
- `failure_type` is scored by label match for diagnostic quality but does not override counterexample validity.

### 5. Algorithm Reconstruction

Measures longer-range modeling before implementation.

Input: a compact hard-tail problem statement.

Expected output:

```json
{
  "decomposition": ["sort_by_end", "predecessor_search", "dp_take_or_skip"],
  "state_model": "prefix_optimum_dp",
  "transition": "max_take_or_skip",
  "pruning_or_ordering": "binary_search_predecessor",
  "complexity": "O(n log n)",
  "critical_edge_cases": ["touching_intervals_compatible", "empty_input"]
}
```

Scoring:

- Canonical-label or accepted-alternative match for scalar fields.
- Concept-group F1 for list fields, so common deterministic aliases do not become false failures.
- No free-text explanation is scored.

### 6. Repair Choice

Measures whether the model can identify why a plausible plan fails and name a scalable repair.

Expected output:

```json
{
  "bug_type": "local_greedy_not_optimal",
  "fix_strategy": "weighted_interval_dp",
  "complexity_after": "O(n log n)",
  "rejected_fix": "sort_by_weight"
}
```

Scoring:

- Canonical-label or accepted-alternative match.
- This is still deterministic; it is not an LLM judge.

### 7. Hard-Tail Core

Measures compact but genuinely compositional implementation.

Current fixture topics:

- all-pairs shortest palindromic paths in a labeled directed graph,
- grid shortest path with wall-elimination budget,
- weighted interval scheduling with half-open interval compatibility.

Scoring:

- Execute hidden-style unit tests against the submitted function.
- Attribute the result to `implementation_core` plus long-horizon/state-modeling capability tags.

## Capability Taxonomy

Use these capability labels in every proxy item:

- `semantic_understanding`: extracts objects, goals, constraints, and edge cases.
- `abstraction_modeling`: maps natural language into states, operations, objectives, or invariants.
- `algorithm_knowledge`: knows applicable algorithm schemas and key properties.
- `complexity_reasoning`: chooses a solution compatible with constraints.
- `multi_step_reasoning`: connects several constraints or cases without losing intermediate state.
- `implementation_core`: turns the chosen method into executable code.
- `verification_debug`: finds counterexamples, bugs, or invalid assumptions.
- `composition_planning`: combines understanding, algorithm, implementation, and verification.
- `lcb_protocol`: handles stdin/call-based signatures and evaluation-specific output constraints.

Each item must also mark `domain_level`:

- `general`: expected to transfer beyond coding tasks.
- `code_general`: programming-domain skill, not LCB-specific.
- `lcb_specific`: evaluation protocol or artifact.

## Diagnostic Output

The score is deterministic. The diagnosis is derived from deterministic evidence, optionally summarized by an LLM.

Per sample:

```json
{
  "sample_id": "proxy_dev_000123",
  "probe_type": "principle_labels",
  "score": 0.67,
  "deterministic_evidence": {
    "failed_fields": ["complexity", "key_property"],
    "failed_tests": [],
    "counterexample_valid": null
  },
  "capability_scores": {
    "algorithm_knowledge": 1.0,
    "complexity_reasoning": 0.0,
    "abstraction_modeling": 0.5
  },
  "diagnosis": {
    "failure_modes": ["wrong_complexity", "missed_key_property"],
    "confidence": 0.8,
    "repair_suggestions": [
      "add complexity-filtered principle-label data",
      "add invariant-focused solution-plan data"
    ]
  }
}
```

Per model:

- Main bottleneck capabilities.
- Secondary bottleneck capabilities.
- Capabilities that are not currently bottlenecks.
- Suggested repair lane.
- Validation slice expected to improve.

## Cost Controls

Evaluation tiers:

1. Cheap tier: semantic labels and principle labels for all proxy-dev items.
2. Medium tier: core implementation for items where cheap tier is above threshold or where implementation is suspected.
3. Targeted tier: counterexample-debug probes for verification/debug diagnosis.

MVP defaults:

- 20-30 source problems.
- 3-4 probes per problem.
- 80-120 proxy samples.
- Run 4-6 existing checkpoints.
- Only use implementation/counterexample probes where deterministic execution infrastructure is ready.

## Demo

The repository includes a tiny deterministic scorer demo. It is intentionally small and only validates the data
shape plus scoring mechanics:

```bash
python scripts/score_lcb_semantic_proxy.py \
  --dataset tests/fixtures/lcb_semantic_proxy/proxy_dev_demo.jsonl \
  --predictions tests/fixtures/lcb_semantic_proxy/predictions_demo_good.jsonl \
  --output outputs/lcb_semantic_proxy_demo/good_scores.jsonl \
  --summary outputs/lcb_semantic_proxy_demo/good_summary.json
```

Negative demo predictions are available at
`tests/fixtures/lcb_semantic_proxy/predictions_demo_bad.jsonl`.

The first pilot fixture is also available:

```bash
python scripts/score_lcb_semantic_proxy.py \
  --dataset tests/fixtures/lcb_semantic_proxy/pilot_proxy_dev.jsonl \
  --predictions tests/fixtures/lcb_semantic_proxy/predictions_pilot_oracle.jsonl
```

It contains 6 source problems and 24 deterministic proxy samples across semantic labels, principle labels, core
implementation, and counterexample-debug probes. This pilot is for scorer/data validation only until model inference
is wired in.

To run the pilot against an OpenAI-compatible local or remote model server:

```bash
OPENAI_BASE_URL=http://127.0.0.1:8000/v1 OPENAI_API_KEY=EMPTY MODEL_NAME=<served-model> \
python scripts/run_lcb_semantic_proxy_openai.py \
  --dataset tests/fixtures/lcb_semantic_proxy/pilot_proxy_dev.jsonl \
  --output outputs/lcb_semantic_proxy_pilot/<served-model>.jsonl

python scripts/score_lcb_semantic_proxy.py \
  --dataset tests/fixtures/lcb_semantic_proxy/pilot_proxy_dev.jsonl \
  --predictions outputs/lcb_semantic_proxy_pilot/<served-model>.jsonl \
  --summary outputs/lcb_semantic_proxy_pilot/<served-model>.summary.json
```

Unit tests:

```bash
pytest tests/test_lcb_semantic_proxy.py
```

### Hard-Tail Extension

The hard-tail fixture adds 9 deterministic samples:

```bash
python scripts/score_lcb_semantic_proxy.py \
  --dataset tests/fixtures/lcb_semantic_proxy/proxy_hardtail_demo.jsonl \
  --predictions tests/fixtures/lcb_semantic_proxy/predictions_hardtail_oracle.jsonl
```

Model runs on 2026-07-06 used the same local vLLM settings as the first pilot, with `max_tokens=2048`.

| model | LCB v6 | pilot proxy | hard-tail proxy |
|---|---:|---:|---:|
| Qwen3-8B-Base | 0.206 | 0.462 | not run |
| RL step200 | 0.313 | 0.629 | 0.433 |
| POPE step60 | 0.3435 | 0.553 | 0.222 |

Hard-tail probe breakdown:

| model | algorithm reconstruction | hard-tail core | repair choice |
|---|---:|---:|---:|
| RL step200 | 0.298 | 0.667 | 0.333 |
| POPE step60 | 0.000 | 0.667 | 0.000 |

Interpretation:

- The original 24-sample pilot captures the base -> RL step200 improvement but misses the POPE gain.
- The hard-tail extension is more demanding and exposes long-output/format completion failures, but still does not
  predict the step200 -> POPE LCB improvement.
- Both step200 and POPE pass 2/3 hard-tail core functions. Both fail the all-pairs palindromic-path core under the
  2048-token budget by spending the budget on reasoning instead of producing executable code.
- POPE is worse on structured reconstruction/repair at this token budget, so the current proxy still appears to
  measure structured planning and concise finalization rather than the hard-tail exploration benefit that POPE gives
  on formal LCB.

### Mini-Execution Retest

To separate semantic-label brittleness from implementation ability, a second retest used only the 3 hard-tail core
execution probes:

```bash
python scripts/run_lcb_semantic_proxy_openai.py \
  --dataset tests/fixtures/lcb_semantic_proxy/proxy_mini_exec_core3.jsonl \
  --output outputs/lcb_semantic_proxy_miniexec/<served-model>.4k.jsonl \
  --temperature 0 \
  --max-tokens 4096
```

The vLLM context was set to 8192 tokens. Results:

| model | mini-exec score | pass rate | failed item | average latency |
|---|---:|---:|---|---:|
| RL step200 | 0.667 | 0.667 | all-pairs palindromic path | 45.8s |
| POPE step60 | 0.667 | 0.667 | all-pairs palindromic path | 43.7s |

Both checkpoints passed grid shortest path with wall budget and weighted interval scheduling. Both failed all-pairs
palindromic paths by spending the full 4096-token completion on analysis text instead of returning executable code.

Current conclusion: this proxy family is useful as a diagnostic panel, but it is not yet a substitute for formal LCB
or a reliable proxy for POPE-style prefix-exploration gains. The negative result is specific: deterministic semantic
probes and small mini-execution probes can detect some weaknesses, but they did not reproduce the step200 -> POPE
ordering seen in formal LCB.

## Validation Plan

### Prediction Validity

Question: does the proxy predict LCB?

Procedure:

- Run proxy-dev on 4-6 existing checkpoints.
- Collect fixed LCB-calibration scores for the same checkpoints.
- Compute Pearson and Spearman correlations.
- Inspect ranking disagreements and residuals.

Success signal:

- Proxy ranking broadly matches LCB-calibration ranking.
- Residuals are explainable by missing implementation, protocol, or long-composition probes.

Failure signal:

- Proxy scores are uncorrelated with LCB-calibration.
- Strong proxy gains occur without any movement on related LCB-calibration slices.

### Diagnosis Validity

Question: are failure modes real?

Procedure:

- Sample deterministic failures from each major diagnosis bucket.
- Manually or strongly-model-audit whether the deterministic evidence supports the label.
- Track agreement rate by bucket.

Initial acceptance bar:

- At least 70% agreement for major buckets before using repair suggestions operationally.

### Repair Validity

Question: do suggestions lead to useful interventions?

Procedure:

- Pick one high-confidence bottleneck.
- Build a small targeted repair set from proxy-dev-compatible sources.
- Run a small SFT, prompt intervention, or data-selection experiment.
- Re-evaluate target proxy slice, unrelated proxy slice, and LCB-calibration.

Success signal:

- Target capability probe improves.
- Related LCB-calibration slice improves or at least moves consistently.
- Unrelated slices do not regress materially.

Failure signal:

- Probe improves but related LCB-calibration does not.
- LCB improves but proxy does not, indicating the proxy missed a key capability.
- Neither moves, indicating the repair suggestion or training dose was ineffective.

## One-Week Execution Plan

Day 1:

- Freeze this MVP spec.
- Choose LCB-lockbox and LCB-calibration boundaries.
- Select candidate proxy-dev source pools.

Day 2:

- Generate 20-30 source-problem decompositions.
- Generate deterministic semantic/principle labels and candidate implementation/debug probes.
- Run decontamination/provenance checks.

Day 3:

- Build scorer for label matching and execution probes.
- Smoke-test 1-2 checkpoints.
- Remove ambiguous or non-deterministically scored items.

Day 4:

- Run 4-6 checkpoints on proxy-dev.
- Produce model-by-capability matrix.

Day 5:

- Compare against LCB-calibration scores.
- Analyze residuals and diagnosis buckets.

Day 6:

- Choose one high-confidence bottleneck.
- Create a small targeted repair set or prompt intervention.

Day 7:

- Re-test target proxy slice, unrelated slice, and LCB-calibration.
- Decide whether to expand, revise taxonomy, or stop.

## MVP Success Criteria

The MVP is useful if all are true:

- Proxy-dev is automatically scored without LLM judge correctness decisions.
- Proxy scores show interpretable relationship with LCB-calibration across checkpoints.
- Major diagnosis buckets pass basic audit.
- One targeted repair attempt improves the intended proxy slice and does not contradict LCB-calibration.

The MVP should be considered weak or invalid if any are true:

- Deterministic scoring is too brittle to trust.
- Proxy and LCB-calibration ranking are unrelated.
- Diagnosis labels do not match audited failures.
- Repair raises proxy score but not related LCB behavior.
