# Hint-prefixed guided-rollout curriculum for GRPO (break the hard@3% ceiling)

**Date:** 2026-06-17. **Status:** designed + data prep in flight; NPU run gated on 6773 baseline.

## Problem
Hard problems are 0/N under the policy → GRPO group has zero reward variance → zero advantage → no
gradient. RL therefore never learns the problems that cap the score (LCB v6 hard stuck ~3%). Dense
reward is rejected (hackable; all-pass-for-full-reward is consensus). Adaptive-N and DAPO dynamic
sampling both worsen the rollout bottleneck / can stall the step pipeline (rollout is THE bottleneck on
this colocated Ascend setup). Full-solution teacher distillation is inelegant (rote copy).

## Idea (method B)
Make the hint a property of the **prompt at an anneal level**, so all N rollouts in a group share it →
groups stay self-consistent, reward still verifies the ORIGINAL tests, no mixed-prompt groups, no
importance-weighting. Strong hint makes the hard problem solvable → group gets mixed pass → gradient.
Anneal hint strength to zero over training so the final policy solves the original (no train/eval
mismatch — eval has no hint). This is reverse-curriculum / scaffolding-fade done on the prompt side
(problem unchanged), so lower generalization risk than rewriting problems.

Hints are GRADED, insight-only (NEVER full code):
- L1: problem TYPE / topic tag (1 line)
- L2: key algorithm + central insight (2-3 sentences)
- L3: full solution PLAN (ordered steps / recurrence / DS / complexity / edge cases), no code

## verl hook points (verified by exploration 2026-06-17)
- Prompt built in `verl/utils/dataset/rl_dataset.py` `RLHFDataset.__getitem__` (prompt_key default "prompt");
  chat template applied later per-rollout in `workers/rollout/schemas.py`.
- Group sampling: `trainer/ppo/ray_trainer.py:1318` `gen_batch.repeat(n, interleave=True)` → all n share
  prompt + `uid`. GRPO advantage grouped by `uid` in `trainer/ppo/core_algos.py:267`.
- `global_steps` available at gen time: `ray_trainer.py:1317` `gen_batch.meta_info["global_steps"]`.
- Custom dataset plug-in via `data.custom_cls.{path,name}` (`rl_dataset.py:457` `get_dataset_class`) —
  enables static hint injection with ZERO core edits.

## Two implementation routes
- **A (recommended first, zero core edits):** bake a chosen hint level into the prompt text → K staged
  parquets (L3→L2→L1→none) → run K RL stages with verl resume_mode:auto (same EXP_NAME). Annealing =
  discretized across resumed stages. Lowest risk.
- **B (elegant upgrade, ~10-line patch):** at the `ray_trainer.py:1314-1320` hook, read a hint column
  carried in non_tensor_batch and prepend a level chosen by `self.global_steps` before repeat/generate.
  Continuous annealing in one run. Do after A shows promise.

## Data pipeline (built)
- `scripts/build_curriculum_subset.py --emit-dead-hard <out>`: dumps the 0/N dead-hard set (the
  no-gradient targets). 2026-06-17 mine (steps 153-200): learnable 238 / **dead-hard 412** / dead-easy 97.
  → `data/code_rl_deadhard/deadhard.parquet` (412).
- `scripts/gen_hints_for_hard.py`: teacher (gemini-3.1-pro) graded hints L1/L2/L3, insight-only,
  max_tokens=9000 (lower truncates — reasoning overhead), proxy stripped. Validated 3/3, quality good.
  → `data/code_rl_deadhard/deadhard_hints.parquet` (running).
- TODO: staged-hinted-parquet builder (prepend hint_lk into prompt; keep original ground_truth).

## Experiment sequencing
1. 6773 = pure-721 curriculum RL from step200 → BASELINE (does gradient-efficiency alone beat 0.313?).
2. Then hint-curriculum RL: learnable band + hinted-dead-hard, staged L3→L2→L1→0, from step200.
   Compare vs 6773 to isolate "scaffold the hard frontier" effect, esp. hard@v6.

## Risks / open questions
- Does skill learned WITH hint transfer to NO hint? (the reverse-curriculum generalization bet — testable).
- Static-curriculum drift (proven: 721→238 learnable as policy improved) → favors route B continuous or
  periodic re-mine.
- Hint must not leak full code (enforced by prompt) else it degenerates to rote distillation.
