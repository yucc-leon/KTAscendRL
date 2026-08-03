# Documentation Index

Use this index to avoid reading every handoff file before acting.

## First Read

- `AI_QUICKSTART.md`: current project status, safe command order, and active pitfalls.
- `../AGENTS.md`: repository-wide agent rules and Context Hub protocol.
- `../scripts/README.md`: runnable command reference.

## Active Workstreams

- `code_rl_failed_experiments.md`: failed/deprecated CodeRL launch paths and the current Megatron baseline boundary.
- `coderl_handoff_20260607.md`: current CodeRL handoff, Qwen3-8B negative RL/SFT evidence, rollout-density diagnosis, and Qwen2.5-7B-Instruct-1M positive-control plan.
- `coderl_capability_sft_20260603.md`: API-labeled CodeRL capability SFT run, LCB sample20 comparison, and negative diagnosis.
- `coderl_robust_cold_start_sft.md`: CodeRL cold-start SFT attempts, including failed n1k protocol pilots and the active Qwen SFTData Python-code n30k route.
- `deepresearch_search_r1_baseline.md`: selected DeepResearch baseline, current Search-R1 wiring, and upgrade slots.
- `deepresearch_iteration_roadmap.md`: staged DeepResearch iteration lanes and near-term execution order.
- `searchagent_zero_upgrade.md`: SearchAgent-Zero staged backport plan and validation order.
- `browsecomp_evaluation.md`: BrowseComp harness, OpenResearcher alignment notes, and cost-controlled dev subset.
- `browsecomp_plus_local.md`: fixed-corpus BrowseComp-Plus local data/index setup and runtime gap.
- `lcb_sentinel_v0.md`: fast correlated LCB sentinel design for deciding whether to spend full formal evaluations.
- `internal_code_eval_panel.md`: current internal fast code-eval panel combining v1 budget curve and hard_v1 capability point.
- `internal_code_eval_ckpt_matrix.md`: checkpoint matrix for validating the internal code eval panel against existing LCB scores.
- `budget_code_eval_v1.md`: current short-output internal code eval for thinking-on budget-curve diagnosis.
- `budget_code_eval_hard_v1.md`: harder short-output companion set for capability trend and failure localization.
- `budget_code_eval_v0.md`: 12-sample smoke version of the short-output internal code eval.
- `lcb_semantic_proxy_mvp.md`: one-week plan for deterministic semantic LCB proxy, diagnosis, and repair validation.
- `../stage2plan.md`: broader stage-2 training plan and candidate research directions.

## Historical Handoffs

- `REPORT_MATH_RL.md`: MathRL report.

## Templates

- `experiment_report_template.md`: template for recording training and evaluation runs.

## Rule Of Thumb

When in doubt, prefer `AI_QUICKSTART.md` + `scripts/README.md`. Historical CodeRL failures have been consolidated
into `code_rl_failed_experiments.md` so old FSDP/ScaleBox detours do not re-enter the active workflow.
