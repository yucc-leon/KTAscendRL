# Internal Code Eval Panel

## Purpose

This panel is the current internal fast code-eval protocol for reasoning checkpoints.

It combines:

- `budget_code_eval_v1` at `512/1024/2048`: budget pressure, truncation, and answer-emission diagnosis.
- `budget_code_eval_hard_v1` at `2048`: short-output deterministic capability point.

It is not a LiveCodeBench replacement. Use it to decide whether a checkpoint is worth a more expensive LCB run and
to diagnose whether failures are capability, budget, or answer-emission failures.

## Single Served Model

Start a local OpenAI-compatible model server first. Then run:

```bash
OPENAI_BASE_URL=http://127.0.0.1:30201/v1 \
OPENAI_API_KEY=EMPTY \
MODEL_NAME=<served-model-name> \
RUN_NAME=<checkpoint-name> \
bash scripts/run_internal_code_eval_panel.sh
```

Default budgets:

- `V1_BUDGETS="512 1024 2048"`
- `HARD_BUDGETS="2048"`

For budget debugging, run hard_v1 at both 1024 and 2048:

```bash
HARD_BUDGETS="1024 2048" bash scripts/run_internal_code_eval_panel.sh
```

Outputs are written to:

```text
outputs/internal_code_eval_panel/<RUN_NAME>/
```

The key file is:

```text
outputs/internal_code_eval_panel/<RUN_NAME>/panel_summary.md
```

## Multi-Checkpoint Summary

After running several checkpoints:

```bash
python scripts/summarize_internal_code_eval_panel.py \
  --run base=outputs/internal_code_eval_panel/base \
  --run pope60=outputs/internal_code_eval_panel/pope60 \
  --run step200=outputs/internal_code_eval_panel/step200 \
  --lcb-score base=0.15 \
  --lcb-score pope60=0.23 \
  --lcb-score step200=0.20 \
  --output-json outputs/internal_code_eval_panel/summary.json \
  --output-md outputs/internal_code_eval_panel/summary.md
```

The LCB score arguments are optional. When supplied, the summarizer reports Pearson and Spearman correlations for
numeric panel metrics.

## Interpretation

Primary readout:

- `hard_v1_2048_pass_rate`: compact deterministic short-output capability point.
- `v1_*_pass_rate`: budget curve, not a standalone capability score.
- `truncation_rate`: how often the model hit the generation limit.
- `unclosed_think_rate`: how often the model started `<think>` but did not emit a complete answer.
- weakest `hard_v1@2048` transfer tags: coarse failure localization.

Recommended gate:

1. Run this panel on candidate checkpoints.
2. Reject or defer checkpoints with high `hard_v1_2048_truncation_rate` or `hard_v1_2048_unclosed_think_rate`.
3. Use LCB only when the panel does not show obvious budget/format failure and training metrics support the run.
4. Re-check correlation against LCB every time the training recipe or model family changes.

## Data Rules

- Do not train on the frozen panel datasets.
- Do not turn frozen item-level failures into repair data.
- Generate same-family remediation data with new prompts and seeds.
- Keep a separate private lockbox seed before using this for checkpoint selection.
