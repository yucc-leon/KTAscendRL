# Budget Code Eval v1

## Purpose

Budget Code Eval v1 is an internal short-output code probe for reasoning-model checkpoints.
It is meant to answer:

> Under real thinking-on inference, does a checkpoint improve as output budget increases, and where does it fail?

It is not LiveCodeBench, not an LCB mirror, and not a public benchmark claim. Use it as a cheap internal trend and
diagnosis signal before spending full long-output evaluation budget.

## Dataset

Build the deterministic seed set:

```bash
python scripts/build_budget_code_eval_v1.py --output-dir data/internal_budget_code_eval_v1
```

The default seed `20260707` builds 56 samples:

| task type | count |
|---|---:|
| function completion | 40 |
| short code generation | 10 |
| bug fix | 6 |

| protocol | count |
|---|---:|
| function | 52 |
| stdin | 4 |

The set is template-generated but semantically tagged. It covers array transforms, search/range logic, strings,
intervals, graph/grid traversal, simple DP, bug fixing, stdin protocol following, and seeded lightweight variants.

Correctness is deterministic execution only. LLM judge should not decide pass/fail.

## Recommended Run

For reasoning models, keep thinking enabled and run a budget curve:

```bash
for budget in 512 1024 2048; do
  OPENAI_BASE_URL=http://127.0.0.1:8000/v1 \
  OPENAI_API_KEY=EMPTY \
  MODEL_NAME=<served-model-name> \
  python scripts/run_budget_code_eval.py \
    --dataset data/internal_budget_code_eval_v1/samples.jsonl \
    --output outputs/budget_code_eval_v1/<model>.budget${budget}.predictions.jsonl \
    --max-tokens ${budget} \
    --resume

  python scripts/score_budget_code_eval.py \
    --dataset data/internal_budget_code_eval_v1/samples.jsonl \
    --predictions outputs/budget_code_eval_v1/<model>.budget${budget}.predictions.jsonl \
    --output outputs/budget_code_eval_v1/<model>.budget${budget}.scores.jsonl \
    --summary outputs/budget_code_eval_v1/<model>.budget${budget}.summary.json
done
```

Compare budget points or checkpoints:

```bash
python scripts/summarize_budget_code_eval.py \
  --score m512=outputs/budget_code_eval_v1/<model>.budget512.scores.jsonl \
  --score m1024=outputs/budget_code_eval_v1/<model>.budget1024.scores.jsonl \
  --score m2048=outputs/budget_code_eval_v1/<model>.budget2048.scores.jsonl \
  --output-json outputs/budget_code_eval_v1/<model>.budget_curve.json \
  --output-md outputs/budget_code_eval_v1/<model>.budget_curve.md
```

Use `--disable-thinking` only as a separate ablation. It measures a different inference mode and should not be mixed
with thinking-on curves.

## Interpretation

Main signals:

- `pass_rate`: executable correctness.
- `mean_output_tokens`: cost and verbosity.
- `truncation_rate`: budget pressure.
- `think_prefix_rate` and `unclosed_think_rate`: whether failures are dominated by long reasoning and incomplete
  answer emission.
- `by_transfer_tag`: semantic understanding, boundary handling, implementation precision, algorithm selection,
  state tracking, debugging, protocol following.
- `failure_types`: syntax error, runtime error, missing function, wrong answer, timeout, empty output.

Expected use:

- `512` shows fast smoke viability and compression pressure.
- `1024` is the main cheap checkpoint trend point.
- `2048` distinguishes real capability failures from budget truncation.

## Data Rules

- Do not train on `data/internal_budget_code_eval_v1`.
- Do not use item-level failures from the frozen seed set as repair data.
- For remediation, generate same-family variants with a different seed or separate templates.
- Before relying on this for serious checkpoint selection, keep a private lockbox split that is not committed or used
  during prompt/tool iteration.
