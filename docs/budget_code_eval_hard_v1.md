# Budget Code Eval hard v1

## Purpose

Budget Code Eval hard v1 is the capability-oriented companion set for Budget Code Eval v1.

Use the two sets separately:

- `internal_budget_code_eval_v1`: budget-pressure and answer-emission diagnosis.
- `internal_budget_code_eval_hard_v1`: harder short-output capability trend and failure localization.

The goal is not to mirror LiveCodeBench. The goal is to keep outputs short, keep scoring deterministic, and observe
whether checkpoints move on reusable skills such as state tracking, boundary handling, algorithm selection, and
multi-step implementation.

## Dataset

Build the deterministic seed set:

```bash
python scripts/build_budget_code_eval_hard_v1.py --output-dir data/internal_budget_code_eval_hard_v1
```

The default seed `20260707` builds 28 samples:

| property | count |
|---|---:|
| short code generation | 28 |
| function protocol | 28 |
| hard difficulty | 28 |

Main families:

- prefix-state and hashmap reasoning
- monotonic stack
- sliding window with multiplicities
- graph/topological ordering
- BFS over lifted state
- parser/state-machine implementation
- dynamic programming
- tie-break and boundary-sensitive sorting
- seeded prefix-state and stack-state variants

Correctness is deterministic execution only. LLM judge may be used later for failure explanation or repair-data
suggestions, but not for pass/fail.

## Recommended Run

Run this after v1 budget diagnostics. For checkpoint trend checks, start with 1024 tokens; add 2048 when the
truncation or unclosed-think rate is high.

```bash
OPENAI_BASE_URL=http://127.0.0.1:8000/v1 \
OPENAI_API_KEY=EMPTY \
MODEL_NAME=<served-model-name> \
python scripts/run_budget_code_eval.py \
  --dataset data/internal_budget_code_eval_hard_v1/samples.jsonl \
  --output outputs/budget_code_eval_hard_v1/<model>.budget1024.predictions.jsonl \
  --max-tokens 1024 \
  --workers 4 \
  --resume

python scripts/score_budget_code_eval.py \
  --dataset data/internal_budget_code_eval_hard_v1/samples.jsonl \
  --predictions outputs/budget_code_eval_hard_v1/<model>.budget1024.predictions.jsonl \
  --output outputs/budget_code_eval_hard_v1/<model>.budget1024.scores.jsonl \
  --summary outputs/budget_code_eval_hard_v1/<model>.budget1024.summary.json
```

For reasoning models, keep thinking enabled for the main comparison. `--disable-thinking` is a separate ablation.

## Interpretation

Do not use raw hard_v1 pass rate alone as a release gate. Use it as a panel:

- `pass_rate`: compact capability movement.
- `mean_output_tokens`: cost and verbosity.
- `truncation_rate` and `unclosed_think_rate`: whether failures are budget/answer-emission failures.
- `by_transfer_tag`: where the checkpoint moved or regressed.
- `failure_types`: whether the model is failing by syntax, runtime, missing function, or wrong answer.

Expected use for fast internal checkpoint checks:

1. Run v1 at `512/1024/2048` to diagnose budget pressure.
2. Run hard_v1 at `1024`; add `2048` if many outputs truncate.
3. Compare checkpoints by matched items and transfer tags, not only global pass rate.
4. Spend full LCB budget only when both short-output diagnostics and training metrics justify it.

## Data Rules

- Do not train on `data/internal_budget_code_eval_hard_v1`.
- Do not turn item-level failures from the frozen seed into repair data.
- Generate same-family remediation data with different prompts and seeds.
- Keep at least one generated seed private as a lockbox before using this for checkpoint selection.
