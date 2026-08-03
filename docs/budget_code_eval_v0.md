# Budget Code Eval v0

## Purpose

Budget Code Eval is an internal short-output code capability probe for reasoning-model checkpoints.
It answers:

> Does this checkpoint solve more executable code tasks under a fixed small output budget?

It is not a replacement for LiveCodeBench and it is not an LCB mirror. It should be used as a cheap checkpoint
trend and diagnosis tool before spending full long-output evaluation budget.

## Design

The v0 dataset has 12 deterministic execution samples:

| task type | count |
|---|---:|
| function completion | 4 |
| short code generation | 5 |
| bug fix | 3 |

Protocol coverage:

| protocol | count |
|---|---:|
| function | 10 |
| stdin | 2 |

Each sample has:

- `domain_tags`, such as `graph`, `dp`, `string`, `array`, `grid`, or `io`.
- `transfer_tags`, such as `algorithm_selection`, `boundary_conditions`, `debugging`, `protocol_following`,
  `semantic_understanding`, and `implementation_precision`.
- a short prompt and optional starter code.
- deterministic hidden tests in the local JSONL.
- budget metadata for `512`, `1024`, and `2048` output-token runs.

Correctness is scored only by deterministic execution. LLM judge may be used later for offline analysis or sample
generation, but it must not decide whether a prediction is correct.

## Artifacts

- dataset: `data/internal_budget_code_eval_v0/samples.jsonl`
- manifest: `data/internal_budget_code_eval_v0/manifest.json`
- builder: `scripts/build_budget_code_eval.py`
- runner: `scripts/run_budget_code_eval.py`
- scorer: `scripts/score_budget_code_eval.py`
- summarizer: `scripts/summarize_budget_code_eval.py`

## Usage

Build or refresh the deterministic seed dataset:

```bash
python scripts/build_budget_code_eval.py --output-dir data/internal_budget_code_eval_v0
```

Run one checkpoint served by an OpenAI-compatible server:

```bash
OPENAI_BASE_URL=http://127.0.0.1:8000/v1 \
OPENAI_API_KEY=EMPTY \
MODEL_NAME=<served-model-name> \
python scripts/run_budget_code_eval.py \
  --dataset data/internal_budget_code_eval_v0/samples.jsonl \
  --output outputs/budget_code_eval_v0/<model>.budget1024.predictions.jsonl \
  --max-tokens 1024 \
  --disable-thinking \
  --resume
```

Score predictions:

```bash
python scripts/score_budget_code_eval.py \
  --dataset data/internal_budget_code_eval_v0/samples.jsonl \
  --predictions outputs/budget_code_eval_v0/<model>.budget1024.predictions.jsonl \
  --output outputs/budget_code_eval_v0/<model>.budget1024.scores.jsonl \
  --summary outputs/budget_code_eval_v0/<model>.budget1024.summary.json
```

Compare two checkpoints:

```bash
python scripts/summarize_budget_code_eval.py \
  --score prev=outputs/budget_code_eval_v0/<prev>.budget1024.scores.jsonl \
  --score curr=outputs/budget_code_eval_v0/<curr>.budget1024.scores.jsonl \
  --gate-margin-items 2 \
  --output-json outputs/budget_code_eval_v0/prev_vs_curr.json \
  --output-md outputs/budget_code_eval_v0/prev_vs_curr.md
```

For reasoning models, run the same dataset at multiple budgets:

```bash
for budget in 512 1024 2048; do
  python scripts/run_budget_code_eval.py \
    --dataset data/internal_budget_code_eval_v0/samples.jsonl \
    --output outputs/budget_code_eval_v0/<model>.budget${budget}.predictions.jsonl \
    --max-tokens ${budget} \
    --disable-thinking \
    --resume
  python scripts/score_budget_code_eval.py \
    --dataset data/internal_budget_code_eval_v0/samples.jsonl \
    --predictions outputs/budget_code_eval_v0/<model>.budget${budget}.predictions.jsonl \
    --output outputs/budget_code_eval_v0/<model>.budget${budget}.scores.jsonl
done
```

## Interpretation

Use these signals:

- `pass_rate`: main short-budget score.
- `by_budget`: whether a checkpoint improves at 512/1024/2048 tokens.
- `truncation_rate`: whether the output budget is too low or the model cannot compress.
- `by_transfer_tag`: whether regressions are mainly in debugging, boundary handling, protocol following, etc.
- `failure_types`: whether the run is dominated by empty output, syntax errors, missing functions, runtime errors, or
  wrong answers.
- `think_prefix_rate` and `unclosed_think_rate`: whether the inference path is actually running in short-answer mode.

For Qwen3 models served by current vLLM, prefer request-level `--disable-thinking`, which sends
`chat_template_kwargs={"enable_thinking": false}`. Plain `/no_think` text may not suppress `<think>` for RL-trained
Qwen3 checkpoints and can turn a short-budget eval into a truncation test.

Decision policy:

- Clear improvement above the item margin: schedule a formal long eval if the checkpoint matters.
- Clear regression: inspect failure buckets before spending full LCB budget.
- Difference below the margin: report `uncertain`, not a win/loss.

## Data Rules

- Do not train on `data/internal_budget_code_eval_v0`.
- Do not use item-level failures from this frozen set as repair data.
- If a failure suggests a useful training direction, generate new same-family variants outside the frozen set.
- Keep a rotating probe and a hidden lockbox separate from this public-in-repo seed set before using it for serious
  checkpoint selection.
