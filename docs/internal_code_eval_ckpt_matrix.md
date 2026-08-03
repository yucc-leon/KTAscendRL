# Internal Code Eval Checkpoint Matrix

This matrix tracks which checkpoints should be used to validate the internal short code-eval panel against
LiveCodeBench. The goal is not to maximize the number of runs; it is to get a small, comparable set where
`hard_v1@2048` and the budget diagnostics can be checked against existing LCB scores.

## Selection Rules

- Primary correlation should use the same model family and the same LCB split when possible.
- Prefer checkpoints with an exported Hugging Face directory and an existing LCB `official_v6_20250201_20250531`
  score.
- Keep full-v6 anchors (`n=131`) separate from fast-v6 sweep points (`n=64`). The fast split is useful for
  trend validation, but it is noisier.
- Do not mix `nothink` LCB scores into the main reasoning-mode correlation. Keep them as a decode-mode ablation.
- Do not include missing or non-HF checkpoints in the first pass; conversion work is secondary to getting the
  validation loop closed.

## Already Run Panel Points

These have existing panel outputs under `outputs/internal_code_eval_panel/`.

| Run name | Model path | LCB score | LCB n | LCB report | Panel status | Notes |
|---|---|---:|---:|---|---|---|
| `qwen3-8b-base` | `/path/to/workspace/models/Qwen3-8B-Base` | `0.2214` | 131 | `eval_results/lcb_qwen3-8b-base-fullv6-4k_official_v6_20250201_20250531_0605_1746/reports/qwen3-8b-base-fullv6-4k/live_code_bench.json` | done | Full-v6 anchor. Another 131-item base report is `0.2061`, so treat base as a noisy anchor rather than a precise scalar. |
| `pope-step60` | `checkpoints/cr8b-rl-pope-step200-0618/global_step_60/actor/huggingface` | `0.3435` | 131 | `eval_results/lcb_pope-step60-fullv6_official_v6_20250201_20250531_0620_1015/reports/pope-step60-fullv6/live_code_bench.json` | done | Same checkpoint also has fast-v6 `0.3125` on 64 items. |
| `rl-recovery-step200` | `models/rl_recovery_step200` | `0.4122` | 131 | `eval_results/lcb_coderl_step200_official_v6_20250201_20250531_0523_0028/reports/coderl_step200/live_code_bench.json` | done | Reasoning-mode full-v6 anchor. The separate nothink report is `0.4275`; do not merge it into the reasoning-mode series. |
| `pope-exp-step30` | `checkpoints/cr8b-rl-pope-expanded-0622/global_step_30/actor/huggingface` | `0.2812` | 64 | `eval_results/lcb_pope-exp-step30-fast_official_v6_20250201_20250531_0622_2129/reports/pope-exp-step30-fast/live_code_bench.json` | done | First fast-v6 sweep point. Panel: `v1@2048=0.8393`, `hard_v1@2048=0.8214`, `hard_v1@2048` truncation `0.2143`, unclosed thinking `0.1786`. |
| `pope-exp-step60` | `checkpoints/cr8b-rl-pope-expanded-0622/global_step_60/actor/huggingface` | `0.2344` | 64 | `eval_results/lcb_pope-exp-step60-fast_official_v6_20250201_20250531_0623_0408/reports/pope-exp-step60-fast/live_code_bench.json` | done | Panel: `v1@2048=0.8214`, `hard_v1@2048=0.8214`, `hard_v1@2048` truncation `0.1071`, unclosed thinking `0.1071`. |
| `pope-exp-step80` | `checkpoints/cr8b-rl-pope-expanded-0622/global_step_80/actor/huggingface` | `0.2031` | 64 | `eval_results/lcb_pope-exp-step80-fast_official_v6_20250201_20250531_0623_0906/reports/pope-exp-step80-fast/live_code_bench.json` | done | Panel: `v1@2048=0.8393`, `hard_v1@2048=0.8571`, no `hard_v1@2048` truncation or unclosed thinking. This is the clearest contradiction to using panel correctness as an LCB proxy. |
| `armb-step10` | `checkpoints/cr8b-rl-armB-learn-0623/global_step_10/actor/huggingface` | `0.2969` | 64 | `eval_results/lcb_armb-step10-fast_official_v6_20250201_20250531_0623_1441/reports/armb-step10-fast/live_code_bench.json` | done | Panel: `v1@2048=0.7857`, `hard_v1@2048=0.8214`, `hard_v1@2048` truncation `0.2143`, unclosed thinking `0.2143`. |

Current reading after the seven-point primary batch: the panel exposes budget and answer-emission failures, but
its deterministic pass rate should not be used as a checkpoint-ranking proxy for LCB. In the mixed full/fast set,
`hard_v1@2048` pass-rate correlation with LCB is negative (`Pearson=-0.3252`, `Spearman=-0.3930`), and
`hard_v1@1024` is strongly negative (`Pearson=-0.9631`, `Spearman=-0.9543`). The stronger positive signals are
budget-behavior metrics: `hard_v1@2048` unclosed-thinking rate (`Pearson=0.8349`, `Spearman=0.9543`),
`hard_v1@2048` truncation rate (`Pearson=0.8023`, `Spearman=0.8964`), and output length. Treat this panel as a
short-output budget/answer-emission diagnostic, not as a replacement for LCB-style capability ranking.

Primary batch summary:

- Markdown: `outputs/internal_code_eval_panel/primary_batch.summary.md`
- JSON: `outputs/internal_code_eval_panel/primary_batch.summary.json`

## Priority 1: Same-Family Fast-v6 Sweep

The first, second, and fifth rows have been run in the primary batch. The remaining rows are optional stability
checks, not required before acting on the main conclusion.

| Priority | Run name | Model path | LCB fast-v6 score | LCB n | LCB report | Reason |
|---:|---|---|---:|---:|---|---|
| 1 | `pope-exp-step60` | `checkpoints/cr8b-rl-pope-expanded-0622/global_step_60/actor/huggingface` | `0.2344` | 64 | `eval_results/lcb_pope-exp-step60-fast_official_v6_20250201_20250531_0623_0408/reports/pope-exp-step60-fast/live_code_bench.json` | Done. Same recipe family; tests whether panel tracks later degradation. |
| 2 | `pope-exp-step80` | `checkpoints/cr8b-rl-pope-expanded-0622/global_step_80/actor/huggingface` | `0.2031` | 64 | `eval_results/lcb_pope-exp-step80-fast_official_v6_20250201_20250531_0623_0906/reports/pope-exp-step80-fast/live_code_bench.json` | Done. Same recipe family; low endpoint for rank sensitivity. |
| 3 | `pope-exp-step40` | `checkpoints/cr8b-rl-pope-expanded-0622/global_step_40/actor/huggingface` | `0.2812` | 64 | `eval_results/lcb_pope-exp-step40-fast_official_v6_20250201_20250531_0622_2343/reports/pope-exp-step40-fast/live_code_bench.json` | Tie point with step30; checks panel stability around close LCB scores. |
| 4 | `pope-exp-step50` | `checkpoints/cr8b-rl-pope-expanded-0622/global_step_50/actor/huggingface` | `0.2500` | 64 | `eval_results/lcb_pope-exp-step50-fast_official_v6_20250201_20250531_0623_0204/reports/pope-exp-step50-fast/live_code_bench.json` | Midpoint for monotonicity and budget diagnostics. |
| 5 | `armb-step10` | `checkpoints/cr8b-rl-armB-learn-0623/global_step_10/actor/huggingface` | `0.2969` | 64 | `eval_results/lcb_armb-step10-fast_official_v6_20250201_20250531_0623_1441/reports/armb-step10-fast/live_code_bench.json` | Done. Different arm with highest available fast-v6 score among arm runs. |
| 6 | `arma-step10` | `checkpoints/cr8b-rl-armA-pope-0623/global_step_10/actor/huggingface` | `0.2500` | 64 | `eval_results/lcb_arma-step10-fast_official_v6_20250201_20250531_0623_1442/reports/arma-step10-fast/live_code_bench.json` | Arm comparison at same step. |
| 7 | `armc-step10` | `checkpoints/cr8b-rl-armC-bf-0623/global_step_10/actor/huggingface` | `0.2500` | 64 | `eval_results/lcb_armc-step10-fast_official_v6_20250201_20250531_0623_1425/reports/armc-step10-fast/live_code_bench.json` | Arm comparison at same step. |

Minimal first batch is complete. Additional same-family points (`step40`, `step50`) can check stability, but they
are unlikely to rescue the panel pass rate as the main proxy because `pope-exp-step80` already gives a direct
counterexample: lowest fast-v6 LCB in this sweep, highest `hard_v1@2048` pass rate, and cleanest budget behavior.

## Secondary / Holdout Candidates

| Run name | Model path | LCB score | LCB n | Status | Why not primary |
|---|---|---:|---:|---|---|
| `pope-exp-step10` | missing exported HF directory | `0.2344` | 64 | hold | LCB report exists, but `global_step_10/actor/huggingface` is not present. |
| `pope-step20` | missing local HF checkpoint | `0.2188` | 64 | hold | Existing LCB report but no matching local HF path under `cr8b-rl-pope-step200-0618`. |
| `pope-step40` | missing local HF checkpoint | `0.2031` | 64 | hold | Same issue as `pope-step20`. |
| `armb-step20` | `checkpoints/cr8b-rl-armB-learn-0623/global_step_20/actor/huggingface` | `0.2500` | 64 | secondary | Usable, but lower priority than step10 because it adds less score spread. |
| `cr25-q25-rl-step30` | `checkpoints/cr25-q25-coderl-0630c/global_step_30/actor/huggingface` | `0.0625` | 64 | secondary | Likely different base/model family; use as a separate robustness check, not in primary correlation. |
| `cr25-q25-rl-step60` | `checkpoints/cr25-q25-coderl-0630c/global_step_60/actor/huggingface` | `0.0625` | 64 | secondary | Same caveat as step30. |

## Run Commands

For each checkpoint, serve one model and run the panel:

```bash
MODEL_PATH=<hf-checkpoint-path> \
SERVED_MODEL_NAME=<run-name> \
PORT=30201 \
SERVE_PROFILE=short \
MAX_MODEL_LEN=8192 \
ENABLE_AUTO_TOOL_CHOICE=0 \
bash scripts/serve_qwen3_30b_sft.sh
```

In another shell after the health check passes:

```bash
OPENAI_BASE_URL=http://127.0.0.1:30201/v1 \
OPENAI_API_KEY=EMPTY \
MODEL_NAME=<run-name> \
RUN_NAME=<run-name> \
HARD_BUDGETS="1024 2048" \
bash scripts/run_internal_code_eval_panel.sh
```

Use `HARD_BUDGETS="1024 2048"` for this validation batch because the existing anchor runs showed material
1024-to-2048 sensitivity. If runtime becomes the bottleneck, keep only `hard_v1@2048` after the sensitivity is
confirmed on the first four new points.

After the batch:

```bash
python scripts/summarize_internal_code_eval_panel.py \
  --run qwen3-8b-base=outputs/internal_code_eval_panel/qwen3-8b-base \
  --run pope-step60=outputs/internal_code_eval_panel/pope-step60 \
  --run rl-recovery-step200=outputs/internal_code_eval_panel/rl-recovery-step200 \
  --run pope-exp-step30=outputs/internal_code_eval_panel/pope-exp-step30 \
  --run pope-exp-step60=outputs/internal_code_eval_panel/pope-exp-step60 \
  --run pope-exp-step80=outputs/internal_code_eval_panel/pope-exp-step80 \
  --run armb-step10=outputs/internal_code_eval_panel/armb-step10 \
  --lcb-score qwen3-8b-base=0.2214 \
  --lcb-score pope-step60=0.3435 \
  --lcb-score rl-recovery-step200=0.4122 \
  --lcb-score pope-exp-step30=0.2812 \
  --lcb-score pope-exp-step60=0.2344 \
  --lcb-score pope-exp-step80=0.2031 \
  --lcb-score armb-step10=0.2969 \
  --output-json outputs/internal_code_eval_panel/primary_batch.summary.json \
  --output-md outputs/internal_code_eval_panel/primary_batch.summary.md
```

Keep the interpretation conservative:

- The seven-point batch does not support using `hard_v1@2048` pass rate as a cheap fast-LCB triage signal.
- Budget metrics correlate while pass rate does not, so keep the panel as a reasoning-length/answer-emission diagnostic.
- For checkpoint selection, use a small LCB-style sentinel set or a stratified task-family mini benchmark instead of
  this semantic decomposition panel.
