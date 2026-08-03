# CodeRL Robust Cold-Start SFT

## Purpose

Qwen3-8B-Base showed unstable behavior under tiny CodeRL SFT interventions. The previous n400 API-rationale
run damaged LiveCodeBench output format, and the n120 thinking-lane run only recovered the score to the base
sample20 level while still producing long or repeated-code-block outputs.

This route is a base-model cold-start recipe rather than a benchmark-specific patch. It is intended to be portable
to less predictable base checkpoints before CodeRL RL:

- push the model into a stable code-instruction distribution with more than 120 curated rows;
- keep executable coding tasks as the dominant lane;
- keep a small thinking-format lane for compatibility with company post-train data;
- use Qwen SFTData only as a filtered Python code-instruction anchor, not as an unfiltered dump.

## Active Fallback - Qwen Code n30k

The n120/n1k protocol SFT pilots did not reliably override Qwen3-8B-Base's LCB prompt continuation prior. A
larger fallback uses Qwen3 SFTData code rows as a broad code-instruction anchor, with a smaller strict executable
Python lane from local CodeRL/KodCode data. This is a general code-SFT cold-start recipe, not an LCB-only
format patch. Raw Qwen rows may include explanations, examples, Chinese responses, or code/text interleaving;
that is acceptable for broad code-query behavior. LCB-only code-block behavior should be controlled by the eval
prompt and decoder path, not by collapsing the whole SFT mix into one narrow response format.

Current main data:

- data: `data/coderl_qwen_code_sft_mix_n30k_v1`
- mix: about 85% raw/natural Qwen SFTData code rows, 15% strict executable rows
- train lanes: `qwen_python_code` 25521, `strict_exec_code` 4479
- validation lanes: `qwen_python_code` 829, `strict_exec_code` 171
- accepted Qwen Python-code candidates before sampling: 101076
- rejected markers in train/validation: 0 for `###`, `YOUR CODE HERE`, `<think>`, `<answer>`
- token/loss-mask audit over 256 train rows: `empty_loss_mask=0`, `target_mismatch=0`,
  `generation_prompt_mismatch=0`

Known result:

- task `5980 / cr8b-qwencode-n30k` finished successfully
- LCB v6 sample20 after SFT: 2/20, average output 4096 tokens
- This should not be interpreted as "30k natural code SFT cannot align format"; the next investigation is
  train/eval chat-template alignment and loss-mask semantics for Qwen3 base, especially `enable_thinking`
  unset/false/true behavior.

Template/loss-mask diagnosis:

- Qwen SFTData's own Megatron path is documented in
  `/sharedata/data/raw_corpus/Qwen3-repo/SFTData/README.md`: `process_data.py` writes ChatML JSONL, then
  `scripts/binarize.py ${version_tag} --mask-prompt --mask-chatml-role --mask-vision-response --seq-len 8192`
  builds Megatron indexed data.
- Their `binarize.py` ChatML mask semantics are not Verl's original assistant-only mask:
  - system/user content is masked out when `--mask-prompt` is enabled;
  - ChatML role strings are masked out when `--mask-chatml-role` is enabled;
  - ChatML special tokens, turn-ending `<|im_end|>\n`, assistant content, and final EOD remain in loss.
- The local `verl.utils.dataset.MultiTurnSFTDataset` now supports `data.loss_mask_style=qwen_megatron` to match
  this Megatron-style mask. `scripts/submit_coderl_protocol_sft_megatron.sh` defaults to:
  `data.loss_mask_style=qwen_megatron`, `data.mask_prompt=True`, `data.mask_chatml_role=True`,
  `data.append_eod=True`.
- `full_template_mismatch` remains expected for Qwen3 HF full-message chat templates because they insert an empty
  `<think></think>` block. For this SFT path, the intended training distribution is the Qwen SFTData Megatron
  ChatML distribution, not HF full-message empty-think insertion.

LCB/code-only diagnostic:

- `scripts/build_coderl_qwen_code_sft_mix.py --normalize-qwen` rewrites Qwen rows to exactly one Python code block.
- This mode is only for isolating eval-format effects. It is not the default broad code-SFT recipe.
- task `6007 / cr8b-qwencode-n30k-v2` was canceled after realizing this path was too benchmark-format-specific.

Builder:

```bash
/path/to/workspace/miniforge3/envs/verl-megatron/bin/python \
  scripts/build_coderl_qwen_code_sft_mix.py \
  --output-dir data/coderl_qwen_code_sft_mix_n30k_v1 \
  --train-size 30000 \
  --val-size 1000 \
  --qwen-ratio 0.85
```

Audit command:

```bash
/path/to/workspace/miniforge3/envs/verl-megatron/bin/python \
  scripts/audit_coderl_sft_masks.py \
  --data-dir data/coderl_qwen_code_sft_mix_n30k_v1 \
  --limit 256 \
  --print-samples 2 \
  --disable-enable-thinking-key \
  --loss-mask-style qwen_megatron \
  --strict
```

Submitted training:

```text
5980 / cr8b-qwencode-n30k
```

Expected steps: about 1875 for one epoch with `TRAIN_BATCH_SIZE=16`. After the HF checkpoint is exported, run the
fixed LCB v6 sample20 gate before any CodeRL RL.

## Data Builder

```bash
scripts/build_coderl_robust_sft_mix.py
```

Default mix:

- `strict_exec_code`: 70%, from `data/code_rl/train.parquet` and `data/kodcode_coder1_refined/train.parquet`
- `thinking_exec_code`: 10%, from `data/coderl_capability_sft_qwen35_think_n120_v1/train.parquet`
- `qwen_code_anchor`: 20%, from selected Qwen SFTData code JSONL files under
  `/sharedata/data/raw_corpus/Qwen3-repo/SFTData`

Important filters:

- strict executable lane uses exactly one Python markdown code block as assistant target;
- Qwen anchor lane requires a Python code block and rejects obvious Go/C++/SQL/cloud/devops samples;
- Qwen anchor max fences defaults to 2 to avoid multi-block/tutorial-style examples;
- thinking lane keeps `<think>...</think><answer>...</answer>` but remains low-ratio.

Build the current n1k pilot:

```bash
/path/to/workspace/miniforge3/envs/verl-megatron/bin/python \
  scripts/build_coderl_robust_sft_mix.py \
  --output-dir data/coderl_robust_sft_mix_n1k_v1 \
  --train-size 1000 \
  --val-size 100
```

Generated n1k report:

- train: 1000
- validation: 100
- train lanes: strict 700, Qwen anchor 198, thinking 102
- validation lanes: strict 70, Qwen anchor 22, thinking 8
- bad anchor scan: 0 obvious Go/C++/SQL/cloud/devops hits

Review files:

```bash
data/coderl_robust_sft_mix_n1k_v1/report.json
data/coderl_robust_sft_mix_n1k_v1/review_sample.jsonl
```

## Training Pilot

The SFT runner is still the Megatron/MindSpeed path:

```bash
scripts/submit_coderl_protocol_sft_megatron.sh
```

Do not run this locally unless it is a `CHECK_ONLY`; the local workspace container may expose only a subset of
physical NPUs. Platform allocation uses `--gpu 4` for 8 physical NPUs, while the runner keeps
`N_GPUS_PER_NODE=8`.

Submitted pilot:

```text
5913 / cr8b-robust-sft-mix-n1k-0604
```

Result:

- task status: success
- train steps: 62
- final train/loss: 0.498324
- validation loss: 0.456034
- Megatron checkpoint:

```bash
checkpoints/cr8b-robust-sft-mix-n1k-0604/global_step_62/dist_ckpt
```

- HF checkpoint:

```bash
checkpoints/cr8b-robust-sft-mix-n1k-0604/global_step_62/huggingface
```

Command shape:

```bash
tp task submit --name cr8b-robust-sft-mix-n1k-0604 \
  --dc 19 --image 346 --cpu 64 --mem 512 --gpu 4 --replicas 1 --max-run-seconds 14400 \
  --cmd "cd /path/to/KTAscendRL && \
EXP_NAME=cr8b-robust-sft-mix-n1k-0604 \
MODEL_PATH=/path/to/workspace/models/Qwen3-8B-Base \
DATA_DIR=/path/to/KTAscendRL/data/coderl_robust_sft_mix_n1k_v1 \
NNODES=1 N_GPUS_PER_NODE=8 TRAIN_BATCH_SIZE=16 MICRO_BATCH_SIZE_PER_GPU=1 MAX_LENGTH=8192 \
TOTAL_EPOCHS=1 TRAIN_MAX_SAMPLES=1000 VAL_MAX_SAMPLES=100 SAVE_FREQ=after_each_epoch TEST_FREQ=-1 \
LR=1e-6 MIN_LR=1e-7 LR_WARMUP_STEPS=5 TRAIN_TP=2 TRAIN_PP=1 TRAIN_CP=1 CLUSTER_RUN=1 \
bash scripts/submit_coderl_protocol_sft_megatron.sh"
```

## Acceptance Gate

After SFT finishes, do not start RL immediately. First serve the HF checkpoint and run the fixed LCB v6 sample20
gate:

```bash
LCB_SAMPLE_SIZE=20 LCB_SAMPLE_SEED=42 bash scripts/eval_remote_sft_benchmarks.sh
```

Compare against:

- Qwen3-8B-Base sample20: 3/20, avg output about 419 tokens
- n400 API-rationale SFT: 1/20, avg output about 6820 tokens
- n120 thinking-lane SFT: 3/20, avg output about 2721 tokens

The pilot is only a valid RL initialization if it improves or preserves pass count while keeping output distribution
healthy:

- no frequent repeated code fences;
- no benchmark-continuation patterns;
- no systematic 16k token cap hits;
- strict single-code-block extraction remains stable.

If sample20 passes this gate, run a short CodeRL Megatron RL smoke. If it fails, inspect output style before changing
RL reward or rollout settings.

## Gate Result - 2026-06-04

The robust n1k checkpoint did not pass the LCB gate.

16k diagnostic:

- task `5917 / lcb20-cr8b-robust-n1k-s62-0604`
- stopped early because generation was clearly stuck in long-output mode
- at 1/20 completed, remaining requests were still generating at about 50 tokens/s

4k diagnostic:

- task `5924 / lcb20-cr8b-robust-n1k-s62-4k`
- fixed v6 sample20, seed 42
- score: 0/20
- average output: 2362.4 tokens reported by EvalScope
- measured output chars: avg 7844.9, median 6037, max 17275
- code fences: avg 31.1, median 4, max 187
- bad markers: `### Response` in 9/20, `### Answer` in 12/20, `### Explanation` in 11/20,
  `### Format` in 7/20, `# YOUR CODE HERE` in 6/20
- error split: syntax/runtime extraction errors 11/20, wrong answers 9/20
- report:

```bash
eval_results/lcb_cr8b-robust-sft-mix-n1k-step62-4k_official_v6_20250201_20250531_0604_1224/reports/cr8b-robust-sft-mix-n1k-step62-4k/live_code_bench.json
```

Conclusion:

This is not a usable RL initialization. Increasing SFT size from n120/n400 to n1k and adding filtered Qwen SFTData
did not remove the Qwen3-8B-Base benchmark-continuation failure mode. The model still learns to continue
`### Question` / `### Answer` / `### Format` patterns and repeats code blocks. The next attempt should change the
supervised target and prompt distribution more aggressively, not simply increase the same mixture.

## Tokenization Audit - 2026-06-04

The failed n1k run also exposed a CodeRL SFT launch issue around Qwen3 chat-template kwargs.

Diagnostic:

```bash
/path/to/workspace/miniforge3/envs/verl-megatron/bin/python \
  scripts/audit_coderl_sft_masks.py \
  --data-dir data/coderl_robust_sft_mix_n1k_v1 \
  --limit 8
```

Result with the old default `DATA_ENABLE_THINKING_KEY=enable_thinking`:

- `target_mismatch=0`: the shifted SFT loss target matches the assistant text, so the main loss mask is not empty
  and not supervising the user prompt;
- `generation_prompt_mismatch=8`: the prefix before the first supervised assistant token does not match the
  tokenizer generation prompt;
- Qwen3 inserts an empty `<think></think>` block when the row has `enable_thinking=False`, while the dataset's
  per-message tokenization trained the answer immediately after `<|im_start|>assistant\n`.

Result after disabling the column:

```bash
/path/to/workspace/miniforge3/envs/verl-megatron/bin/python \
  scripts/audit_coderl_sft_masks.py \
  --data-dir data/coderl_robust_sft_mix_n1k_v1 \
  --limit 8 \
  --disable-enable-thinking-key
```

- `target_mismatch=0`
- `generation_prompt_mismatch=0`

The SFT wrapper now defaults `DATA_ENABLE_THINKING_KEY=__disabled_enable_thinking__`. To intentionally test Qwen3
no-thinking prompt behavior, set `DATA_ENABLE_THINKING_KEY=enable_thinking` explicitly and run the audit before
submitting a training job.
