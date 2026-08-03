# Deep Research OSS Adaptation

## Decision

Use the current repository's integrated `verl` Search-R1-like multi-turn tool path as the training baseline. Do not vendor the old Search-R1 fork wholesale.

## Why

- `OpenSeeker` is useful as an SFT/evaluation trajectory reference. Its public scores include BrowseComp results, but its runtime is a streaming `/v1/completions` agent plus Serper/Jina/sandbox tooling, not a ready Ascend RL trainer.
- `Search-R1` is the right training reference, but the upstream repo is CUDA/vLLM oriented and old relative to this repository. The local `verl/` already contains the maintained Search-R1-like `SearchTool`, reward function, dataset preprocessor, and GRPO config.
- The narrow interface we need to own locally is only: a `/retrieve` service, parquet data in the Search-R1-like schema, and a cluster smoke wrapper.

## Local Smoke Components

- `scripts/serve_local_search_retriever.py`: serves `POST /retrieve` in the shape expected by `verl.tools.search_tool.SearchTool`.
- `scripts/build_deepresearch_search_dataset.py`: converts `data/local_search_smoke/tasks.jsonl` to `train.parquet` and `test.parquet` with `data_source=searchR1_nq`, so the existing `search_r1_like_qa_em` reward is used.
- `scripts/run_deepresearch_search_grpo_smoke.sh`: builds the tiny dataset, writes a run-local tool config, checks the retriever, then launches `verl.trainer.main_ppo` with `search_multiturn_grpo`. It sets `PYTHONNOUSERSITE=1` so `/path/to/root/.local` packages do not shadow the shared conda env.
- `scripts/submit_deepresearch_search_4b_smoke.sh`: a verified 2-NPU local smoke wrapper.
- `scripts/submit_deepresearch_search_30b_sft_smoke.sh`: the same flow pointed at the 30B SFT checkpoint for an 8-NPU node.

## Commands

Prepare data and inspect the resolved config:

```bash
CHECK_ONLY=1 bash scripts/run_deepresearch_search_grpo_smoke.sh
```

Start the local retriever:

```bash
/path/to/workspace/miniforge3/envs/verl-rl-train/bin/python \
  scripts/serve_local_search_retriever.py \
  --docs data/local_search_smoke/docs.jsonl \
  --host 127.0.0.1 \
  --port 8000
```

Run a tiny GRPO smoke:

```bash
bash scripts/submit_deepresearch_search_4b_smoke.sh
```

Run the same smoke from the 30B SFT checkpoint on an 8-NPU node:

```bash
bash scripts/submit_deepresearch_search_30b_sft_smoke.sh
```

## Verified Smoke

On 2026-05-19, the 4B smoke completed one GRPO update on 2 logical NPUs with:

- `Training Progress: 1/1`
- checkpoint: `verl/checkpoints/deepresearch_search_r1_like/deepresearch_local_4b_smoke_0519_npu01/global_step_1`
- metrics present for `generate_sequences`, `tool_calls`, `reward`, `update_actor`, `save_checkpoint`, and `update_weights`
- final validation completed with `val-core/searchR1_nq/acc/mean@1: 0.0`

The zero score is expected for this wiring smoke; the success criterion was the full RL control flow, not task quality.

When running inside the current 2-NPU container, use logical devices:

```bash
ASCEND_RT_VISIBLE_DEVICES=0,1 bash scripts/submit_deepresearch_search_4b_smoke.sh
```

Using physical device ids such as `6,7` made `torch_npu` report zero visible devices in this container.

## Next Gap

This proves the training/evaluation wiring against a tiny synthetic local corpus. To move toward BrowseComp-like deep research training, replace the synthetic corpus with a frozen retrieval corpus or logged Serper/Jina documents, then scale data before turning on live search only for evaluation.
