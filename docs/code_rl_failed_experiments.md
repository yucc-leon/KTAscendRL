# CodeRL Failed Experiments

This note records CodeRL paths that were tried and should not be treated as the current launch path.

## Current Baseline

The active CodeRL training path is:

- `scripts/submit_code_rl_megatron.sh`
- `scripts/internal/code_rl_megatron_dense.sh`
- `scripts/internal/code_rl_megatron_30b_moe.sh`
- conda env: `/path/to/workspace/miniforge3/envs/verl-megatron`
- backend: `ppo_megatron_trainer.yaml` with Megatron/MindSpeed actor/ref and vLLM-Ascend rollout
- code execution reward: SandboxFusion `/run_code`
- optional post-train LCB hook: `scripts/run_lcb_after_coderl_train.sh`

Do not use the old `RECIPE=code_rl bash scripts/cluster_entrypoint.sh` CodeRL branch for new coding RL
experiments. It belongs to the earlier FSDP/SandboxFusion path.

## Failed Or Deprecated Paths

### FSDP Hybrid Engine CodeRL

The original CodeRL path used `cluster_entrypoint.sh` and FSDP hybrid engine. It could start training but was not
stable: after repeated rollout/training switches, it hit NPU/HCCL synchronization failures in FSDP all-gather
unshard. Increasing timeouts and changing batch/sequence settings did not remove the failure mode.

Decision: do not continue this path for CodeRL. Keep `cluster_entrypoint.sh` only for legacy non-CodeRL workflows
until those are migrated.

### CANN Recipe FSDP/ScaleBox Detour

`cann-recipes-train/agent_rl/qwen2_code_rl` is useful as a reference for CodeRL data/reward conventions, but it is
not the active training backend here. Its recipe assumes a different stack and ScaleBox `/common_evaluate_batch`.
Mixing it into the current Megatron/SandboxFusion path caused confusion between:

- FSDP vs Megatron actor/ref backend
- ScaleBox vs SandboxFusion reward endpoints
- `reward_manager=prime` vs the current custom reward path

Decision: use CANN recipes as read-only reference unless explicitly rebuilding a separate ScaleBox/FSDP lane.

### 8B KodCode Launch Attempts On 2026-06-01

The refined CodeR1/coder1-style data conversion succeeded, but multiple platform launches failed before producing a
usable training curve:

- `5581`: resource/script mismatch; platform requested one shape while the script used another.
- `5586`: vLLM rollout init failed on a 4-NPU shape with Ascend stream/resource allocation failure during graph capture.
- `5588`: submitted with the wrong resource selector and a driver-version constraint that should be left to the system.
- `5600`: 8-NPU request reached data loading, then failed before training with a vLLM Ascend compile error:
  `g++: internal compiler error: Segmentation fault signal terminated program cc1plus`.
- `5602`: an eager-mode diagnostic was submitted and then cancelled; do not continue that branch unless the explicit goal
  is to isolate vLLM compile/cudagraph behavior.

Decision: reproduce a known-good Megatron CodeRL runtime first, then change only one variable at a time
(`MODEL_PATH`, `CODE_RL_DATA_DIR`, or reward script).

### FSDP Cold-Start SFT Detour On 2026-06-03

`scripts/submit_coderl_cold_start_sft.sh` and
`scripts/submit_coderl_cold_start_sft_multinode.sh` were created to test protocol cold-start data, but they used
`verl.trainer.sft_trainer` with `engine=fsdp`. This violated the project boundary that all formal CodeRL training must
use Megatron/MindSpeed. A 2-node diagnostic task (`5718`, `coderl-8b-base-sft-answeronly-n100-2node-0602`) did prove
that the platform's 2-node rendezvous worked, but it produced FSDP-sharded checkpoints rather than the required
Megatron/MindSpeed artifacts.

The FSDP checkpoint was merged to HF only for diagnosis and evaluated on the fixed LCB v6 20-sample slice
(`LCB_SAMPLE_SIZE=20`, `LCB_SAMPLE_SEED=42`). Result: `0.20` pass@1, with no generated sample preserving the requested
`<answer>` tag, 2 no-extraction failures, 3 multi-code-block failures, and 3 outputs hitting the 8192-token cap.

Decision: do not use this SFT path for formal training. The scripts now require `ALLOW_FSDP_DIAGNOSTIC=1` for any
non-check run. If protocol cold-start is still needed, reimplement it on the Megatron/MindSpeed path before submitting
training.

## Known-Good Reference

`logs/code_rl_8b_base_coder1prompt_r8_0529b_1630.log` reached `training/global_step:1` on the Megatron path with:

- model: `/path/to/workspace/models/Qwen3-8B-Base`
- train backend: Megatron/MindSpeed
- rollout backend: vLLM-Ascend
- rollout `max_seq_len=8192`
- rollout `tensor_parallel_size=2`
- `enforce_eager=False`

Use this as the first runtime-alignment reference before evaluating data or reward changes.

## Cleanup Rule

New CodeRL scripts should either be part of the current Megatron path or be clearly named as one-off diagnostics under
`logs/` or `docs/`. Do not add new top-level submit wrappers for failed branches.
