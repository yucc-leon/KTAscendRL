# Publication triage

`KTAscendRL` is a valuable Ascend-NPU RL workspace, but the current GitHub repository is only a
small initial skeleton while most of the working source is untracked. Treat this as a source-recovery
and allowlist exercise, not as a normal dirty-branch push.

## Candidate source

- project-owned `scripts/`, `docs/`, tests, README material, and small reward/evaluation modules;
- the reviewed `agent_bench_rl` recipe under `cann-recipes-train/agent_rl/agent_bench_rl`;
- small, clearly owned Ascend patches with an upstream commit and license reference;
- reproducibility manifests and environment-variable based launch instructions.

## External or historical source

- `verl/`, `SandboxFusion/`, `cann-recipes-train/`, `third_party_megatron/`: keep as pinned upstream
  dependencies or publish a separate patch/fork, not as an undifferentiated copy;
- `data/`, `models/`, `checkpoints/`, `eval_results/`, `outputs/`, `logs/`, `wandb/`, and caches:
  private archive only;
- `.teacher_key`, `.wandb_api_key`, and any other credential-like file: never stage; rotate if real.

## Safe commit order

1. preserve the current tree and record its source commit/remote;
2. commit README, license, ownership notes, and ignore rules;
3. commit source/docs by workstream (CodeRL, DeepResearch/Search-R1, AgentBench);
4. add only small fixtures and manifests;
5. push a review branch, not `main`, until the staged tree passes a secret/path scan.

The large local tree is evidence and recovery material. Its existence should be recorded by an
artifact manifest, never inferred from a public checkout.
