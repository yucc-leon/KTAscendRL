# Repository Guidelines

## AI Quickstart
After reading this file and building `.context-hub/context-packs/KTAscendRL.md`, read
`docs/AI_QUICKSTART.md` before changing training or evaluation scripts. It records the current
DeepResearch/Search-R1 baseline, verified 4B runs, 30B Instruct launch order, and BrowseComp
cost controls. Use `docs/README.md` as the documentation index.

## Project Structure & Module Organization
This repository collects Ascend NPU RL training workflows for code, math, and agent tasks. The main adapted training stack lives in `verl/`, with tests under `verl/tests/`. Cluster launch, evaluation, dataset, and debug utilities live in `scripts/`; start with `scripts/README.md` before changing launch behavior. Project notes and handoff reports are in `docs/` plus top-level reports such as `stage2plan.md`. Datasets are stored under `data/`, evaluation outputs under `eval_results/`, and generated runs under `logs/`, `outputs/`, `tensorboard_log/`, `wandb/`, and `checkpoints/`. Treat `SandboxFusion/`, `cann-recipes-train/`, and `third_party_megatron/` as external or vendored code unless the task explicitly targets them.

## Build, Test, and Development Commands
- `MODEL_SIZE=8b CHECK_ONLY=1 bash scripts/submit_code_rl_megatron.sh`: check the active CodeRL Megatron launch path without starting training.
- `MODEL_SIZE=8b CLUSTER_RUN=1 bash scripts/submit_code_rl_megatron.sh`: submit the active CodeRL Megatron training recipe on the cluster.
- `export EVAL_TASK=math MODEL_PATH=/path/to/model; bash scripts/run_eval.sh`: run MATH500/AIME-style evaluation.
- `export EVAL_TASK=lcb MODEL_PATH=/path/to/model; bash scripts/run_eval.sh`: run LiveCodeBench evaluation through a local vLLM OpenAI-compatible server.
- `bash scripts/test_ckpt_megatron.sh`: run a short Megatron checkpoint smoke test.
- `cd verl && pytest tests/test_protocol_on_cpu.py`: run a focused CPU pytest; use narrower paths for quick validation.
- `cd verl && ruff check .`: lint Python according to `verl/pyproject.toml`.

## Coding Style & Naming Conventions
Use Python 3.10+ style in `verl/` and 4-space indentation for Python. Ruff is configured with a 120-character line length, import sorting, Pyflakes, pycodestyle, pyupgrade, and bugbear checks. Name Python tests `test_*.py`; name cluster scripts by task, size, and backend, for example `submit_code_rl_megatron.sh`. Shell scripts should use `set -euo pipefail` for new operational entrypoints and keep environment variables uppercase.

## Testing Guidelines
Prefer focused tests before full training runs. For Python changes, run the closest `pytest` target under `verl/tests/` and include CPU tests when NPU hardware is not required. For launch-script changes, run the smallest available smoke path, such as `scripts/test_ckpt_megatron.sh`, and document required services like ScaleBox or SandboxFusion.

## Commit & Pull Request Guidelines
The visible history only contains `Initial commit`, so use concise imperative commits such as `Add code RL evaluation script` or `Fix Megatron checkpoint smoke test`. PRs should describe the changed recipe or module, list validation commands, note required NPU/service dependencies, and avoid committing generated artifacts from `checkpoints/`, `logs/`, `outputs/`, `tensorboard_log/`, `wandb/`, or `eval_results/`.

## Security & Configuration Tips
Do not hard-code credentials, proxy hosts, model tokens, or private dataset paths. Pass values through environment variables such as `ALL_PROXY`, `MODEL_PATH`, `CKPT_PATH`, and `SCALEBOX_URL`.

## Context Hub（认知蒸馏）
- 会话开始时，如果项目中存在 `.context-hub/`，AI 应主动尝试生成并读取当前项目的 context pack：
  `python .context-hub/scripts/build_context_pack.py --project <project>`，
  然后读取 `.context-hub/context-packs/<project>.md`
- 如果生成失败，退化为只读 `.context-hub/axioms/axioms.md` 和当前项目最近的 observations；不要让用户手动排查，除非缺失会阻塞任务判断
- 对话结束时（或用户说"收工"/"结束"），如果当天尚未记录且确有高信号判断，再按 `.context-hub/SCHEMA.md` 格式提取 1-3 条 observation；不要把每次普通交互都写成 observation
- 写入 `.context-hub/observations/<project>/YYYY-MM-DD.md`（把 `<project>` 替换成当前项目名，如 `synzh`）
- 只记录有判断含量的内容（做了什么决策、为什么），不记录纯执行动作
- 优先记录项目本身的判断（技术选择、质量策略、架构决策等）；关于工具/流程/基础设施的 meta 观察每天最多 1 条
- 主动关注 [失败] 类 observation——翻车、回退、预期落空的判断对长期蒸馏价值最高，不要只记"做对了什么"
- 做判断时优先参考 context pack；必要时再查 `.context-hub/axioms/axioms.md` 和相关 observations
- 用户只需要做必要的认知补充或确认；常规读取、生成 context pack、写 observation、运行 validator 应由 AI 主动完成
- 写完 observation 后运行 `python .context-hub/scripts/validate.py`；如果只有既有历史数据 warning，可继续
- 最后提醒用户运行 `cd .context-hub && bash sync.sh` 同步（AI 不应在未确认时自动 push）
