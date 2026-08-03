# RL 训练集群脚本

## 提交命令

在集群网页的启动命令栏填入：

### Code RL（当前主线：Megatron 后端）
```bash
MODEL_SIZE=8b CLUSTER_RUN=1 \
bash /path/to/KTAscendRL/scripts/submit_code_rl_megatron.sh
```

只检查路径和依赖，不启动训练：
```bash
MODEL_SIZE=8b CHECK_ONLY=1 \
bash /path/to/KTAscendRL/scripts/submit_code_rl_megatron.sh
```

### DeepResearch Search-R1
```bash
bash /path/to/KTAscendRL/scripts/submit_deepresearch_search_4b_smoke.sh
```

## 可选参数

| 变量 | 默认值 | 说明 |
|------|--------|------|
| `MODEL_SIZE` | `8b` | CodeRL 模型大小: `4b` / `8b` / `30b` / `30b_sft` |
| `CKPT_PATH` | 自动生成 | checkpoint 保存路径 |
| `ALL_PROXY` | 无 | 代理（git clone / HuggingFace 下载需要） |

## 前置依赖

- **CodeRL**: 当前只使用 Megatron 后端入口 `scripts/submit_code_rl_megatron.sh`；旧 FSDP
  `cluster_entrypoint.sh` CodeRL 分支已废弃，失败原因见 `docs/code_rl_failed_experiments.md`。
- **CodeRL reward**: 默认使用 SandboxFusion `/run_code`，由 Megatron 入口脚本在训练任务内启动。
- **LiveCodeBench eval**: 需要完整 `LiveCodeBench` 源码 checkout；默认使用 `/path/to/workspace/workspace/LiveCodeBench`，优先链接本地数据 `data/livecodebench/code_generation_lite`，并默认把 `HF_ENDPOINT` 设为 `https://huggingface.co`（如需镜像可改 `LCB_HF_ENDPOINT`）
- **BrowseComp eval**: 默认使用 OpenAI Responses API + `web_search` 工具；先用 `CHECK_ONLY=1` 验证数据链路，再设置 `OPENAI_API_KEY` 和 `BROWSECOMP_MODEL`

## Benchmark 评测

### LiveCodeBench
```bash
export EVAL_TASK=lcb
export MODEL_PATH=/path/to/workspace/models/Qwen3-4B-Instruct-2507
export LCB_MODEL=Qwen/Qwen3-235B-A22B
bash scripts/run_eval.sh
```

先只检查依赖和数据，不启动模型推理：
```bash
export MODEL_PATH=/path/to/workspace/models/Qwen3-4B-Instruct-2507
CHECK_ONLY=1 bash scripts/eval_livecodebench.sh
```

### Budget Code Eval（内部短输出诊断）

Budget Code Eval 用固定短预算评估代码能力，不替代 LiveCodeBench。当前推荐两段式使用：
v1 跑 thinking-on budget curve，诊断预算压力和答案输出；hard_v1 跑更硬的短输出能力集，
观察 checkpoint 能力移动和失败位置。v0 只作为 12 题 smoke。详细说明见
`docs/budget_code_eval_v1.md`、`docs/budget_code_eval_hard_v1.md` 和 `docs/budget_code_eval_v0.md`。

```bash
python scripts/build_budget_code_eval_v1.py --output-dir data/internal_budget_code_eval_v1

OPENAI_BASE_URL=http://127.0.0.1:8000/v1 OPENAI_API_KEY=EMPTY MODEL_NAME=<served-model-name> \
python scripts/run_budget_code_eval.py \
  --dataset data/internal_budget_code_eval_v1/samples.jsonl \
  --output outputs/budget_code_eval_v1/<model>.budget1024.predictions.jsonl \
  --max-tokens 1024 \
  --resume

python scripts/score_budget_code_eval.py \
  --dataset data/internal_budget_code_eval_v1/samples.jsonl \
  --predictions outputs/budget_code_eval_v1/<model>.budget1024.predictions.jsonl \
  --output outputs/budget_code_eval_v1/<model>.budget1024.scores.jsonl \
  --summary outputs/budget_code_eval_v1/<model>.budget1024.summary.json
```

对 reasoning checkpoint，正式比较时保持 thinking 开启，并跑 `512/1024/2048` 三档；`--disable-thinking`
只作为单独消融，不和 thinking-on 结果混用。

推荐入口是直接跑内部面板：v1 预算曲线 + hard_v1 2048 能力点。先启动本地
OpenAI-compatible server，然后执行：
```bash
OPENAI_BASE_URL=http://127.0.0.1:30201/v1 OPENAI_API_KEY=EMPTY \
MODEL_NAME=<served-model-name> RUN_NAME=<checkpoint-name> \
bash scripts/run_internal_code_eval_panel.sh
```

输出在 `outputs/internal_code_eval_panel/<checkpoint-name>/panel_summary.md`。多 checkpoint 汇总和
LCB 相关性检查：
```bash
python scripts/summarize_internal_code_eval_panel.py \
  --run base=outputs/internal_code_eval_panel/base \
  --run pope60=outputs/internal_code_eval_panel/pope60 \
  --lcb-score base=0.15 \
  --lcb-score pope60=0.23 \
  --output-md outputs/internal_code_eval_panel/summary.md
```

如果要单独调试 hard_v1，可跑 2048 主能力点；1024 只作为预算敏感性消融：
```bash
python scripts/build_budget_code_eval_hard_v1.py --output-dir data/internal_budget_code_eval_hard_v1

OPENAI_BASE_URL=http://127.0.0.1:8000/v1 OPENAI_API_KEY=EMPTY MODEL_NAME=<served-model-name> \
python scripts/run_budget_code_eval.py \
  --dataset data/internal_budget_code_eval_hard_v1/samples.jsonl \
  --output outputs/budget_code_eval_hard_v1/<model>.budget2048.predictions.jsonl \
  --max-tokens 2048 \
  --workers 4 \
  --resume

python scripts/score_budget_code_eval.py \
  --dataset data/internal_budget_code_eval_hard_v1/samples.jsonl \
  --predictions outputs/budget_code_eval_hard_v1/<model>.budget2048.predictions.jsonl \
  --output outputs/budget_code_eval_hard_v1/<model>.budget2048.scores.jsonl \
  --summary outputs/budget_code_eval_hard_v1/<model>.budget2048.summary.json
```

### BrowseComp
```bash
export EVAL_TASK=browsecomp
export OPENAI_API_KEY=<openai_api_key>
export BROWSECOMP_MODEL=gpt-5
export BROWSECOMP_LIMIT=10
bash scripts/run_eval.sh
```

先只检查加密数据下载和解密链路，不调用模型：
```bash
CHECK_ONLY=1 bash scripts/eval_browsecomp.sh
```

默认输出只包含题目 hash、模型回答和判分结果，不写入解密后的题目/答案；只有本地私有调试时再设置 `BROWSECOMP_SAVE_PRIVATE=1`。
BrowseComp scorer 默认使用 `BROWSECOMP_SCORER_WORKERS=1` 做后台判分，agent 跑下一题时
haiku/强模型可以同时判上一题；如需完全复现旧的串行行为，可设 `BROWSECOMP_SCORER_WORKERS=0`。

### BrowseComp-Plus Local

BrowseComp-Plus 使用固定 corpus/index，不依赖 live web search。当前推荐用官方仓库
`external/BrowseComp-Plus` 作为口径，不在本仓库另造 harness。

准备或重建本地数据、corpus、BM25/Qwen3-Embedding indexes：
```bash
HF_ENDPOINT=https://huggingface.co DOWNLOAD_INDEXES=all \
  bash scripts/setup_browsecomp_plus_local.sh
```

如需同时重建 BM25 smoke runtime：
```bash
HF_ENDPOINT=https://huggingface.co DOWNLOAD_INDEXES=all INSTALL_BM25_RUNTIME=1 \
  bash scripts/setup_browsecomp_plus_local.sh
```

只检查本地文件和运行时缺口：
```bash
bash scripts/check_browsecomp_plus_local.sh
```

当前脚本会同时创建 OpenResearcher 兼容链接：
`external/OpenResearcher/Tevatron/browsecomp-plus*`。数据/index 已本地化后，
BM25 服务仍需 Java 21 与 Pyserini/FastMCP 等官方 runtime 依赖。

训练过程中不要频繁跑全量 BrowseComp。先用固定 dev subset 看趋势，默认 20 题、Serper、
每题最多 5 次 search、启用本地 search cache：
```bash
export OPENAI_BASE_URL=http://<target-host>:<port>/v1
export OPENAI_API_KEY=EMPTY
export BROWSECOMP_MODEL=<served-model-name>
export SERPER_API_KEY=<serper_api_key>
export BROWSECOMP_SCORER_BASE_URL=http://<judge-host>:30131/v1
export BROWSECOMP_SCORER_API_KEY=<judge_api_key>
export BROWSECOMP_SCORER_MODEL=<judge-model-name>
bash scripts/eval_browsecomp_dev_subset.sh
```

固定 subset 参数可覆盖，但 checkpoint 对比时应保持一致：
```bash
BROWSECOMP_LIMIT=20 BROWSECOMP_SEED=20260521 BROWSECOMP_MAX_SEARCH_CALLS=5 \
    bash scripts/eval_browsecomp_dev_subset.sh
```

### Serve SFT 30B and Remote Eval

远程 serve 节点：
```bash
bash scripts/serve_qwen3_30b_sft_8card.sh
```

默认从 Megatron root
`/sharedata/sy/code/rl/model/Qwen3-30B-A3B-Base-sft-new-full`
解析最新 HF 导出目录
`/sharedata/sy/code/rl/model/Qwen3-30B-A3B-Base-sft-new-full-iter_0011000-hf`，
并以 `qwen3-30b-a3b-sft` 作为 OpenAI-compatible model name 提供 `/v1` 服务。常用覆盖项：
```bash
HOST=0.0.0.0 PORT=30141 SERVE_PROFILE=long TENSOR_PARALLEL_SIZE=2 \
    bash scripts/serve_qwen3_30b_sft.sh
```

`SERVE_PROFILE=long` 默认使用 `max-model-len=32768`、`max-num-seqs=64`、
`max-num-batched-tokens=32768`、`gpu-memory-utilization=0.92`，适合 LCB/BrowseComp
这类长输入评测；`SERVE_PROFILE=short` 使用 `8192/128/8192/0.90`。30B-A3B
单实例默认 `TP=2`。服务脚本默认开启 OpenAI tool calling
（`ENABLE_AUTO_TOOL_CHOICE=1 TOOL_CALL_PARSER=hermes`），用于 BrowseComp agent 的
`search/visit/find_text` 工具调用（兼容旧的 `open_url`）；如只跑普通 chat/LCB 且需关闭，可设
`ENABLE_AUTO_TOOL_CHOICE=0`。8 卡评测建议用 `scripts/serve_qwen3_30b_sft_8card.sh`，
它会按 `DEVICE_GROUPS=0,1;2,3;4,5;6,7` 起 4 个独立 TP=2 vLLM 后端，
再通过本地 round-robin OpenAI-compatible proxy 暴露一个 `/v1` 入口：
```bash
MODEL_PATH=/sharedata/sy/code/rl/model/Qwen3-30B-A3B-Base-sft-new-full-iter_0011000-hf \
FRONTEND_PORT=30141 \
    bash scripts/serve_qwen3_30b_sft_8card.sh
```

本机评测端：
```bash
export TARGET_OPENAI_BASE_URL=http://<remote-host>:30141/v1
export TARGET_OPENAI_API_KEY=EMPTY
export MODEL_NAME=qwen3-30b-a3b-sft
export SERPER_API_KEY=<serper_api_key>
export JUDGE_OPENAI_BASE_URL=http://<judge-host>:30131/v1
export JUDGE_OPENAI_API_KEY=<judge_api_key>
bash scripts/eval_remote_sft_benchmarks.sh
```

默认会跑 EvalScope LCB v6 official window 与 BrowseComp Serper agent smoke。只检查服务连通性：
```bash
TARGET_OPENAI_BASE_URL=http://<remote-host>:30141/v1 CHECK_ONLY=1 \
    bash scripts/eval_remote_sft_benchmarks.sh
```

### Code/Agent SFT Checkpoint Eval

Step-3.5 code/agent SFT 的训练和评估拆开跑。训练后若 LCB 阶段崩掉，可单独恢复评估：
```bash
CHECKPOINT_ITERS=4160 CHECK_ONLY=1 bash scripts/eval_code_agent_sft_lcb.sh
CHECKPOINT_ITERS=4160 bash scripts/eval_code_agent_sft_lcb.sh
```

评估全部 quarter-epoch checkpoints：
```bash
CHECKPOINT_ITERS=1040,2080,3120,4160 bash scripts/eval_code_agent_sft_lcb.sh
```

默认会先把 Megatron checkpoint 导出到 HF，再用 8 卡 vLLM 跑 LCB v5/v6；已有 HF 导出会自动跳过。
只导出不评估可设 `EXPORT_ONLY=1`，已有结果断点跳过可设 `SKIP_EXISTING=1`。
该入口默认使用官方采样参数 `temperature=0.7/top_p=0.8/top_k=20/max_tokens=16384`，
但把 `LCB_EVAL_BATCH_SIZE` 设为 `1`、`LCB_API_TIMEOUT` 设为 `3600`，避免长答案还在生成时
EvalScope/OpenAI client 先超时断开。需要快速 smoke 时建议先跑：
```bash
CHECKPOINT_ITERS=4160 LCB_LIMIT=5 LCB_MAX_TOKENS=4096 bash scripts/eval_code_agent_sft_lcb.sh
```
`LCB_LIMIT` 是按数据文件顺序取前 N 条，只适合 smoke，不适合判断趋势。需要低成本但更有代表性的
抽样评估时用确定性均匀抽样：
```bash
CHECKPOINT_ITERS=4160 LCB_SAMPLE_SIZE=20 LCB_SAMPLE_SEED=42 bash scripts/eval_code_agent_sft_lcb.sh
```
若诊断 Step-3.5 code/agent SFT 这类 assistant 侧以 `<think>` 开始的 checkpoint，可加：
```bash
LCB_ASSISTANT_PREFILL=$'<think>\n'
```
这只是训练/推理格式对齐诊断开关；不要把它和 `enable_thinking=false` 或 `/no_think` 混为同一种配置。
当前 vLLM-Ascend 的 `aclnnMoeGatingTopK` 在部分环境下不支持 Qwen3 MoE 的 renormalized
top-k routing；该入口默认设置 `KTASCEND_PATCH_MOE_RENORM=1`，让 renormalized routing
退回 native topk+renorm 路径，避免 serve 在 profile_run 阶段崩溃。

### Code RL Megatron

这是唯一推荐的 CodeRL 训练入口。失败/废弃路线统一记录在
`docs/code_rl_failed_experiments.md`。

统一入口按 `MODEL_SIZE` 选择模型尺寸和默认并行配置。只做本地路径/环境检查：
```bash
MODEL_SIZE=8b CHECK_ONLY=1 bash scripts/submit_code_rl_megatron.sh
```

提交到 8 卡平台任务后，任务命令使用：
```bash
MODEL_SIZE=8b CLUSTER_RUN=1 bash scripts/submit_code_rl_megatron.sh
```

平台 smoke 可限制 1 step：
```bash
CODE_RL_PRESET=lcb_smoke MODEL_SIZE=8b CLUSTER_RUN=1 \
bash scripts/submit_code_rl_megatron.sh
```

`CODE_RL_PRESET=lcb_smoke` 是当前已验证的 EvalScope LCB sample20 闭环配置。它使用
`data/coderl_lcb_v6_sample20_seed42_evalscope_rl`、`scripts/lcb_code_fence_reward.py`、full-pass
binary reward 和 fail-fast testcase 执行；同时把 vLLM rollout KV 压力降到
`ROLLOUT_GPU_MEMORY_UTILIZATION=0.6`、`ROLLOUT_MAX_NUM_SEQS=16`、
`ROLLOUT_MAX_MODEL_LEN=6144`、`ROLLOUT_MAX_NUM_BATCHED_TOKENS=6144`。2026-06-05
平台任务 `6065 / cr8b-lcb20-b8-kvlow` 已完成
`initial val -> rollout -> reward -> PPO update -> checkpoint save -> update_weights -> final val`。
不要把旧的 `TRAIN_BATCH_SIZE=4` smoke 当作 async rollout 配置使用；当前 agent loop 有 8 个
worker，训练 batch 至少应能被 8 整除，否则会触发 equal chunk assertion。

如果需要从 EvalScope LCB JSONL 重新生成 CodeRL parquet：
```bash
/path/to/workspace/miniforge3/envs/evalscope-lcb/bin/python \
  scripts/prepare_lcb_rl_dataset.py \
  --input-jsonl eval_results/lcb_samples_n20_seed42_0605_171319/official_v6_20250201_20250531.jsonl \
  --output-dir data/coderl_lcb_v6_sample20_seed42_evalscope_rl \
  --validation-copy
```

Qwen3-8B-Base 的协议冷启动不要再走 FSDP SFT。若需要先做 SFT cold start，使用
`scripts/submit_coderl_protocol_sft_megatron.sh`。n120/n1k 级别的小样本 protocol SFT
已经证明压不住 Qwen3-8B-Base 的 LCB `###` 模板续写。当前 active fallback 是
`scripts/build_coderl_qwen_code_sft_mix.py`：从 Qwen3 SFTData 抽几万条 raw/natural Python
code-instruction，再混本地 CodeRL/KodCode strict executable 数据。这个入口服务于通用代码
能力冷启动，不是 LCB-only 格式补丁；raw Qwen assistant 中的解释、示例、代码/文本交织属于正常
code query 形态。LCB 的 exactly-one-code-block 行为应由评测 prompt/decoder 路径约束。
`--normalize-qwen` 只用于 LCB/code-only 诊断，不作为主配方默认。详见
`docs/coderl_robust_cold_start_sft.md`；旧的
`data/coderl_cold_start_sft_api_think_qwen35_n100_v3_clean` 只保留为小样本负例/对照：
```bash
/path/to/workspace/miniforge3/envs/verl-megatron/bin/python \
  scripts/build_coderl_qwen_code_sft_mix.py \
  --output-dir data/coderl_qwen_code_sft_mix_n30k_v1 \
  --train-size 30000 \
  --val-size 1000 \
  --qwen-ratio 0.85

/path/to/workspace/miniforge3/envs/verl-megatron/bin/python \
  scripts/audit_coderl_sft_masks.py \
  --data-dir data/coderl_qwen_code_sft_mix_n30k_v1 \
  --limit 256 \
  --disable-enable-thinking-key \
  --strict
```

8B 小样本 SFT smoke 默认使用单节点 8 张物理 NPU；脚本也支持多节点，但多节点只用于专门通信测试，
不要作为冷启动 smoke 的默认路径。当前平台的 `--gpu` 参数按半数换算，申请 8 张物理 NPU 时使用
`--gpu 4`，但训练脚本内部仍然设置 `N_GPUS_PER_NODE=8`：
```bash
tp task submit --name cr8b-sft-v3 \
  --dc 19 --image 346 --cpu 64 --mem 512 --gpu 4 --replicas 1 --max-run-seconds 14400 \
  --cmd "cd /path/to/KTAscendRL && \
EXP_NAME=cr8b-sft-v3 \
MODEL_PATH=/path/to/workspace/models/Qwen3-8B-Base \
DATA_DIR=/path/to/KTAscendRL/data/coderl_cold_start_sft_api_think_qwen35_n100_v3_clean \
NNODES=1 N_GPUS_PER_NODE=8 TRAIN_BATCH_SIZE=16 MICRO_BATCH_SIZE_PER_GPU=1 MAX_LENGTH=8192 \
TOTAL_EPOCHS=1 TRAIN_MAX_SAMPLES=93 VAL_MAX_SAMPLES=20 SAVE_FREQ=after_each_epoch TEST_FREQ=-1 \
LR=2e-6 LR_WARMUP_STEPS=1 TRAIN_TP=2 TRAIN_PP=1 TRAIN_CP=1 CLUSTER_RUN=1 \
bash scripts/submit_coderl_protocol_sft_megatron.sh"
```

SFT 后接 RL 时，保持 prompt/reward 协议一致，显式打开 think+answer 和强制 think：
```bash
CODE_R1_PROMPT=1 CODE_R1_PROMPT_MODE=think_answer CODE_R1_REQUIRE_THINK=1 \
REWARD_SCRIPT=/path/to/KTAscendRL/scripts/code_r1_style_reward.py \
MODEL_SIZE=8b CHECK_ONLY=1 bash scripts/submit_code_rl_megatron.sh
```

如果目标是对齐 EvalScope/LCB 官方评测，不要使用 `<think>/<answer>` 协议。LCB 默认 prompt
只要求一个 Python markdown code block，因此冷启动和 RL 都应使用 code-fence 协议：
```bash
# LCB-aligned cold-start SFT data:
# data/coderl_cold_start_sft_lcb_codefence_n93_v1

CODE_R1_PROMPT=1 CODE_R1_PROMPT_MODE=lcb_code \
REWARD_SCRIPT=/path/to/KTAscendRL/scripts/lcb_code_fence_reward.py \
MODEL_SIZE=8b CHECK_ONLY=1 bash scripts/submit_code_rl_megatron.sh
```
`lcb_code_fence_reward.py` 抽取单个 Python code block 后复用既有 SandboxFusion CodeRL reward；
格式正确但执行失败给小分，全测例通过给高分。这条线用于 CodeRL/LCB，`<think>/<answer>` 更适合
DeepResearch/Search-R1 这类需要显式交互协议的任务。

Qwen3 8B thinking 模型的 CodeR1-style 诊断不要用 4K 输出窗口判断能力。2026-05-29
的对照显示，4K run 的 `response_length/clip_ratio` 常在 `0.7-1.0`，而 16K run 的
initial validation 明显更好。16K 训练需要降低 batch/rollout，并打开 Megatron context
parallel：
```bash
MODEL_SIZE=8b MODEL_PATH=/path/to/workspace/models/Qwen3-8B MODEL_LABEL=8b-instruct \
CLUSTER_RUN=1 N_GPUS_PER_NODE=8 TRAIN_TP=2 TRAIN_CP=2 INFER_TP=2 \
CODE_R1_PROMPT=1 REWARD_SCRIPT=/path/to/KTAscendRL/scripts/code_r1_style_reward.py \
VAL_BEFORE_TRAIN=False TOTAL_TRAINING_STEPS=2 SAVE_FREQ=10 TEST_FREQ=100 \
TRAIN_BATCH_SIZE=4 PPO_MINI_BATCH_SIZE=4 ROLLOUT_N=2 \
MAX_PROMPT_LENGTH=3072 MAX_RESPONSE_LENGTH=16384 \
ROLLOUT_MAX_MODEL_LEN=20480 ROLLOUT_MAX_NUM_BATCHED_TOKENS=32768 \
ACTOR_PPO_MAX_TOKEN_LEN_PER_GPU=20480 \
bash scripts/submit_code_rl_megatron.sh
```

已验证的 smoke：task `5550` 保存了 `global_step_2`，step 1 `response_length/mean=13941`、
`clip_ratio=0.375`、峰值显存约 `38GB allocated / 41.5GB reserved`。该配置很慢
（约 6-7 分钟/step），正式训练需降低 validation 频率；LCB 对齐可以在独立 eval/serve
阶段使用 32K 输出窗口，避免和训练端 NPU 资源互抢。

如果目标是排查与 CodeR1 官方设置的偏差，不要用上面的 Qwen3 16K 诊断配置直接下结论。
CodeR1 公开 GRPO 口径是 `Qwen2.5-7B-Instruct-1M`、`code-r1-12k`、`max_response_length=4096`、
`train_batch_size=16`、`rollout.n=16`、`actor_lr=5e-7`、`kl_coef=0.001`，reward 对坏格式给负分、
格式正确但执行失败给 `0.1`、全测例通过给 `1.1`。本仓库默认 `MODEL_SIZE=8b` 是
`Qwen3-8B-Base`，训练数据来自 `PrimeIntellect/verifiable-coding-problems`，分布包含
TACO/CodeContests/APPS，不是同一个数据口径。做 CodeR1-aligned ablation 时先显式覆盖：
```bash
MODEL_SIZE=8b MODEL_PATH=/path/to/Qwen2.5-7B-Instruct-1M MODEL_LABEL=qwen25-7b-1m \
CLUSTER_RUN=1 N_GPUS_PER_NODE=8 CODE_R1_PROMPT=1 \
REWARD_SCRIPT=/path/to/KTAscendRL/scripts/code_r1_style_reward.py \
ACTOR_LR=5e-7 TRAIN_BATCH_SIZE=16 PPO_MINI_BATCH_SIZE=256 ROLLOUT_N=16 \
MAX_PROMPT_LENGTH=2048 MAX_RESPONSE_LENGTH=4096 \
ROLLOUT_MAX_MODEL_LEN=6144 ROLLOUT_MAX_NUM_BATCHED_TOKENS=8192 \
REWARD_MAX_CASES=100000 REWARD_PARALLEL=8 \
bash scripts/submit_code_rl_megatron.sh
```
`REWARD_MAX_CASES=100000` 是为了避免当前 reward 默认随机抽 20 个 case 带来的 false-positive
噪声；如果 SandboxFusion/CPU 成本过高，再降这个值，但要在实验记录里标明。

如果使用 Leon refined coder1 数据
`Leon-Leee/codegen_kodcode_lc2k_taco_merged`，先转换到独立数据目录，不要覆盖默认
`data/code_rl`：
```bash
HF_ENDPOINT=https://huggingface.co \
/path/to/workspace/miniforge3/envs/verl-megatron/bin/python \
  scripts/prepare_kodcode_coder1_dataset.py \
  --output-dir data/kodcode_coder1_refined
```
该数据集的 `reward_model.ground_truth` 使用 CodeR1/coder1 风格的 `functional` 测试，
需要配套 `scripts/kodcode_code_r1_reward.py`，不能直接使用默认 `code_rl_reward.py`。
小样本 schema smoke：
```bash
HF_ENDPOINT=https://huggingface.co \
/path/to/workspace/miniforge3/envs/verl-megatron/bin/python \
  scripts/prepare_kodcode_coder1_dataset.py --streaming \
  --train-limit 3 --test-limit 2 --output-dir /tmp/kodcode_coder1_refined_smoke

CHECK_ONLY=1 MODEL_SIZE=8b CODE_RL_DATA_DIR=/tmp/kodcode_coder1_refined_smoke \
CODE_R1_PROMPT=1 REWARD_SCRIPT=$PWD/scripts/kodcode_code_r1_reward.py \
  bash scripts/submit_code_rl_megatron.sh
```
正式训练时加：
```bash
CODE_RL_DATA_DIR=/path/to/KTAscendRL/data/kodcode_coder1_refined \
REWARD_SCRIPT=/path/to/KTAscendRL/scripts/kodcode_code_r1_reward.py
```

训练成功结束后自动用最后一个 checkpoint 跑 LCB：
```bash
MODEL_SIZE=8b CLUSTER_RUN=1 RUN_LCB_AFTER_TRAIN=1 \
LCB_SUBSETS=official_v6_20250201_20250531 LCB_SAMPLE_SIZE=20 \
bash scripts/submit_code_rl_megatron.sh
```

这个 hook 会先停止本地 Ray，再 serve `global_step_*/actor/huggingface` 中最新的 HF checkpoint，
然后复用 `scripts/submit_eval_lcb_one_ckpt.sh` 跑 EvalScope LCB。不要把 LCB 直接塞进
verl 的 `test_freq` validation；训练和 LCB serve 会抢同一批 NPU。

注意：`RUN_LCB_AFTER_TRAIN=1` 只是便利入口。8B dense checkpoint 不要沿用 30B A3B 的
默认 long serve 压力配置做正式对比；显式传入更保守的 serve 参数，例如：
```bash
MAX_MODEL_LEN=8192 MAX_NUM_SEQS=16 MAX_NUM_BATCHED_TOKENS=8192 \
GPU_MEMORY_UTILIZATION=0.80 ENABLE_AUTO_TOOL_CHOICE=0
```
否则可能在训练已经成功、checkpoint 已保存后，卡在 post-train serve 健康检查。

如果训练后 LCB 没有提升，优先固定同一批 LCB sample 扫中间 checkpoint，而不是直接加长训练：
```bash
CKPT_PATH=/path/to/KTAscendRL/checkpoints/<exp> \
CHECKPOINT_STEPS=10,20,30,40,50 \
LCB_SUBSETS=official_v6_20250201_20250531 \
LCB_SAMPLE_SIZE=20 LCB_SAMPLE_SEED=42 \
MAX_MODEL_LEN=8192 MAX_NUM_SEQS=16 MAX_NUM_BATCHED_TOKENS=8192 \
GPU_MEMORY_UTILIZATION=0.80 ENABLE_AUTO_TOOL_CHOICE=0 \
bash scripts/sweep_eval_lcb_coderl_ckpts.sh
```
该脚本会顺序 serve 每个 `global_step_*/actor/huggingface`，并复用同一个
`LCB_SAMPLE_DIR`，用于判断收益是否只出现在中间 checkpoint，或训练 reward 与 LCB
评测发生偏移。

如果 full-pass reward 训练不涨，先看 rollout 是否有可学习密度，而不是直接加长训练：
```bash
/path/to/workspace/miniforge3/envs/verl-rl-train/bin/python \
  scripts/analyze_coderl_rollout_density.py \
  --rollout-dir checkpoints/<exp>/rollout_logs \
  --output-dir outputs/coderl_density/<exp> \
  --pass-score 1.0
```

该诊断按 `(step, prompt)` 统计 all-zero、all-one 和 mixed 组。full-pass-only
原则下，只有 mixed 组能给 GRPO 类算法稳定的组内 advantage 信号；all-zero/all-one
组即使 reward 路径正常，也几乎不提供更新方向。需要构造短训诊断集时，可把密度报告回连到
原始 parquet：
```bash
/path/to/workspace/miniforge3/envs/verl-rl-train/bin/python \
  scripts/build_coderl_subset_from_density.py \
  --source-dir data/coderl_lcb_v6_sample20_seed42_evalscope_rl \
  --density-csv outputs/coderl_density/<exp>/prompt_density.csv \
  --output-dir data/coderl_lcb_v6_sample20_density8_rl \
  --min-attempts 16 --min-pass-rate 0.0 --max-pass-rate 0.99 \
  --max-rows 8 --rank-by variance --validation-copy
```

`density8` 这类数据只用于验证 optimizer/reward 链路是否能吃到 mixed full-pass 信号，
不是正式泛化配方；正式 CodeRL 数据仍应回到 Deepscaler/CodeR1/KodCode 等已验证代码
数据基和独立 LCB sweep。

从 SFT HF checkpoint 继续 30B Code RL：
```bash
MODEL_SIZE=30b_sft CLUSTER_RUN=1 bash scripts/submit_code_rl_megatron.sh
```

`MODEL_SIZE=30b_sft` 默认使用
`/sharedata/sy/code/rl/model/Qwen3-30B-A3B-Base-sft-new-full-iter_0011000-hf`
作为 `MODEL_PATH`。直接训练必须显式设置 `CLUSTER_RUN=1`，避免本机误启动。
可选值：

- `MODEL_SIZE=4b`：Qwen3-4B-Instruct-2507
- `MODEL_SIZE=8b`：Qwen3-8B-Base，当前 codeRL 主线；默认路径是
  `/path/to/workspace/models/Qwen3-8B-Base`。8B 默认开启 actor/ref 参数 offload，并把
  `ROLLOUT_GPU_MEMORY_UTILIZATION` 设为 `0.8`；如果 vLLM 初始化仍报
  `No available memory for the cache blocks`，先用 smoke 命令里的 `MAX_RESPONSE_LENGTH=4096`
  和 `ROLLOUT_MAX_MODEL_LEN=6144` 降低 KV cache 压力。
- `MODEL_SIZE=30b`：Qwen3-30B-A3B-Instruct-2507
- `MODEL_SIZE=30b_sft`：30B SFT HF checkpoint

底层 dense/MoE 后端实现位于 `scripts/internal/`，不要直接按模型尺寸调用内部脚本。
30B 多节点平台入口仍可用：
```bash
bash scripts/submit_code_rl_30b_megatron_cluster.sh
```

### Deep Research Search RL Smoke

跑通 Search-R1-like 多轮检索工具调用 + GRPO 的最小闭环：
```bash
bash scripts/submit_deepresearch_search_4b_smoke.sh
```

这条命令使用官方 Search-R1 parquet、本地 `/retrieve` 服务、`vllm + tool_agent + SearchTool`
跑 1 个 GRPO step。当前 2-NPU 容器内应使用逻辑 `ASCEND_RT_VISIBLE_DEVICES=0,1`；
不要使用物理设备号 `6,7`。

30B checkpoint 只在 8 卡训练节点/任务里跑。本机只做配置检查：
```bash
CHECK_ONLY=1 bash scripts/submit_deepresearch_search_30b_sft_smoke.sh
CHECK_ONLY=1 bash scripts/submit_deepresearch_search_30b_instruct_smoke.sh
```

提交到 8 卡节点后，在任务容器里执行：
```bash
RUN_MODE=smoke bash scripts/run_deepresearch_search_r1_30b_sft_node.sh
RUN_MODE=smoke bash scripts/run_deepresearch_search_r1_30b_instruct_node.sh
```

### Deep Research Search RL Training

正式训练入口保留为本地检索 RL runner，不在入口里自动下载数据或切换在线搜索。
运行前需要准备好本地 search tasks 和 docs：
```bash
export TASKS_JSONL=/path/to/deepresearch/tasks.jsonl
export DOCS_JSONL=/path/to/deepresearch/docs.jsonl
```

`START_RETRIEVER=1` 时脚本会用 `DOCS_JSONL` 启动本地 `/retrieve` 服务；如果已经有
Search-R1 BM25/e5 retriever 或其他本地检索服务，可设置：
```bash
export START_RETRIEVER=0
export RETRIEVAL_SERVICE_URL=http://127.0.0.1:8000/retrieve
```

先用 4B Instruct 做正式参数链路检查：
```bash
MODEL_SIZE=4b CHECK_ONLY=1 bash scripts/submit_deepresearch_search_train.sh
MODEL_SIZE=4b bash scripts/submit_deepresearch_search_train.sh
```

当前 DeepResearch 主目标用 8B，不再默认推进 30B：
```bash
MODEL_SIZE=8b CHECK_ONLY=1 bash scripts/submit_deepresearch_search_train.sh
RUN_MODE=smoke bash scripts/run_deepresearch_search_r1_8b_node.sh
RUN_MODE=train bash scripts/run_deepresearch_search_r1_8b_node.sh
```

8B 两卡全参路径需要保守显存配置；默认已设置：
```bash
TP_SIZE=2 TRAIN_BATCH_SIZE=1 PPO_MINI_BATCH_SIZE=1 ROLLOUT_N=2 \
FSDP_MODEL_DTYPE=bfloat16 \
ACTOR_PARAM_OFFLOAD=true ACTOR_OPTIMIZER_OFFLOAD=true \
ROLLOUT_UPDATE_WEIGHTS_BUCKET_MEGABYTES=4096
```

从 30B SFT checkpoint 做 8 卡正式训练时，不要在工作机直接跑 wrapper；提交到训练节点后执行：
```bash
CHECK_ONLY=1 bash scripts/submit_deepresearch_search_30b_sft_train.sh
RUN_MODE=train bash scripts/run_deepresearch_search_r1_30b_sft_node.sh
```

从 Qwen3-30B-A3B-Instruct-2507 做 8 卡正式训练：
```bash
CHECK_ONLY=1 bash scripts/submit_deepresearch_search_30b_instruct_smoke.sh
RUN_MODE=smoke bash scripts/run_deepresearch_search_r1_30b_instruct_node.sh
RUN_MODE=train bash scripts/run_deepresearch_search_r1_30b_instruct_node.sh
```

常用覆盖项：
```bash
ROLLOUT_N=4 MAX_ASSISTANT_TURNS=4 MAX_RESPONSE_LENGTH=2048 \
SAVE_FREQ=10 TEST_FREQ=10 TOTAL_EPOCHS=1 \
    RUN_MODE=train bash scripts/run_deepresearch_search_r1_30b_sft_node.sh
```

如只想用现有 3 题 smoke 数据验证正式入口的日志/提交链路，必须显式打开：
```bash
MODEL_SIZE=4b ALLOW_SMOKE_DATA=1 bash scripts/submit_deepresearch_search_train.sh
```

训练日志会自动写入 `logs/deepresearch_search_<model>_train_<timestamp>.log`，控制台默认把
step 行压成短摘要，并只透出 checkpoint/final validation/异常行，避免工具 schema 和
function-call decode 噪声刷屏；如需原始流，设置 `LOG_CONSOLE_FILTER=0`。训练结束后会默认生成
同名 `.summary.txt` 摘要，先看
step/validation/checkpoint/anomaly 汇总再回原始 log 排查：
```bash
python scripts/summarize_deepresearch_log.py logs/<train-log>.log
```

### Search-R1 Baseline

`stage2plan.md` 的第一阶段 baseline 以 Search-R1 为主。集成说明和后续升级点见
`docs/deepresearch_search_r1_baseline.md`。

下载本地 wiki-18 BM25 index：
```bash
bash scripts/download_search_r1_assets.sh
```

用 `verl` 官方 Search-R1-like 预处理脚本生成训练 parquet：
```bash
bash scripts/prepare_search_r1_official_data.sh
```

启动本地 Search-R1 retriever：
```bash
bash scripts/launch_search_r1_retriever.sh
```

对已部署的 OpenAI-compatible 模型跑固定语料 Search-R1 QA 评测：
```bash
export OPENAI_BASE_URL=http://<host>:<port>/v1
export OPENAI_API_KEY=EMPTY
export SEARCH_R1_EVAL_MODEL=<served-model-name>
export EVAL_TASK=search_r1
bash scripts/run_eval.sh
```

如果模型训练/serve 更接近 Qwen/OpenAI 原生 function tool calling，而不是 XML tag，可先用
`SEARCH_R1_PROTOCOL=openai_tools` 做协议对齐诊断；该模式会通过 `tools=[search]`
调用本地 `/retrieve`，再用同一套 Search-R1 QA gold answer 打分。

覆盖 Search-R1 test parquet 中的各个 benchmark：
```bash
export OPENAI_BASE_URL=http://<host>:<port>/v1
export OPENAI_API_KEY=EMPTY
export SEARCH_R1_EVAL_MODEL=<served-model-name>
export SEARCH_R1_LIMIT_PER_BENCHMARK=20
export EVAL_TASK=search_r1_suite
bash scripts/run_eval.sh
```

默认覆盖：

- `nq`
- `hotpotqa`
- `triviaqa`
- `popqa`
- `2wikimultihopqa`
- `musique`
- `bamboogle`

正式分数看 `official_em_score_rate`。该字段直接复用
`verl/verl/utils/reward_score/search_r1_like_qa_em.py` 的 `<answer>...</answer>` EM
口径；`contains`、`relaxed_*`、`mixed_actions`、`invalid_actions` 只用于诊断协议问题。

常用小样本 smoke：
```bash
SEARCH_R1_LIMIT=2 SEARCH_R1_MAX_TURNS=4 SEARCH_R1_MAX_TOKENS=1024 \
SEARCH_R1_CHAT_TEMPLATE_ENABLE_THINKING=false \
OUTPUT_DIR=eval_results/search_r1_smoke \
bash scripts/eval_search_r1_qa.sh
```

先用 4B 做小步数训练检查：
```bash
bash scripts/prepare_search_r1_official_data.sh
CHECK_ONLY=1 bash scripts/submit_deepresearch_search_r1_4b.sh
bash scripts/submit_deepresearch_search_4b_smoke.sh
```

8B 当前目标入口：
```bash
CHECK_ONLY=1 bash scripts/submit_deepresearch_search_r1_8b.sh
RUN_MODE=smoke bash scripts/run_deepresearch_search_r1_8b_node.sh
RUN_MODE=short bash scripts/run_deepresearch_search_r1_8b_node.sh
RUN_MODE=train bash scripts/run_deepresearch_search_r1_8b_node.sh
```

8B 远程充分训练入口（提交到多卡任务节点后执行）：
```bash
CHECK_ONLY=1 N_GPUS=8 ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 \
  bash scripts/submit_deepresearch_8b_remote_full.sh

N_GPUS=8 ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 \
  bash scripts/submit_deepresearch_8b_remote_full.sh
```

默认会放大到 `TOTAL_TRAINING_STEPS=100`、`TRAIN_BATCH_SIZE=8`、`ROLLOUT_N=8`、
`MAX_PROMPT_LENGTH=3072`、`MAX_RESPONSE_LENGTH=2048`、`MAX_TOKEN_LEN=5120`、
`MAX_ASSISTANT_TURNS=6`。如果远程资源更宽裕，可继续通过环境变量覆盖这些值。

30B SFT checkpoint 入口：
```bash
CHECK_ONLY=1 bash scripts/submit_deepresearch_search_r1_30b_sft.sh
RUN_MODE=smoke bash scripts/run_deepresearch_search_r1_30b_sft_node.sh
RUN_MODE=train bash scripts/run_deepresearch_search_r1_30b_sft_node.sh
```

Qwen3-30B-A3B-Instruct-2507 入口：
```bash
CHECK_ONLY=1 bash scripts/submit_deepresearch_search_r1_30b_instruct.sh
RUN_MODE=smoke bash scripts/run_deepresearch_search_r1_30b_instruct_node.sh
RUN_MODE=train bash scripts/run_deepresearch_search_r1_30b_instruct_node.sh
```

Smoke wrapper 默认只跑 1 个 training step、`TEST_FREQ=0`、抽样 `32/8` 条 train/val，
避免小步数检查误触发完整 Search-R1 validation；正式训练需要在线验证时再显式设置
`TEST_FREQ`。

## 文件结构
```
scripts/
├── cluster_entrypoint.sh   # 集群提交入口（环境安装 + 训练启动）
├── common.sh               # 公共变量
└── README.md               # 本文件
```
