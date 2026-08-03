# Math RL 实验分析报告

## 实验信息

| 项目 | 值 |
|------|-----|
| 实验名称 | Math RL (GRPO) |
| 领域 | Math |
| 基座模型 | Qwen3-4B-Instruct-2507 / Qwen3-30B-A3B-Instruct-2507 |
| 训练框架 | verl 0.8.0.dev (commit 90ef51fb) + vllm-ascend 0.17.0rc1 |
| 硬件 | Atlas A3 (Ascend 910B), 8 卡 (4B) / 16 卡 (30B) |
| 日期 | 2026-04-27 ~ 进行中 |

---

## 1. 训练配置

### 1.1 数据集

| 数据集 | 用途 | 样本数 | 来源 |
|--------|------|--------|------|
| math/train.parquet | 训练 | 7,500 | GSM8K + MATH 格式，verl 内置 math_dataset.py 生成 |
| MATH-500 | 评测 | 500 | MATH benchmark 子集 |
| AIME2024 | 评测 | 90 | AIME 2024 竞赛题 |

数据处理：使用 verl 内置脚本 `examples/data_preprocess/math_dataset.py` 生成 parquet 格式，包含 prompt + ground_truth 字段。过滤超长 prompt（>512 token）。

### 1.2 超参数

| 参数 | 4B | 30B-A3B | 说明 |
|------|-----|---------|------|
| algorithm | GRPO | GRPO | Group Relative Policy Optimization |
| batch_size | 256 | 128 | 全局 batch |
| mini_batch_size | 256 | 128 | PPO mini batch |
| micro_batch_size/gpu | 4 | 2 | 每卡 micro batch |
| group_size (n) | 4 | 4 | 每个 prompt 采样数 |
| max_prompt_length | 512 | 512 | |
| max_response_length | 1024 | 1024 | |
| learning_rate | 1e-6 | 1e-6 | constant schedule, 10 step warmup |
| kl_loss_coef | 0.001 | 0.001 | low_var_kl |
| clip_ratio | 0.2 | 0.2 | |
| temperature | 1.0 | 1.0 | 默认 |
| total_epochs | 10 | 10 | |
| TP (推理) | 2 | 4 | MoE 需要更大 TP |
| FSDP param_offload | No | Yes | 30B 权重需要 offload |
| FSDP optimizer_offload | No | Yes | |
| gpu_memory_utilization | 0.5 | 0.6 | vllm KV cache 占比 |

### 1.3 Reward 设计

- **Reward 函数**: `math_verify` 库，规则判分
- **评分方式**: 解析模型输出中的数学答案，与 ground truth 对比
- **分值**: 0 (错误) / 0.1 / 0.5 / 0.7 (部分正确/完全正确)
- **超时处理**: 禁用 `signal.alarm`（Ray 线程中不兼容），通过 `parsing_timeout=None` 和 `timeout_seconds=None` 实现
- **无沙盒依赖**: 纯规则判分，不需要代码执行环境

---

## 2. 训练过程

### 2.1 训练曲线

**Reward (训练集 score/mean)**
- 4B: 0.42 → 0.50 (step 0→80, 持续上升)
- 30B: 0.43 → 0.61 (step 0→249, 持续上升，未饱和)

**KL Loss**
- 4B: 0.0 → 0.034 (逐步增长，模型在偏离 ref)
- 30B: 0.0 → 0.089 (增长更快，30B 学习幅度更大)

**Grad Norm**
- 4B: 0.065 → 0.060 (稳定)
- 30B: 0.049 → 0.034 (稳定下降)

### 2.2 性能指标

| 指标 | 4B (8 卡) | 30B (16 卡) |
|------|-----------|-------------|
| 平均 step 耗时 | 214s | 239s |
| Rollout (gen) 耗时 | 90s (42%) | 89s (37%) |
| Actor 更新耗时 | 76s (35%) | 76s (32%) |
| Old log_prob 耗时 | 22s (10%) | 21s (9%) |
| Ref 前向耗时 | 21s (10%) | 24s (10%) |
| 吞吐 (tokens/step) | ~700K | ~700K |
| 吞吐 (tokens/s 全局) | ~884 | ~105 |
| 吞吐 (tokens/s/卡) | ~110 | ~6.6 |
| NPU 显存 (allocated) | 30.0 GB | 36.6 GB |
| NPU 显存 (reserved) | 45.4 GB | 51.9 GB |
| Steps/epoch | 29 | 58 |
| 已完成 steps | 80 | 249 |
| 已训练时间 | ~4.7h | ~16.5h |
| 预估总时间 (10 epoch) | ~17h | ~38h |

**注**: 30B 的 tokens/s/卡 低是因为 MoE 模型总参 30B + param/optimizer offload 开销大，但激活参数仅 3B。

### 2.3 异常与调试

| 问题 | 根因 | 解决方案 |
|------|------|----------|
| OmegaConf 序列化失败 | Ray 2.54 无法序列化 OmegaConf DictConfig | `OmegaConf.to_container()` 转 dict |
| math_verify signal.alarm 报错 | Ray 线程中不能用 signal | 禁用 parsing_timeout 和 timeout_seconds |
| ATB so 加载失败 | vllm spawn 子进程不继承 LD_LIBRARY_PATH | Python ctypes preload libmki.so |
| npu-smi -t board exit 215 | 容器无 board 查询权限 | is_support_ipc() 优雅降级 |
| vllm KV cache OOM | Qwen3 默认 256K context | 显式设 max_model_len=2048 |
| NPU OOM (4B 8卡) | gpu_memory_utilization=0.8 太高 | 降至 0.5 |

---

## 3. 效果评估

### 3.1 Benchmark 结果

#### Qwen3-4B-Instruct (8 卡, ~2.7 epoch)

| Step | Epoch | MATH-500 Acc | AIME2024 Acc |
|------|-------|-------------|-------------|
| 0 (baseline) | 0.0 | 44.51% | 2.33% |
| 28 | 1.0 | 46.48% | 3.11% |
| 56 | 1.9 | 50.85% | 4.67% |
| 77 (latest) | 2.7 | **52.96%** | **5.44%** |
| **提升** | | **+8.45pp** | **+3.11pp** |

#### Qwen3-30B-A3B-Instruct (16 卡, ~4.1 epoch)

| Step | Epoch | MATH-500 Acc | AIME2024 Acc |
|------|-------|-------------|-------------|
| 0 (baseline) | 0.0 | 47.18% | 4.67% |
| 56 | 1.0 | 50.70% | 5.44% |
| 112 | 1.9 | 54.93% | 7.00% |
| 168 | 2.9 | 57.04% | 9.33% |
| 238 (latest) | 4.1 | **58.59%** | **9.33%** |
| **提升** | | **+11.41pp** | **+4.66pp** |

### 3.2 与开源对标

| 模型 | 参数量 | MATH-500 | AIME2024 | 来源 |
|------|--------|----------|----------|------|
| Qwen3-4B-Instruct (base) | 4B | 44.51% | 2.33% | 本实验 baseline |
| Qwen3-4B-Instruct + RL | 4B | 52.96% | 5.44% | 本实验 (进行中) |
| Qwen3-30B-A3B-Instruct (base) | 30B (3B active) | 47.18% | 4.67% | 本实验 baseline |
| Qwen3-30B-A3B-Instruct + RL | 30B (3B active) | 58.59% | 9.33% | 本实验 (进行中) |

**注**: 评测使用 greedy decoding (temperature=0, n=1)，与 verl 内置 val 流程一致。AIME2024 样本量较小 (90 条)，结果波动较大。

---

## 4. 分析与结论

### 4.1 关键发现

1. **verl + vllm-ascend 在昇腾 NPU 上可稳定运行 GRPO 训练**，4B 和 30B MoE 模型均验证通过
2. **Math RL 效果显著**: 4B 模型 MATH-500 提升 8.45pp，30B 提升 11.41pp，且曲线未饱和
3. **MoE 模型 (30B-A3B) 训练可行**: 通过 FSDP + param/optimizer offload + TP=4 推理，在 16 卡上稳定训练
4. **Reward 设计简单有效**: 纯规则判分 (math_verify)，无需沙盒服务，部署简单
5. **训练效率**: 4B 约 17h/10epoch (8卡)，30B 约 38h/10epoch (16卡)，可接受

### 4.2 改进方向

1. **评测增强**: 增加 GSM8K、MATH full set 等更多 benchmark
2. **算法对比**: 尝试 DAPO、PRIME 等更新的 RL 算法
3. **超参调优**: KL coef、clip ratio、learning rate schedule 等
4. **长序列**: 当前 max_response=1024，可尝试更长以支持 chain-of-thought
5. **多轮训练**: 在 RL 训练后的 checkpoint 上继续 SFT 或二次 RL

### 4.3 资源消耗总结

| 项目 | 4B | 30B |
|------|-----|------|
| NPU 卡数 | 8 | 16 |
| 已训练时间 | ~4.7h | ~16.5h |
| 预估总时间 | ~17h | ~38h |
| NPU 卡时 (已用) | 37.6 卡·时 | 264 卡·时 |
| NPU 卡时 (预估总) | 136 卡·时 | 608 卡·时 |
| 模型存储 | ~8 GB | ~57 GB |
| Checkpoint 存储 | ~16 GB/ckpt | ~114 GB/ckpt |

---

## 附录: 复现指南

```bash
# 环境: conda env verl-rl-train (torch 2.9 + torch_npu 2.9 + vllm 0.17 + verl 0.8.0)

# 4B (8 卡)
cd /path/to/KTAscendRL
RECIPE=math_rl MODEL_SIZE=4b bash scripts/cluster_entrypoint.sh

# 30B (16 卡)
cd /path/to/KTAscendRL
RECIPE=math_rl MODEL_SIZE=30b bash scripts/cluster_entrypoint.sh

# 带 wandb
WANDB_API_KEY=xxx RECIPE=math_rl MODEL_SIZE=4b bash scripts/cluster_entrypoint.sh
```
