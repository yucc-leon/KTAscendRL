# RL 实验分析报告模板

## 实验信息

| 项目 | 值 |
|------|-----|
| 实验名称 | |
| 领域 | Code / Math / Agent |
| 基座模型 | |
| 训练框架 | verl (commit) + vllm-ascend |
| 硬件 | Atlas A3 × N 卡 |
| 日期 | |

## 1. 训练配置

### 1.1 数据集
- 训练集：名称、来源、样本数
- 验证集：名称、来源、样本数
- 数据处理：过滤条件、格式转换

### 1.2 超参数

| 参数 | 值 | 说明 |
|------|-----|------|
| algorithm | GRPO / DAPO | |
| batch_size | | |
| mini_batch_size | | |
| group_size (n) | | 每个 prompt 采样数 |
| max_prompt_length | | |
| max_response_length | | |
| learning_rate | | |
| kl_loss_coef | | |
| clip_ratio | | |
| temperature | | |
| total_epochs | | |
| TP / SP | | 推理/训练并行度 |

### 1.3 Reward 设计
- reward 函数：
- reward shaping：
- 沙盒服务：ScaleBox / SandboxFusion

## 2. 训练过程

### 2.1 训练曲线
- reward 变化趋势
- loss 变化趋势
- KL divergence

### 2.2 性能指标
- 训练吞吐 (tokens/s/卡)
- 单 step 耗时
- rollout 耗时 vs training 耗时比例
- GPU/NPU 利用率

### 2.3 异常与调试
- 遇到的问题及解决方案

## 3. 效果评估

### 3.1 Benchmark 结果

| Benchmark | 指标 | 基座模型 | 训练后 | 变化 |
|-----------|------|---------|--------|------|
| | | | | |

### 3.2 与开源对标

| 模型 | 参数量 | Benchmark | 分数 | 来源 |
|------|--------|-----------|------|------|
| GPT-4o | - | | | OpenAI |
| 本实验 | | | | |

## 4. 分析与结论

### 4.1 关键发现
-

### 4.2 改进方向
-

### 4.3 资源消耗总结
- 总训练时间：
- NPU 卡时：
- 存储占用：
