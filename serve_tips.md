## 框架选择（2026-03-18）

硬件：8× Ascend 910 64GB HBM，CANN 8.5.0。

- Dense 模型（4B/8B）：选 SGLang，全场景领先 vLLM 9-29%
- MoE 模型（30B-A3B）：看请求长度分布
  - 长 input 为主（6K+）→ vLLM 更快（SGLang 慢 18-23%）
  - 混合短请求为主（ShareGPT 分布）→ SGLang 更快（快 19%）
- 部署方式：N×独立 server + 负载均衡，不用内置 --data-parallel-size（效率仅 87%）

---

## 性能数据

### 单卡对比总表（dp=1, output tok/s）

模型 | 数据集 | vLLM | SGLang | 差距
---|---|---|---|---
4B (tp=1) | random 6K+1K | 1,039 | 1,129 | SGLang +9%
4B (tp=1) | ShareGPT | 776 | 906 | SGLang +17%
4B (tp=1) | random 20K+8K | 291 | 334 | SGLang +15%
8B (tp=1) | random 6K+1K | 783 | 855 | SGLang +9%
8B (tp=1) | ShareGPT | 549 | 708 | SGLang +29%
8B (tp=1) | random 20K+8K | 249 | 292 | SGLang +17%
30B-A3B (tp=2) | random 6K+1K | 1,239 | 954 | vLLM +23%
30B-A3B (tp=2) | ShareGPT | 574 | 683 | SGLang +19%
30B-A3B (tp=2) | random 20K+8K | 389 | 319 | vLLM +18%

Dense 模型 SGLang 全场景领先。MoE 30B 在长 input random 下 vLLM 领先，ShareGPT 下 SGLang 反超。
长 context（20K+8K）下 MoE 差距从 23% 缩小到 18%，因为 output 更长时 decode 占比增大，MoE 通信开销相对减小。

### 多卡总吞吐（独立进程 DP，random 6K+1K）

模型 | vLLM 总吞吐 | SGLang 总吞吐 | SGLang/vLLM | SGLang DP 效率
---|---|---|---|---
4B (8×server) | 8,312 | 9,000 | 1.08x | 99.7%
8B (8×server) | 6,264 | 6,821 | 1.09x | 99.7%
30B-A3B (4×server, tp=2) | 4,956 | 3,833 | 0.77x | 100.3%

### SGLang 内置 DP vs 独立进程

模型 | dp=1 基线 | 内置 DP (效率) | 独立进程 (效率)
---|---|---|---
4B | 1,129 | 7,839 (87%) | 9,000 (99.7%)
8B | 855 | 5,960 (87%) | 6,821 (99.7%)
30B-A3B | 954 | 4,148 (dp=4, 109%*) | 3,833 (100.3%)

内置 DP 效率 ~87%，独立进程 ~100%。已提 issue。
*30B 内置 dp=4 超过基线，可能与 MoE routing 在多 worker 下更均匀有关。

### MoE 优化尝试（Qwen3-30B-A3B, random 6K+1K）

配置 | tok/s | vs 基线
---|---|---
tp=2 无 DeepEP | 954 | —
tp=2 + DeepEP 参数 | 951 | 无变化
tp=4 + DeepEP | 1,081 | +14%（总吞吐 -43%）
tp=2 + sampling ascend + overlap | 969 | 噪声
tp=2 + ascend_fuseep | 失败 | bf16 不支持

> `ascend_fuseep` 报错 `NpuFuseEPMoE` 缺 `w13_weight_scale`，只支持量化模型。

### vLLM max-num-seqs 扫描（4B 单卡）

mns | random tok/s | ShareGPT tok/s
---|---|---
64 | 922 | 730
128 | 1,039 | 776
256 | 1,033 | 756
512 | 1,029 | 756

mns=128 后饱和，对比使用 mns=128 是公平的。

---

## SGLang 配置

### 环境变量（必须）

source /usr/local/Ascend/cann-8.5.0/bin/setenv.bash
export PYTHONPATH="/path/to/workspace/envs/sglang_src/python:$PYTHONPATH"
export TOKENIZERS_PARALLELISM=false
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export STREAMS_PER_DEVICE=32
export HCCL_BUFFSIZE=1536
export HCCL_OP_EXPANSION_MODE=AIV

### Server 参数

短 context（≤8K）：
--max-running-requests 256 --cuda-graph-max-bs 64
--mem-fraction-static 0.88 --chunked-prefill-size 8192
--context-length 8192

长 context（20K+8K）：
--max-running-requests 64 --cuda-graph-max-bs 16
--mem-fraction-static 0.90 --chunked-prefill-size 8192
--context-length 32768

通用：
--device npu --dtype auto --attention-backend ascend --trust-remote-code

Dense tp=1，MoE 30B tp=2。`--attention-backend ascend` 必须显式指定。

---

## vLLM 配置

参数 | 短 context | 长 context | 说明
---|---|---|---
max-num-seqs | 128 | 64 | 长 context 降低避免 OOM
max-num-batched-tokens | 8192 | 32768 | 匹配 context length
max-model-len | 8192 | 32768 | 匹配 context length
gpu-memory-utilization | 0.90 | 0.92 | 长 context 略调高
tp | 1 (Dense) / 2 (MoE) |  | 同左
