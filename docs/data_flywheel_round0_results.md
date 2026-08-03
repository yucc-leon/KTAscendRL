# 数据飞轮 Round-0 结论(2026-06-17 ~ 06-20,已暂停)

承接 `docs/data_flywheel_decontam_plan.md`。本文件记录 Part A(去污染)+ Part C(ReST-EM 最小闭环 round-0)的执行结论。**状态:暂停,等战略决策。**

---

## Part A — 去污染审计:✅ 完成,结论可靠
- 工具:`scripts/decontam_audit.py`(纯 numpy MinHash,不联网)。三层:精确 hash / MinHash Jaccard≥0.7 / (输入,输出) 测试样例指纹。
- **结论:主线 RL 池 `code_rl`(23652)对 LCB v5/v6 = 0% 污染** → **0.313 不虚高**。
- 唯一泄漏:`lcb_v13` 种子混入 5 道 abc365(v5 窗口),且传播进 `aug_sft`(~9 traces/题)。仅影响 augment-SFT 线;**v6 完全干净,v5 仅 5/279≈1.8% 潜在虚高(且只当被评模型吃过 aug_sft 才生效)**。
- 产物:`data/decontam/contamination_report.md`、`code_rl_clean.parquet`(== 原始)、`lcb_v13_clean.parquet`(剔 abc365)。
- 方法教训:单个共享测试输入是假阳性磁铁(圆周率数字串被无数题复用);标题子串匹配 atcoder 常见英文词误命中。可靠信号 = 文本近重复 + (输入,输出) 对匹配。

---

## Part C — ReST-EM 最小闭环 round-0:⚠️ 机械跑通,但**没涨分**(negative result)

### 闭环全程跑通(工程上验证)
采样(step200 对干净池采样)→ 沙箱验证 → 留正确解 → 打包 → SFT → mcore2hf → held-out pass@k。全自动,中途修了一串真问题(见下)。

### 数据资产(可复用)
- **800 条已验证正确解**(`data/flywheel/round0_full/positives_all.jsonl`,covers 462 唯一题;来源 cc393/taco288/apps119)——step200 的解、沙箱验证、conversations 格式。
- **~813 条负样本**(Part D hint/偏好可用)。
- **2957 题 pass-rate 难度图谱**(`passrate_all.jsonl`):**死难题 pass=0 占 83%(2459)**、前沿 0<pass≤0.6 占 14%(410)、易题 3%(88)。

### 关键结果(held-out 100 题)
| 模型 | pass@4/20480 | pass@2/16384 |
|---|---|---|
| 裸 Qwen3-8B-Base | **0.19** | 0.11 |
| SFT-from-base(800 条) | **0.13(退化)** | — |
| SFT-from-step200(800 条) | — | **0.11(==base)** |

**裁决:round-0 的 800 条数据没带来任何 held-out 增益。**

### 根本原因
1. **数据太少 + 新颖度低**:800 条是 step200**自己**的解 → 轻训 step200 ≈ near-no-op(train loss 仅 0.37);对裸 base 又太少 → 过拟合/遗忘(0.19→0.13)。纯 ReST-EM 自举从强模型采它自己的解,**headroom 本就有限**。
2. **评测被冗长模型截断混淆**:step200 系模型在 max_tokens 16384/20480 下截断 ~50%,与短模型(base,截断 2%)无法公平比较;要 ~30720 才干净,但极慢。**评测协议需先修。**

---

## 过程中解决的工程问题(可复用经验,已记 memory)
1. **gcc-11 ICE**(`build_simple_base_path cp/class.c:553`,triton 编译 launcher 崩)→ `CC=bisheng`(CANN clang-15)绕开,vllm-ascend issue #7782。
2. **吞吐**:eager→图模式(~2x/卡),`cudagraph_mode=FULL_DECODE_ONLY`(+30%),flat 并发池(修 GPU 欠喂),~700 tok/s/卡。长上下文 decode 退化 ~3x 是 vLLM 通病。
3. **NPU 调度**:`--gpu N` = 2N NPU;单个 8-NPU 块排不上,**4×(--gpu1 独立 job)分散调度可成**;`--replicas` 是 gang scheduling 排不上。
4. **SFT OOM**:8B 优化器需 DP≥4 → SFT 必须 `--gpu 4`(NPUS_PER_NODE=8)。
5. **权限**:pod 以 root 写 ckpt(640 不可读)→ mcore2hf 等读 ckpt 的步骤必须走 tp(root)。
6. **教训**:`tp` 状态"任务成功"会骗人(OOM 也显示成功)→ 必须用 ckpt/日志核实;别拿 warmup 峰值当稳态吞吐;没测就别下机制结论(中途 overclaim 过 TP1/沙箱/T=0.8 几次,都被实测推翻)。

---

## 下一步选项(暂停,等决策)
- **A. 大规模扩数据**:采全池(23552)+ 多轮累积 ~5-10k 验证解,前沿聚焦。~数天 NPU,自蒸馏 headroom 有限。
- **B. 强教师蒸馏(Part D)**:注入模型解不出的难题的正确解(⚠️ gemini-pro 禁用,需换便宜强模型)——这才注入**新**能力。
- **C. GRPO/RL** 替代"SFT 自己的解":直接优化 pass-rate。
- **D. 先修评测**(冗长截断混淆,统一 max_tokens / 改 pass@k 协议)——无论选哪条都该先做。

**建议:D + (C 或 B)**。纯 ReST-EM-SFT 自举在此量级/新颖度下增益有限。
