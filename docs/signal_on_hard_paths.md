# 给硬题制造训练信号:调研 + 多路径菜单(2026-06-18)

## 根问题
硬题 0/N → GRPO 组内零方差 → 零 advantage → **零梯度 = 没有训练信号**。这是 hard@v6~3% 天花板的根。
长度截断只是"某些 rollout 失败"的一个特例(治标),不是根。

## 贯穿所有 SOTA 的原理(调研结论)
用**特权信息塑造 on-policy 探索,而不是当训练目标**;同时**死守 entropy 不塌**。
把外部解当 target 硬学(SFT warmstart / 朴素 off-policy)→ **entropy collapse → 后续 RL 连简单题都学不动**。
这解释了 R1(SFT-after-RL)为什么掉分。来源:
- CMU POPE「How to Explore to Scale RL on Hard Problems」(2025-11) — 解前缀塑造探索,hard pass@8 +13%;
  明确 reject:entropy bonus(爆)、generous clip(不稳)、easy→hard 迁移(ray interference)、warmstart SFT(entropy 塌)。
- LUFFY「On-Policy RL Meets Off-Policy Experts」(2508.11408) — off-policy teacher 轨迹 + **正则化 IS**,混合策略 GRPO。
- Delta Learning Hypothesis(2507.06187)、MEML-GRPO、EvoCoT、ReST/expert iteration、on-policy distillation 综述(2604.00626)。

## 多路径菜单(按 证据×可落地×可干净评估×快;不押单一)
- **P1(主攻)POPE 式解前缀探索 = R3 强化版**:给硬题注入**部分正确推理前缀**(prompt 内、不对引导 token 算梯度),
  把模型传送到接近成功的状态 → on-policy 拿到信号;**混合 guided+unguided 同题**(学会"缝合"回原题);**前缀长度退火**。
  on-policy、不塌 entropy、我们 hint 课程基建直接能改。
  *前缀来源(便宜):code_rl 自带 `solutions` 参考正解(免费、正确)→ flash-lite 过一遍articulate成干净
  first-person 推理(不splice生码),`scripts/gen_pope_prefixes.py`,小样本 3/3 质量好。*
- **P2(便宜对冲)MEML 式多样系统提示**:硬题用多个"专家人设"system prompt → rollout 更多样 → 撞对概率高 → 有信号。近乎免费、on-policy、不塌 entropy。
- **P3(强但有风险)LUFFY off-policy 注入**:正样本进 GRPO 组,**必须正则化 IS**(裸 clip 会塌)。降为对冲,做对再上。
- **P4(长期引擎)expert iteration / ReST 自举**(数据飞轮,新 session,`docs/data_flywheel_decontam_plan.md`)。

## 所有路径都要盯的指标:entropy
多篇把 entropy collapse 当头号失败模式。每个 run 都监控 actor/entropy;塌了=在"硬学 target",方向错。
这也是 P3 效果好坏的客观抓手(配合 held-out 硬题 pass-rate 双指标)。

## 评估设计(治"效果不好评估")
1. **held-out 硬题分裂**:死硬题分 inject-train / held-out 两半,只看 held-out 半 pass-rate 起没起(=可迁移,非记答案)。
2. **免 eval pod 的快信号**:读训练 rollout 日志里两半的 pass-rate 轨迹(0→>0?)。
3. **A/B 对照**:开/不开 该机制,比 held-out 硬题轨迹 + entropy。最后才跑 v5/v6。

## 教师成本纪律(2026-06-18)
**不用 gemini-3.1-pro**(性价比低)。需要教师用 flash-lite,且优先用**免费的参考解**(code_rl `solutions`)。
flash-lite 不能解硬题,但能"解释已给的正确解"——POPE 前缀正好是这种活。

## 实验提效(2026-06-18,已落地)
- **T1 快迭代 eval**:固定分层子集 `data/evalscope_lcb_fast/`(v5/v6 各 64 题:30 hard/20 med/14 easy,
  确定性、跨模型一致)+ 16k tokens。用 `FAST=1 CKPT_HF=... MODEL_NAME=... bash scripts/_eval_rl_ckpt.sh`
  → ~35min 选点,替代满集 v5+v6(410 题 ~数小时)。**仅供候选间相对比较/选点**;⚠️ 因子集+16k 与历史
  满集(0.244/0.313,30720)不可直接比——headline 仍跑满集(不设 FAST)。
- **T2 训练内 val 当选点信号**:RL 启动把 held-out 题放进 validation(POPE 已这么做:164 死硬题),
  靠 TEST_FREQ 在训练日志出 pass-rate → 迭代期基本不用单独起 eval pod。新 RL 线沿用此约定。
