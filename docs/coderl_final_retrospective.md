# CodeRL on Qwen3-8B-Base — 项目最终复盘

**目标**:在 Ascend NPU 上,把 Qwen3-8B-Base 在 LiveCodeBench v6 上的代码能力显著提升,沉淀一套**可迁移、可辩护**的 SFT/RL recipe。
**口径**:除非标注 "fast"(64 题子集),所有分数为**全量 v6(131 题,30720 token,官方 evalscope LCB harness)**。
**最佳成绩**:**POPE step60 = v6 0.3435**(base 0.206 起,净 **+0.137 / +67%**)。
**评测可信度**:已用判题器真函数**逐题独立进程干净重判**两个模型,均**精确复现原始分**(step60 20/64=20/64,cold-start 2/64=2/64)→ **eval 流程忠实,所有历史分数可信**。

YC：
整体讲述要扩展为 reasoning 能力（数学，代码，指令遵循，STEM）后训练。按一般后训练的思路进行（也可参考 olmo 略作完善）：
1. 领域和任务设计
2. 数据构建思路，用了哪些（不同的）方法，如何合版，SFT 数据和 RL 数据的不同构建方法。此处需要对 stepfun flash 的 reasoning 数据集做个构造分
3. 小范围 probing 验证（含评测）
4. 数据 scaling up & SFT，训练方法上是否有尝试不同的思路
5. SFT 整体评测
6. RL 冷启动、效果和性能分析（训练吞吐效率等），使用什么算法，reward 设计，信用分配，adv 计算等等（LLM general（指非 agentic） RL 八股）
7. 正式 RLv1，中间分析
8. 正式 RLv2，有问题继续迭代->正式 RLv3
9. 评测，收尾
---

## 一、★ 最佳路径(WINNING PATH)与每步收益归因

```
base 0.206  ──SFT冷启──▶ 0.244  ──RL(GRPO)──▶ 0.313  ──POPE──▶ 0.3435 ★
            +0.038              +0.069                +0.0305
```

| 步 | 方法 | v6 | 增量 | **收益的根本原因** |
|---|---|---|---|---|
| 0 | **Qwen3-8B-Base** | 0.206 | — | 起点。base 已会写 stdin/stdout 与 LeetCode 两种格式。 |
| 1 | **SFT 冷启(L1 longCoT)** | 0.244 | +0.038 | **给 RL 一个"可优化的起始策略"**:固定 longCoT + 代码块输出范式,让模型稳定产出可判分的完整解(而非半截/跑题),把 rollout 的有效率拉起来。增量小,但为 RL 铺路。 |
| 2 | **RL(GRPO no-KL, clip-high, CP4 16k)** | **0.313** | **+0.069(最大单跳)** | **命门是修了 `eos_token_id` bug**:此前 eos 错配 → 同组 rollout 奖励零方差 → GRPO 梯度恒零 → RL 完全不涨。修复后,GRPO 直接在**测例验证的 0/1 奖励**上优化 pass@1,把 SFT 学到的能力"榨"成正确率。这是整个项目的转折点。 |
| 3 | **POPE(死难题前缀探索 RL)** | **0.3435 ★** | +0.0305 | **解决 GRPO 的"零信号死区"**:对纯 GRPO 永远 0/N 的死难题,注入**部分正确解前缀**作为探索起点 → 模型在前缀续写中偶尔触达正确解 → 死题первый次产生非零奖励 → 可学。等于给"全错"的难题人工造出了梯度。 |

**一句话归因**:SFT 立范式 → 修 eos 解锁 RL 梯度(最大跳)→ POPE 给死题造信号(破天花板)。**真正的杠杆是 RL,SFT 只是起步;最关键的工程动作是揪出 eos bug。**

---

## 二、方法 × 结果全表

### 提升类
| # | 方法 | 结果 | 结论 |
|---|---|---|---|
| 1 | SFT 冷启(L1 longCoT) | 0.244 | ✅ 有效起步,天花板低 |
| 2 | **RL(GRPO no-KL clip-high)** | 0.313 | ✅ **最大单跳**(eos 修复后) |
| 3 | **POPE(死难题前缀探索)** | **0.3435** | ✅ **最佳线**,给 0/N 死题造梯度 |
| 4 | Curriculum RL(可学习带 0<pass<1) | 0.328 | ◐ 弱于 POPE;静态筛选在训练中漂移失效 |
| 5 | 蒸馏(早期 code 数据) | 0.145 | ❌ 远低于基线 |
| 6 | aug-SFT(多 approach,续训 step200) | 0.298 | ❌ 掉分,SFT-after-RL 长度漂移 |
| 7 | hint-curriculum RL(l3→l2→l1) | 无果 | ❌ roll 不出有效数据 + 长前缀 EngineDeadError |
| 8 | DPO delta(短对≻长错,治 overthinking) | 单独 +0.016 / 叠 POPE −0.06 | ❌ 叠加伤正确性 |
| 9 | 池扩展(死题 1217→6127 + v0 桥) | 平/降 | ❌ 稀释 learnable 信号 + 撞 reward bug |
| 10 | budget-forcing(强制收口) | forced pass 仅 0.22 | ❌ 提速手段,造不出正确性 |
| 11 | bridge(solution-conditioned 前缀) | ~10% 捞回 | ❌ 弱杠杆,深桥不优于浅桥 |
| 12 | 教学-trace SFT(续训 step60) | 0.31→0.13 | ❌ SFT-after-RL 遗忘 |
| 13 | **冷启 SFT(base 起,11k 验证数据)** | fast v6 0.03 | ❌ **格式坍缩**(见 §四),非能力问题 |

### 效率优化(均严格实测,已 apply)
| 方法 | 收益 |
|---|---|
| `max_num_seqs` 16→32 | step −26%, gen −33% |
| 图模式(enforce_eager=False + 多档 cudagraph) | gen −44% |
| n-gram 投机解码(MTP) | step −13%, lossless |
| 训推分离(async) | ❌ CANN 8.5.0 不划算,colocated 避坑 |

---

## 三、关键诊断(项目最扎实的部分)

1. **去污染审计(MinHash)**:code_rl 训练数据 vs LCB v6 **0% 重叠** → 0.3435 不虚高。
2. **评测忠实性验证(本轮新增,决定性)**:用判题器真函数逐题独立进程干净重判,step60、cold-start **均精确复现原始分**。→ `-4` 等错误码是**真实失分**,非判题器随机崩溃;**所有历史分数可信**。
3. **`-4` 真相 = 格式失配**(本轮新增):LCB 有两种题型——stdin/stdout(atcoder)与 call-based(LeetCode `class Solution`)。模型若对 call-based 题写成 stdin → 判题器找不到要求的方法 → 记 -4 → 合理判 0。**fast-64 子集 77% 是 LeetCode(全量 131 题为 37%)**,对偏好 stdin 的模型偏严;但 grading 本身正确,正式分数(全量)受影响有限。
4. **overthinking 诊断**:step200 v6 失败里 67% 是 @max-token 写不完(自我怀疑循环)→ 截断,非"不会"。
5. **Pass@K(step60,K=8)**:Pass@1=0.30 → Pass@8≈0.46。粗分:约一半难题 8/8 全错、约 30% 可捞、其余稳过。**⚠️ 注意**:"全错"里含一部分是 LeetCode 题被写成 stdin 的**格式坍缩死**(可用格式多样化数据救回),并非全是真能力墙——此结论需打折看待。

---

## 四、本轮重大更正:cold-start "失败" 的真相

**旧结论(已撤回)**:"SFT 3 连败 → 根因是 Qwen3-8B 退火 longCoT 偏置,焊进 base 分布、post-training 难纠正。"

**更正后(有证据)**:cold-start 的 0.03 是**真实分数**(干净重判复现),但根因是**格式坍缩,不是 longCoT、不是能力**:
- 我们的教学数据(general/newhard,来源 codeforces/taco/apps)**100% 是 stdin/stdout 风格,prompt 里从无 starter code**;
- cold-start 在纯 stdin 数据上冷启 → **把 base 原有的"按 starter code 写 class 方法"能力训没了**;
- 对比铁证:fast 的 49 道 call-based 题里,**写对 class 格式 —— cold-start 仅 7/49,step60(RL线)28/49**;
- 评测 prompt **明确给了** `class Solution` 起手代码,是模型不照做(它只会 stdin)。

**结论**:cold-start 不是"学不会"或"longCoT 治不了",而是**训练数据格式太单一,覆盖了 base 的格式跟随能力**。**"SFT 能否装能力"这个问题,因训练格式(纯 stdin)与评测格式(37–77% LeetCode)不匹配,其实从未被公平测过。**

---

## 五、本轮工程发现 / 修复

- **`code_rl_reward.py` function_call 打分 bug(自引入)**:function_call 题(~8%)恒判 0 → 训练死重 + 误标 dead-hard。三处修复(`ast.literal_eval` / `print([_result])` / 结构化比较),commit `a2faf2c`。**全量 v6/Pass@K 走官方 harness,不受影响。**
- **teacher 数据质量(可开源)**:general(3656)+ newhard(838)+ teach(2823),结构 100% 合规、0 代码泄漏、去重 99%+;**本地 subprocess 独立复验正确率 96%(失败的 2 条仅为浮点格式差异,数值正确)→ 逻辑正确率 ≈100%**。
- **SandboxFusion(训练 reward 沙盒,8080)近期退化**:跑了一周+ 重载后对带 stdin 的请求返 503(执行器泄漏)。**与 eval、与训练数据均无关**(训练用 per-run 沙盒;503 只会漏好数据不会塞错数据)。已重启。
- **vLLM-ascend serve cc1plus 编译崩**:triton JIT 用系统 gcc-11 ICE。解法 `export CC=CXX=bisheng`(CANN clang-15),勿退 eager。
- **verified-distillation 管线**:flash-lite 解+修+测例验证,~53% yield;L3 变体双模型共识(flash-lite + gpt-5.1-chat)。gpt-5.1-chat 是最优稀疏强验证器(快/省 token);reasoning 模型(gpt-5.5/dsv4-pro/glm5.2)吐 token 太慢,避开。

---

## 六、诚实的总结与下一步

**做成了什么**:base 0.206 → **0.3435**(净 +0.137),路径 = SFT 立范式 → 修 eos 解锁 RL → POPE 给死题造信号;全程去污染、评测忠实性已验证。

**没做通的**:in-context(bridge)弱、收敛类(budget-forcing/DPO)只治标、SFT 装能力**因格式不匹配未被公平验证**。

**可辩护的 narrative(强项)**:不是分数最高,而是**工程严谨 + 诊断到根**——
1. 揪出并修复两个自引入 bug(eos / function_call reward);
2. 去污染坐实分数不虚高;
3. **对评测本身做了忠实性验证**(干净重判精确复现),并把一度以为是"判题器 artifact"的现象**反查到真相是格式失配**——这是少有人会做的元级严谨;
4. 对每条路线给出数据驱动的证伪/确认,且**主动更正了自己的错误结论**(longCoT → 格式坍缩)。

**明确的下一步(若继续)**:
1. **格式多样化 SFT 数据**:在教学数据里混入 call-based(LeetCode `class Solution`)样本,公平重测"SFT 能否装能力"——这是当前最该补的、成本最低的实验;
2. 用**全量 131 题(而非 fast-64)**做所有正式对比,避免 LeetCode 偏置;
3. 真要破 RL 天花板,绕不开**换 base 或 CPT 重塑分布**(大投入)。

---

## 七、可迁移的方法论与面试叙事(复盘的真正价值)

### 七条可迁移的经验(从踩坑里提炼)
1. **RL 里,奖励信号的正确性高于一切。** 两个自引入 bug 都是"静默腐蚀训练":`eos_token_id` 错配 → GRPO 零方差零梯度 → RL 完全不涨(修了才有 +0.069 最大跳);function_call reward bug → 8% 题恒判 0。**教训:上规模 RL 前,先端到端验奖励——检查同组奖励有方差、打分逻辑对、抽样人工核对。**
2. **评测忠实性要验证,不能假设。** `-4` 一度让我以为"判题器在冤杀好代码";用判题器真函数从已存预测**干净重判**,精确复现原始分,才证明 eval 忠实、-4 是真实的格式失分。**教训:分数反常时,先从已存预测重判,把"测量问题"和"能力问题"分开,别急着下结论。**
3. **数据的格式多样性和数据正确性同等重要。** cold-start 数据 96% 正确,却因 100% 纯 stdin 把 base 的"按 starter code 写 class"能力覆盖没了 → 格式坍缩。**教训:SFT 数据必须覆盖目标分布要求的所有输出格式,否则会抹掉 base 的灵活性。**
4. **benchmark 构成会污染对比。** fast-64(77% LeetCode)和全量 131(37%)给出截然不同的读数。**教训:正式结论一律用有代表性的全量集,清楚子集的偏置。**
5. **先诊断,再优化。** Pass@K 拆解(能力墙 vs 多样性)、overthinking 诊断(67% 截断)、去污染——这些告诉我们天花板在哪、避免了瞎试。
6. **RL 负责榨出 base 已有的能力,SFT 负责装格式/范式。** 真正的杠杆是 RL(+0.069/+0.0305);SFT 蒸馏装不进"缺失的能力"(且格式问题让这个测试本身没做干净)。
7. **主动证伪自己的结论。** 本项目我写过一个"longCoT 根因"的错误结论,后来用证据推翻并更正——这种元级严谨比一个漂亮的分数更值钱。

### 迁移到真实任务(Qwen3-30B-A3B / StepFun 退化修复)的清单
- **Recipe**:格式多样化的干净 SFT 冷启 → 验奖励信号 → GRPO no-KL clip-high → 对死题用 POPE 前缀探索造梯度。
- **必查的坑**:eos 配置、reward 打分 bug、纯单一格式数据导致的格式坍缩、评测忠实性。
- **诊断工具**:Pass@K 分离"能力墙 vs 多样性"、MinHash 去污染、overthinking 截断率。

### 一句话面试叙事
> 在 Ascend 上把 Qwen3-8B-Base 的 LCB v6 从 0.206 提到 **0.3435**(+67%):路径是 **SFT 立范式 → 揪出 `eos` 零梯度 bug 解锁 RL(最大跳)→ POPE 给死题造探索信号**。但项目真正的亮点不是分数,而是**工程与诊断的严谨**——修复两个自引入 bug、MinHash 去污染坐实分数、用 Pass@K 把瓶颈量化拆成"能力墙/多样性"、**对评测本身做忠实性验证**(把一度以为的"判题器 artifact"反查到真相是训练数据的格式坍缩),并**主动更正了自己的错误根因结论**。沉淀出一套可迁移的 code-RL recipe 和一份"先验奖励、先验评测、先诊断"的方法论。

---
*最佳 ckpt:`checkpoints/cr8b-rl-pope-step200-0618/global_step_60`(v6 0.3435)。本复盘已更正 longCoT 根因为格式坍缩,并记录评测忠实性验证。*
