> ⚠️ **本文档部分结论已被取代。** §五"根因定性(longCoT 偏置)"是**错误的、已撤回**——cold-start 失败的真因是**格式坍缩**(纯 stdin 训练数据),且评测流程经验证忠实。**请以 `docs/coderl_final_retrospective.md` 为准。** 本文其余事实(爬坡曲线/方法表/reward bug/Pass@K/效率优化)仍有效。

# CodeRL on Qwen3-8B-Base — 方法与结果总结

**目标**:把 Qwen3-8B-Base 在 LiveCodeBench v6 上的能力显著提升,沉淀一套可迁移、可辩护的 recipe。
**口径**:除非标注 "fast"(64 题子集),所有 v6 分数为**全量 v6(~131 题,30720 token,官方 evalscope LCB harness)**。
**最终最佳**:**POPE step60 = v6 0.3435**(从 base 0.206 起,净 +0.137)。

---

## 一、能力爬坡曲线(全量 v6,可信)

| 阶段 | 方法 | v6 | 增量 | 备注 |
|---|---|---|---|---|
| base | Qwen3-8B-Base | 0.206 | — | 起点 |
| SFT 冷启 | L1 longCoT 冷启动 SFT | 0.244 | +0.038 | code+math longCoT |
| RL | GRPO no-KL, CP4 16k, clip-high | **0.313** | **+0.069** | **最大单跳**;命门=修 `eos_token_id` bug(不修 RL 不涨) |
| POPE | prefix-exploration RL(难题前缀注入) | **0.3435** | +0.0305 | **当前最佳,破天花板** |

**关键转折点**:RL 阶段的 `eos_token_id` bug(GRPO 因 eos 错配零方差→零梯度)。修复后 RL 才真正起效,是整个项目的最大跳变。

---

## 二、方法 × 结果全表(试过的所有路线)

### 提升类(攻能力/难题)
| # | 方法 | 结果 | 结论 |
|---|---|---|---|
| 1 | **SFT 冷启(L1 longCoT)** | 0.244 | 有效的起步,但天花板低 |
| 2 | **RL(GRPO no-KL clip-high)** | 0.313 | ✅ 最大跳变(eos 修复后) |
| 3 | **POPE(死难题前缀探索 RL)** | **0.3435** | ✅ **最强线**,给 0/N 死题训练信号 |
| 4 | **Curriculum RL(可学习带 0<pass<1)** | 0.3282 | 弱于 POPE;静态筛选训练中漂移失效 |
| 5 | **蒸馏(code 专用数据)** | 0.145 | ❌ 远低于基线 |
| 6 | **aug-SFT(多approach,续训 step200)** | 0.298 | ❌ 掉分;**SFT-after-RL 长度漂移**(18k token、不越准) |
| 7 | **hint-curriculum RL(l3→l2→l1)** | 无果 | ❌ roll 不出有效数据 + L3 长前缀 EngineDeadError |
| 8 | **DPO delta-learning(短对≻长错,治 overthinking)** | 单独 +0.016 / 叠 POPE −0.06 | ❌ 叠加伤正确性 |
| 9 | **池扩展(POPE 1217→6127 死题+v0桥)** | 平/降(fast v6 ~0.26) | ❌ 稀释了 learnable 信号(59%→12%)+ 撞 reward bug |
| 10 | **budget-forcing(s1 式强制收口)** | 触发 55%,forced pass 仅 0.22 | ❌ 提速手段;**造不出正确性**(overthinking=搜索失败,逼写码=瞎猜) |
| 11 | **bridge(solution-conditioned,in-context 前缀)** | v0≈v1≈10% 捞回(干净重测) | ❌ 弱杠杆,深桥不优于浅桥 |
| 12 | **教学-trace SFT(verified distill,续训 step60)** | v6 0.31→**0.13** | ❌ **SFT-after-RL 遗忘**,大幅退化 |
| 13 | **冷启 SFT(base 起,11k 验证教学数据,ILP 配置)** | **fast v6 0.03**(2/64) | ❌ **SFT 线最干净的终判**:base 起、测例验证数据、纯格式、ILP 上权/混合全上,仍产出"似是而非"的错码(抽取确认 61/64 有代码,逻辑错),反低于 base。SFT 蒸馏路线 **3 连败** |

### 效率优化(都严格实测,已 apply)
| 方法 | 收益 | 状态 |
|---|---|---|
| `max_num_seqs` 16→32 | step −26%, gen −33% | ✅ apply |
| 图模式(enforce_eager=False + 多档 cudagraph) | gen −44% | ✅ apply(单轮 16k 适用) |
| n-gram 投机解码(MTP) | step −13%, lossless | ✅ apply |
| 训推分离(async 4训4推) | CANN 8.5.0 不划算(AIV 回归+async 开图崩) | ❌ 等 8.5.1;colocated 避坑 |

---

## 三、关键诊断(项目最扎实的部分)

1. **去污染审计(MinHash)**:code_rl 训练数据 vs LCB v6 **0% 重叠** → 0.3435 不虚高,可信。
2. **overthinking 诊断**:step200 v6 fail 里 **67% 是 @max-token 写不完**(自我怀疑循环,从不进代码阶段),非"不会"。理论上界(救回截断)≈0.77。
3. **Pass@K 判生死(step60,K=8 高温,官方 harness)**:Pass@1=0.30 → **Pass@8=0.458**。按题拆 131 道:
   - **54% 死题(8/8 全错)= 真能力墙**;
   - **30% 可捞(能解但抽不中)= 多样性/收敛,RL 可榨(+0.156 头寸)**;
   - 16% 稳过。
   → 纯 RL 的理论上限 ≈ Pass@8 = 0.458;再往上(54%)绕不开换 base 或装能力。
4. **数据覆盖**:RL/passrate 历史只触及 code_rl 的 ~13%(35808 次 rollout 只覆盖 2196 唯一题——小池反复刷);识别过的难题 ~2600(代表性 OK:跨源、src_idx 均匀),但 ~1.7 万难题在未测的 87% 里(盲区)。

---

## 四、本轮(收口前)的工程发现 / 修复

- **`code_rl_reward.py` function_call 打分 bug(我们引入的)**:function_call 题(~8% code_rl)恒判 0(就算答对)→ 训练死重 + 被误标 dead-hard。三处修复(`ast.literal_eval` / `print([_result])` / 结构化比较),commit `a2faf2c`。**Pass@K/全量 v6 走官方 harness,不受此 bug 影响,核心结论不塌。**
- **vLLM-ascend serve cc1plus 编译崩**:triton JIT 用系统 gcc-11 ICE 段错。**解法:`export CC=CXX=bisheng`(CANN clang-15)** → 图模式正常,别退 eager。
- **verified-distillation 管线**:flash-lite 解+修 + 测例验证,53% yield(干净教学 trace);L3 变体用**双模型共识**(flash-lite + gpt-5.1-chat,去相关)45-68% 通过。模型基准:gpt-5.1-chat 是最优"稀疏强验证器"(快/省 token/并发好);reasoning 模型(gpt-5.5/deepseek-v4-pro/glm-5.2)吐 4000 token 太慢,避开。

---

## 五、诚实的结论

- **最佳成绩 = POPE step60 = 0.3435**(全量 v6,去污染验证,可信)。从 base 0.206 净 +0.137。
- **天花板的本质(Pass@K 实证)**:v6 难题约一半(54%)是该 base 的**真能力墙**(高温 8 次也解不出),一半(30%)是多样性/收敛问题(理论上 RL 可推到 ~0.458)。
- **治"难题学不会"的尝试全部证伪**:
  - in-context 类(bridge/前缀)= 弱(装不了缺失回路);
  - 收敛类(budget-forcing/DPO)= 治标,造不出正确性;
  - **SFT 装回路(核心假设)3 连败干净证伪**——蒸馏 0.145 → 续训遗忘 0.31→0.13 → **冷启 base(把所有教训都上了)fast v6 0.03**,反低于 base。代码能被正确抽取(61/64),但逻辑错——模型学到了 teacher 的**推理风格**,没学到正确求解(style over substance)。

### 根因定性(narrative 落点)
**Qwen3-8B-Base 的系统性属性:退火阶段 longCoT 占比过高 → 模型有强烈的"长输出 / 过度推理"倾向,且该倾向 SFT/RL 都难纠正。** 三条独立证据互相印证:
1. **overthinking 诊断**:step200 v6 失败里 **67% 是 @max-token 写不完**(自我怀疑循环,停不下来)——不是不会,是收不了口;
2. **Pass@K**:54% 难题高温 8 次全错 = 真能力墙,与"长推理也搜不出正确解"一致;
3. **SFT 3 连败**:无论冷启/续训,SFT 都无法把这个偏置改回"短而准"——退火已把它焊进 base 分布。
→ 这解释了为何**收敛类手段(budget-forcing/DPO)只能治标**、**SFT 装不进能力**:瓶颈在 base 的预训练分布,不在 post-training 方法。绕开它只剩**换 base** 或 **CPT 重塑分布**(超出本项目范围)。

**可辩护的 narrative(强项)**:不是分数最高,而是**诊断严谨、根因收敛**——Pass@K 把瓶颈量化拆成"能力墙 54% / 多样性 30%"、揪出并修复自引入的 reward bug、去污染坐实、对每条路线给出数据驱动的证伪/确认,最终三条独立证据收敛到同一个 base 级根因(退火 longCoT 偏置)。比一个虚高的分数更有说服力,也给出了"换 base / CPT"的明确下一步。

---
*生成于收口节点。最佳 ckpt:`checkpoints/cr8b-rl-pope-step200-0618/global_step_60`(v6 0.3435)。SFT 线 3 连败,根因定性为 Qwen3-8B 退火 longCoT 偏置。*
