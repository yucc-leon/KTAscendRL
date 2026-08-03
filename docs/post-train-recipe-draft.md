# Reasoning 后训练 Recipe — 面试叙事(CC 草稿,供对照)

> 本文件是助手汇总的成稿草稿,不覆盖你的 `post-train-recipe.md`。
> 标注:✅成稿 / ◐部分 / 【待补】。事实口径已按"完整且技术正确,不逐条对账"处理。
> **平台(Ascend/CANN)仅作背景;本总结求一般性方法论,不以平台细节为重点。**

---

## 📌 简历定稿(post-train 这一趴)

**推理能力后训练配方(2024.11–2025.12)**:基于 Qwen2.5/3-7B/8B base 构建可迁移 SFT→RL 配方,主攻代码/数学、扩展指令遵循/STEM;多专家数据蒸馏回基座合版;迁移自研模型 benchmark 相对提升 **11~27pp**。
- **代码**(base 起,大幅重塑+探索):验证拒采冷启 → GRPO(**no-KL / clip-high**)→ **前缀引导采样**攻死题;0/1 测例 reward;**LCB v6 0.206→0.3435(+67%)**。
- **数学**(官方 instruct 起,稳态微调):GRPO(**留 low-var KL、partial-credit reward、无 POPE**);在官方 instruct 上再 RL,**MATH-500 超其基线 +8~11pp**。

> **调优主线(口头强调)**:同一 GRPO 主干**按起点反向调参**——base 放开探索(no-KL/clip-high/POPE/0-1),instruct 稳态微调(留 KL/partial-credit/无 POPE)。"调优随任务和基座变,不是一套参数包打天下"=可迁移的真义。
> **防追问备忘**:①"超过 instruct"落在**数学**(在官方 instruct 上再 RL 超其基线);**code 对 thinking(Qwen3-8B-Thinking=LCB 55.12)不占优,只用裸 +67% delta,不碰 instruct 对比**。② 自研基座 +11~27pp:备好"相对提升 + proprietary 保密框架 + 至少一个 benchmark 的 base→after 与 eval 方法"。③ "RFT"=验证拒采 teacher 蒸馏(off-policy)。④ "课程"=pass-rate learnable 带 + 难度前沿滚动。⑤ "多专家合版"备好具象走法(哪几个专家、怎么蒸回、怎么验不冲突)。

---

## 背景与职责 ✅

我负责公司**自研模型**的 **reasoning 后训练**。在 ready 之前,需要**先在开源 base 上研发后训练配方**:
我们以 **code/math 为主攻域**打磨 **SFT→RL 主干方法论**(数据构建、冷启、算法、reward 与信用分配、评测忠实性、效率),再向**指令遵循/STEM** 两个重要任务扩展。目标是沉淀一套**可迁移、可辩护**的 recipe，可迁移到新基座的后训练。

- 迭代基座:开源 **Qwen3-8B**(code 主干)、**Qwen3-4B / 30B-A3B**(math,跨规模)、**Qwen2.5-7B-base**(格式坍缩 2×2 的跨基座对照)。
- 范围:**可验证奖励**域，**agentic 另有专项**；架构归预训练团队，我聚焦后训练。
- 🛡️ 被追问自研基座架构:"架构由预训练团队负责,我从后训练侧关注规模/稀疏/上下文长度对训练的影响。"

---

## §0 核心心智模型(脊柱) ✅

整套 recipe 建立在两个判断上:

**① 可验证性 = 双用引擎**:同一个 verifier(code 测例 / math 答案匹配 / IF 约束),**SFT 阶段做拒绝采样产数据,RL 阶段做 reward**。选可验证域不是为了好评测,是因为它同时喂饱了数据构造和奖励两端。(verifier 本身的可靠性边界——code vs 非代码——在 §2.1 展开。)

**② 能力提升 = 信号来源问题(三层框架)**:post-train 能不能"装进新能力",取决于**信号从哪来**——**外部信号(比模型强的 teacher / 可靠的 verifier)才能抬升;纯内部信号(模型自己)只能重排已有,且在能力阈值以下直接失效。**

| 层 | 方法 | 信号源 | 作用 | 边界 |
|---|---|---|---|---|
| **抬升(装原子)** | 强 teacher 蒸馏、RLVR(可靠 verifier) | **外部** | 装进模型本没有的能力 | teacher/verifier 天花板 |
| **磨亮(组合/榨取)** | RL on own rollouts、POPE | 外部 verifier + 自采样 | 已有能力榨成正确率 | base 分布可达范围(Yue et al., NeurIPS'25:RLVR 升 pass@1 但大 k 不扩边界) |
| **死区(失效)** | 纯 self-distill、on-policy RFT、self-evolve | **纯内部** | —— | **pass@k=0 就无信号,能力阈值以下全废** |

**三个防守 nuance**:
- **"self 无用" 精确成 "self 无外部 ground-truth 才无用"**:AlphaZero 自博弈能 self-improve,是因为**环境规则=外部 verifier**,不是纯 self。分界是"**有无外部 ground-truth 注入**"。
- **能力阈值 = pass@k>0**:模型得偶尔做对,self/RL 才有信号可放大;全错=零信号=死。**这正是 POPE 的存在理由**(前缀把 0 拉到偶尔非零、跨过阈值)——本项目即这条原理的活证据。
- **强 teacher 要"在目标技能上强"**(逐域天花板),且蒸馏会连 bias 一起搬。

> **推论(主干)**:先用**外部信号**(强 teacher 验证拒采 SFT)立住"原子+范式",再用 RL 在可靠 verifier 上组合/激发;**避开纯 self 方法**(它们只磨亮已达标的、抬不起没达标的,恰在最需要处失效)。
> **"可迁移"的真义**:配方由**外部信号驱动、与具体模型解耦**——绑模型的是 self-distill/self-evolve,我们恰恰避开了。

**③ 一个前提(原则,非结果)**:SFT 要装好原子,数据必须**覆盖目标分布要求的所有输出协议**——否则窄数据会覆盖 base 已有能力;base 越"干净"受损越轻。这是设计原则,**实证案例(格式坍缩 + 2×2 基座对照)见 §2.2**。

---

## §1 资源 · 目标 · 边界 ✅

**资源**:算力受限(单作业 8–16 卡)→ "先小范围 probing 再 scale"(一般性约束)。栈:SFT=MindSpeed-LLM/ms-swift,RL=verl+vllm。**平台 = Ascend NPU(非 CUDA);平台相关 infra 仅作背景,不是本总结重点。**

**目标**:可迁移、可辩护的 SFT→RL reasoning recipe；不追单点最高分,追根因清楚、每条路线可证伪。

**边界预设**:

| 边界 | 决策 | 为什么 |
|---|---|---|
| 只做可验证域 | code/math/IF/STEM | verifier 双用,避开 reward model 成本/hacking |
| 先 code 后扩展 | code 打主干 → math → IF/STEM | code verifier 最硬、信号最强 |
| 非 agentic | 单轮生成式 RL | 聚焦 general RL;agentic 另线 |
| 开源 base 验证 | 提前沉淀；跨规模验可迁移 | 可复用配方 |
| 架构不揽 | 只做后训练 | 职责边界清晰 |
| 评测立规矩 | 去污染前置;**全量集为准(事后教训:曾用 fast-64,其 LeetCode 偏置后来才暴露)** | 防泄漏虚高、防子集偏置 |

---

## §2 code 主攻:四轴优化

### §2.0 主线配方(我们实际用的——先讲这条,四轴是它的展开与踩坑)✅

**一句话**:开源收集题 → verified-distillation 造冷启数据 → longCoT 冷启 SFT 立范式 → GRPO(可验证 0/1 reward)RL 榨正确率 → 死题用 POPE 造梯度。

- **数据**:开源收集(codeforces/taco/apps + LeetCode 式)→ teacher(flash-lite)解 + 测例验证过滤(verified distillation)产 SFT;难度分层池(L1–L4)供 RL;MinHash 去污染。**无专家标注,质量靠验证过滤 + 效果观测修正**。
- **冷启 SFT**:longCoT + 代码块范式,gentle FT → 给 RL 一个可优化起点。
- **RL**:GRPO,no-KL,clip-high,**0/1 测例 reward**。
- **破天花板**:POPE(死题前缀探索)。
- **实例(非配方本身)**:code = Qwen3-8B-Base 全程跑通(0.206→**0.3435**);math = 同 backbone 迁到 4B/30B-A3B-**Instruct**(因起点更稳 → 保 KL、partial credit、无 POPE)。

> §2.1–2.4 = 这条主线在 **数据 / 训练 / 算法 / 效率** 四轴上的展开;每轴**先说主线做法,再延伸/记录开放问题**。

### §2.1 数据轴 ✅

- **SFT 数据构造 = 验证过滤的拒绝采样**:纯蒸馏(无验证)❌ 0.145;**verified distillation**(teacher=flash-lite 解 → 测例验证过滤,~53% yield,逻辑正确率≈100%)✅。
- **为什么用 teacher 蒸馏而非自采样(off-policy vs on-policy)**:拒绝采样按"解从哪来"分两种——**on-policy RFT**(从被训模型自采+验证过滤,**只能磨亮它已会的**;不会的题 0 通过→学不到新东西)vs **off-policy 蒸馏**(从更强 teacher 采+过滤,**能装进 student 不会的新能力**)。我们用后者(teacher=flash-lite),因为 SFT 的目标是**装原子**(§0②),而装新原子只能靠更强的 teacher。
- **拒采不做绝对 → 强化版数据构造 recipe**(标注:**已做** = 验证过滤拒采、L3 双模型共识;**原则/拟采用** = (a)预筛、(b)多 teacher、(c)reflect→fix):拒采会继承生成器的系统性盲区,两个失效模式——① **题目级 dropout**(0/N 全错的题整条 prompt 消失,恰是最该教的);② **思路塌缩 + 蒙对**(答案对推理烂被保留→教坏推理)。对症三招:
  - **(a) 用尽 prompt + 预筛坏题**:最大化覆盖(避免按难度 dropout 的偏置);但先剔除**内在有问题**的题(题面矛盾/欠定;参考错——多强模型一致答案≠参考则标可疑)。**关键:"坏题"删、"难题"留——绝不拿"teacher 没做对"当删除依据**(难题归 (c) 救)。
  - **(b) 多 teacher 多风格**:不同**模型族**产不同思路、互补覆盖(A 会的 B 不会),治思路塌缩;多 teacher 共识顺带查错参考(与 (a) 协同)。坑:每条**仍过 verifier**;"风格"要真(换模型族,非同模型调温度);成本可控(flash-lite + gpt-5.1-chat,我们 L3 已双模型);某 teacher 产量独大时**按 teacher 平衡配比**。
  - **(c) 失败 → critique/reflection → 改写成通过(拟采用,我们未实跑)**:把难题从 dropout 救回,且 reflect→fix 轨迹**本身教自我纠错**。**已知风险(文献,非我们实测)= 不忠实的 rationalization**(STaR 等):若泄露答案让模型"凑"推理 → 事后合理化(推理不真支撑答案);**code 尤隐蔽——代码过测例,但 verifier 只验代码输出、不验推理是否真导出它**。缓解:优先"模型自己发现错→改"的真 reflection,少泄答案;可选保留完整多轮(教 self-correction)或只留洗净的单程正解。
  - **根本边界**:数据仍被 **teacher 池天花板**框住——没有 teacher 会的原子 SFT 装不进(§0②);这正是后面要 **RL + POPE** 去榨 base 自身分布里稀有正确路径的原因。
- **verifier 可靠性 = ground-truth 质量(code 与非代码的分水岭)**:验证信号只和它的判据一样可靠。
  - **code**:判据 = **执行测例**(客观)。正确解必过;风险只在**测例覆盖弱 → 错解蒙混(false positive)**,用更全测例 / 对拍缓解。
  - **math / 非代码**:判据 = **匹配参考答案**,而爬取数据参考会错(**行业经验值常 1–5%,非我们实测**)。后果:模型做对但参考错 → **误杀(false negative)**;**RL 里理论上更毒**(把正确答案当负例→复现错参考,reward 中毒)——**一般风险,本项目未专门观测到**。缓解:**多模型/多采样共识**(自洽答案与参考冲突 → 标参考可疑,我们 L3 双模型共识即此思路)、**审计/清洗参考**后再当 reward。
  - → **这是 code 当主攻域的核心理由之一**;math/IF/STEM 上这一步必须前置。
- **RL 题池构造**:要"可判分 + 有学习信号"的题(死题池、learnable 带 0<pass<1),只要 prompt+verifier 不要解。
- **合版**:code 的 L1–L4 难度课程;math 的 GSM8K+MATH。
- **去污染**:MinHash(shingle 5-gram + Jaccard~0.7 + LSH + 高分人工抽检),code_rl vs LCB v6 **0% 重叠**。原理:MinHash = **可扩展的模糊 n-gram 集合重叠**(看 shingle 的 Jaccard 占比,比 n-gram 精确多抓换序/近重复),与 n-gram 同属词面方法,成名于数据集去重而非"去污染"——但去污染本就是"拿 eval 当参照集做近重复检测",同一操作。**盲区 = 深度改写/翻译**(词面方法都抓不到),必要时 embedding 二次筛(但 embedding 同主题假阳多,作补充非主力)。
- **StepFun Flash SFT 构造分(frontier 通用 SFT 对照,245GB,采样 1250 条/5 chunk)**:
  - 域分布**多域均衡**(code 40 / chat 24 / agent 17 / math 13 / IF 5 / STEM 1),100% 多轮(avg 7.5 turns),多语(en 78 / zh 15)。
  - **构造 = 重蒸馏自某 reasoning 模型**:85% turn 带独立 `reasoning_content`,长 CoT(avg 5.3k 字符,≈output 的 3.7×),跨域一致。
  - **无验证/来源字段**(`meta` 全空,provenance 被剥离)→ 构造方法不可见,**≠ 我们 verifier-centric 的拒采**。
  - 注:code 里多数是**通用编码助手**(写/解释/debug),非判题式解题,故"协议覆盖"尺不适用——它本就不在教单一判题协议。
  - **对照结论**:StepFun = **distillation-centric 广覆盖通用 SFT**(chat 不需 verifier);我们 code/math = **verifier-centric**(RL 要可验证 reward)。**两种 regime:通用能力 SFT vs 可验证推理 RL,要清楚在做哪种**。推论:要给这类通用 base 加判题能力,得自己补 verifier-centric 的协议条件化数据(正是 §2.2 修正实验在做)。

### §2.2 训练轴 ✅

- **冷启范式**:固定 longCoT + 代码块输出,给 RL 一个可优化起点(MindSpeed L1,gentle:lr 1.25e-6/~2ep)→ v6 0.244。
- **格式坍缩(降级为数据坑教训)**:另一条激进冷启(ms-swift full FT,lr 1e-5/3ep)在 **100% stdin 单一协议**数据上,把"按 starter code 写 class"的指令遵循训没了 → 评测明确给 class starter 仍写 stdin → v6 0.031。**根因 = 数据只有协议 A(类型 1),缺类型 2(class)/类型 3(默认裸函数)**。
- **受控实验 1(基座对照,我的诚实更新)**:2×2 只换 base → **数据 monoculture 是主因,基座洁净度只调节**(Qwen2.5 FF 0.367 vs Qwen3 0.143;Qwen2.5 pass@1 反升)。据此把初始"基座洁净度"假设降级。**双重作用**:这也是一次**跨基座配方验证**(详见 §3)——把冷启/数据协议这一环搬到第二个 base,失败模式可复现、base 只调节不改定性。
- **受控实验 2(闭环 = fix data not base)**:同 base、同 ms-swift 配方,**只把数据换成协议条件化的均衡三类(A:B:C 各 2275=6825,比失败 run 更少)** → 格式跟随率 **7/49 → 49/49**(call-based 全写 class、stdin 全写 stdin,**双协议 100% 正确**),pass@1 0.031→0.078(2.5×)。**更少数据却完全复原 → 排除"更多数据",坐实是协议组成**。诚实口径:pass@1 仍低于 base 全量 0.206(子集不可比)——**冷启的活只是装格式/范式(已完美),真能力增益归 RL**(§0);修正后是个**干净 RL 起点,非新 SOTA**。
- **基座 takeaway**:**Qwen2.5-base = 宽容的验证基座;Qwen3-base = 更强但更脆**——对窄/激进冷启更敏感;修复靠**数据组成(协议多样性)与温和训练,而非加大剂量**。
- **SFT-after-RL 反模式**:RL 后再 SFT(教学-trace 续训)→ 0.31→0.13 遗忘;aug-SFT 续训掉分。

### §2.3 算法轴 ✅

**RL 侧(GRPO,no-KL,clip-high,CP4 16k)**——所有选择都服务"把 base 里稀有正确路径采出来 + 守住信号":

| 选择 | 为什么 |
|---|---|
| GRPO(无 critic) | 可验证 0/1 下 critic 无价值且费卡;组内归一化适配同题多采样 |
| no-KL | 可验证奖励已钉住"正确",KL 只拖慢移动(对齐 DAPO) |
| clip-high | 上裁剪放宽 → 防熵坍缩、保探索(采稀有正确路径的关键) |

- 对照:math 线保留 low-var KL(0.001)+ clip 0.2,因从 Instruct 起步更稳——**按基座/任务调参,非一套打天下**。
- **reward**:code 0/1 测例;math partial credit(0/0.1/0.5/0.7)。
- **信用分配**:序列级奖励广播到 token,优势=(r−组均值)/组标准差;**致命失效=同组零方差→零梯度**。
- **两个自引入 bug(reward 正确性>一切)**:① `eos` 错配→同组零方差→零梯度→RL 不动,修复解锁 **+0.069 最大跳**;② function_call reward 恒判 0(~8%),commit `a2faf2c`。教训:上规模前端到端验奖励。
- **POPE(给死题造梯度)**:注入部分正确解前缀→续写偶达正解→死题首次非零奖励→可学。0.313→**0.3435**。回扣 §0:正解本在 base 分布、概率极低,前缀抬概率=在既有原子上引导探索;**有天花板**(原子真不在则救不回)。

**SFT 侧(loss 是 vanilla CE,算法在数据与训练机制)**:

| 机制 | 选择 / 教训 |
|---|---|
| 数据构造 | 验证过滤的拒绝采样(见数据轴) |
| prompt/loss masking | 只在 response 上算 loss |
| sequence packing + doc attention mask | 打包 16k + 包内注意力隔离 |
| full FT vs LoRA | 选 full(装原子需改全权重) |
| **LR/epoch 激进度** | 实证杠杆:gentle 不坍(0.244);aggressive full FT 在窄数据上放大坍缩。**激进度要和数据多样性匹配** |

### §2.4 效率轴 ✅(measured 项已 apply;async+CP A/B 实验中)

**overview(SFT/RL 训练效率:瓶颈 → 方案 → 原理)**:
- **先定位瓶颈**:RL 多为 **rollout-bound**(生成 ≈ step 的 ~40%)→ 主战场在**推理/rollout 侧**。
- **三大块**:① **rollout/生成**(主):图模式、batching(max_num_seqs)、投机解码(MTP)、训推 colocated vs 分离;② **训练计算**:recompute、offload(param/grad/optim,30B 必需)、并行(TP/PP/**CP** for 长上下文);③ **内存**:KV cache util(gpu_mem)、CP 切长序列、packing。
- **SFT 侧**:sequence packing(16k)+ doc attention mask、loss masking、full FT vs LoRA、offload。
- **原则**:① **先量瓶颈再优化**(别迷信架构直觉——训推分离被连环误判就是反例);② 内存 vs 吞吐权衡;③ 并行/分离策略随**上下文长度 + 模型规模**变(短上下文 colocated 够、长上下文才上 CP + 训推分离)。

**实测项**:

| 优化 | 实测收益 | 口径 / 前置 |
|---|---|---|
| 图模式(enforce_eager=False+11档cudagraph) | **gen −44%**(≈1.8×) | 受控 A/B:eager 1375s→图 765s;−44% 是 gen 子阶段(≈step 40%);需 `CC=bisheng` 否则编译崩 |
| max_num_seqs 16→32 | step −26% / gen −33% | 与图模式正交 |
| n-gram 投机解码(MTP) | step −13%,lossless | — |
| 训推分离(async + CP) | **可行;code-RL 用了 colocated** | async+CP 本身 OK(同事 Qwen3-30B-A3B 2×16 async+CP=2 跑通)。我们 0618 smoke 撞 `CP without bshd not supported`,但**我们 verl=0.8.0.dev(比同事 0.6.0 更新)且自带 CP 兼容的 `thd_no_padding` 路径** → **根因 = 配置把 forward 路由到了 `bshd_no_padding`(不支持 CP)而非 `thd/packed` 路径,非版本/显存/CANN/"不支持"**。机制 = `data_format` 开关(默认 `thd` 支持 CP;`bshd` 是 GPT-OSS 类模型的 fallback、不支持 CP);我们这次误走 `bshd`,Qwen3 本该走 `thd`。短上下文 colocated 已够 |
| ↳ **async+CP A/B(实验中)** | 〔待填:吞吐 colocated vs async+CP + 准确率〕 | subagent 跑中(data_format=thd 修复,其余配方相同)→ 实测短上下文 code-RL 训推分离到底值不值 |

> 注:`CC=bisheng` / CANN 版本 / AIV / vllm-ascend 等为 **Ascend 平台相关,仅作背景**;**原理与收益(rollout-bound、图模式、batching、CP、packing 等)是平台无关的**。

---

## §2.5 开放问题 backlog（0630 review,本周只记录、不展开）◐

**数据轴**
- (#3) 数据集**来源可信度排序**(商业/有专家校正 > 学术 > 纯收集),越不可信越依赖**模型批量质检**——但**如何判断模型质检本身可靠?模型质检的天花板在哪?**
- (#4) reasoning 能力普遍来自蒸馏——**是否考虑从源头构建?为什么不?**
- (#5) **每类 reasoning 任务**如何判数据质量(答案可靠?可验证性可靠?)→ 归根结底**能否给模型正确学习信号**。

**训练轴**
- (#6) **超参与冷启配方如何选、为什么**。
- (#7,gap) 未做"**更正协议后的完整冷启 + RL**"——只做了更正冷启 SFT(最佳 0.3435 用的是原始 L1 冷启)。
- (#8) **RL 到天花板后能否继续提升?我们这里失败了——教训是什么**(重要反思)。

**算法轴**
- (#9) **超参选择依据**;KL / clip-high 等 RL 八股展开。
- (#12) **SFT loss、多轮数据格式、训练用全部轮还是最后一轮**。

**效率轴**
- (#13) SFT/RL 训练效率的**常见问题 / 方案 / 原理**——当前写太简单,待扩展。
- (#13b) **训推分离:async+CP 可行,0618 失败 = 配置走错 forward 路径**(命中 `bshd_no_padding`〔不支持 CP〕而非 CP 兼容的 `thd/packed`;我们 verl 0.8.0.dev 三条路径都有)。**非版本(我们比同事 0.6.0 更新)、非显存、非 CANN、非"不支持"**。机制已定位:**`data_format` 开关**(默认 `thd` 支持 CP;`bshd` 是 GPT-OSS 类 fallback、不支持 CP),0618 误走 bshd 而 Qwen3 本该 thd。唯一遗留:trace 为何 dispatch 成 bshd。**教训:同一根因连错四层(CANN→显存→版本→"配置笼统"),最后靠读 dispatch 代码才钉到 `data_format`——叙事禁止写"训推分离不划算"。**

**已就地处理(非 backlog)**:#1 主线配方→§2.0;#2 数据来源老实口径→§2.0;#10 配方 vs 实例→§2.0(§2.3 prose 仍需去 instance 化,TODO);#11 function_call(=函数返回值比对漏处理,a2faf2c 修)→并入 §2.3。

---

## 简历 bullet（早期草稿——以文档顶部"📌 简历定稿"为准）◐

1. 研发 code/math reasoning 后训练 recipe(**verified-distillation SFT → GRPO RL → POPE**):Qwen3-8B-Base **LiveCodeBench v6 0.206→0.3435(+67%)**;同 recipe 迁移 math(4B/30B-A3B,**MATH-500 +8~11pp**)。
2. 主导 RL 阶段(GRPO,no-KL/clip-high):**定位并修复静默 reward bug(eos 零方差零梯度),解锁最大单跳 +0.069**;提出 **POPE 死题前缀探索**给零信号死题造梯度,破天花板 0.313→**0.3435**。
3. **MinHash 去污染 + 评测忠实性验证**坐实分数不虚高(并主动证伪自身错误结论);RL 训练吞吐 A/B 优化(**图模式 gen −44%**)。

> (可再砍到 2 条:合并 1+3。bullet 2 是差异化核心,保留。)
> (Ascend / 非 CUDA 平台经验:**面试口头提,简历不写**——保持简历平台无关。)

---

## §3 扩展 = 可迁移性实证(math / IF / STEM) ◐【待补】

**论证策略**:recipe 可迁移性**不靠"换个 Qwen 再跑一遍"(同 family、弱证据),也不强调具体模型**,而靠"原则 + 三层证据":

1. **我们的跨域(real,主证据)**:同 backbone 迁到 math(Qwen3-4B / 30B-A3B,GRPO),MATH-500 +8~11pp、AIME 升、曲线未饱和。**全链路 SFT→RL 在新域成立**;且按任务调参(math 从 Instruct 起 → 保 low-var KL/clip 0.2/partial credit/无 POPE)体现迁移判断。
2. **外部佐证(公开工作,标注来源,非我们的结果)**:
   - **SFT/蒸馏腿** —— **DeepSeek-R1-Distill**:同一 R1 蒸馏 recipe 跨 **Llama(8/70B)+ Qwen(1.5–32B)** 全部提升 = 干净的**跨 family**证据;**OpenThoughts/OpenThinker**(arxiv 2506.04178):1000+ 数据消融,证"**数据 recipe 是关键杠杆**"(Qwen2.5 7B/32B,跨 size)。
   - **RLVR 腿** —— Tülu-3 / OLMo-2:RLVR 跨任务一致提升。
3. **次级 in-house**:Qwen3→Qwen2.5 全链路(同 family 跨基座,后台在跑)—— 补一个自己的跨基座点,**不作主证据**。

- **理想但没做(诚实)**:跨 family + 更弱 base(OLMo/Llama)的**我们自己的**全链路验证 —— 资源所限未做;故用外部工作补这块。
- 【待补】IF(指令遵循):RL 侧产物待补;SFT 侧有 tulu-3-personas/livebench-if。
- 【待补】STEM:可验证问答,需重度去污染;落盘待确认。

---

## §4 结果 · 反思 · 迁移清单 ◐

- **主要结果(诚实分轨)**:code Qwen3-8B-Base 0.206→**0.3435**(+0.137);math 见 §3。
- **最强项 = 工程+诊断严谨**:① 修两个自引入 bug;② MinHash 去污染坐实分数;③ 评测忠实性验证(干净重判精确复现);④ 对失败逐条证伪/确认,**主动更正自己的结论**(基座洁净度→数据 monoculture),并用**修正实验闭环**(协议条件化数据 → 格式 7/49→49/49)证明 "fix data not base"。
- 【待补】七条可迁移经验(从 retrospective §七 迁移并更新)。
- 【待补】迁移自研基座清单(架构无关):recipe + 必查坑(eos/reward bug/数据协议单一/评测忠实性)+ 诊断工具(Pass@K/MinHash/overthinking 截断率)。

---
*配套实验文档:`docs/exp-coldstart-base-cleanliness.md`(基座洁净度 2×2 + 协议三类 + 修正实验)。*
