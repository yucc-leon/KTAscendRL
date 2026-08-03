Ascend LocalSearch-RL 项目计划书

1. 项目背景

Agentic Search / Deep Research 是当前大模型 Agent 训练的重要方向之一。相比普通 RAG 或静态问答，Agentic Search 要求模型能够在多轮交互中自主决定：

* 是否需要搜索；
* 应该搜索什么 query；
* 是否需要打开文档或查看更多证据；
* 是否需要做交叉验证；
* 何时停止搜索并生成最终答案。

现有前沿工作如 Search-R1、ZeroSearch、LiteResearcher、DR Tulu、Atom-Searcher、Tongyi DeepResearch、MiroThinker 等，分别从搜索工具调用、模拟搜索环境、local virtual world、rubric-based RL、process reward、long-horizon deep research 等角度推进了该方向。

本项目的核心目标不是复刻完整 Deep Research 系统，而是在工程约束较强的昇腾 910B 环境上，优先跑通 30B MoE 模型的 Agentic Search RL 训练闭环，并在此基础上融合 1–2 个新近工作的关键 feature，最终形成一个可复现、可展示、具备研究价值的项目。

2. 项目目标

2.1 总目标

在昇腾 910B 上跑通 30B MoE 模型的多轮 Agentic Search 强化学习训练流程，构建一个本地可复现的 Search-and-Verify Agent RL baseline，并验证若干改进 feature 对搜索质量、证据支撑、答案质量和工具调用效率的影响。

2.2 阶段性目标

项目按以下顺序推进：

1. 优先跑通 baseline
    跑通 30B MoE + verl/GRPO + multi-turn tool-use rollout + local search environment。
2. 融合新 feature
    在 baseline 上加入 local/simulated search、verification-aware reward、difficulty curriculum 等机制。
3. 做出特色效果
    通过实验和 case study 展示模型在 search、open、verify、finish 等行为上的可解释改进。

3. 非目标

为了控制两个月内的工程风险，第一阶段明确不做以下内容：

* 不接真实开放网页作为训练环境；
* 不做 browser automation，例如 Selenium、Playwright；
* 不依赖复杂 Docker sandbox；
* 不做 Terminal-Bench / SWE repair 类任务；
* 不额外训练 dense retriever；
* 不切换到新的 RL 框架，如 AReaL / Open-Instruct 作为主框架；
* 不追求 Deep Research SOTA 排名；
* 不做完整长报告生成系统。

这些方向可以作为后续扩展或 demo，但不进入第一阶段主链路。

4. 核心假设

本项目基于以下判断：

1. 在昇腾 910B + 运维支持有限的约束下，真实网页、Docker sandbox、browser automation 会显著增加不可控风险。
2. Agentic Search 的核心训练问题可以先在本地搜索环境中抽象出来：query generation、evidence retrieval、document opening、verification、answer synthesis。
3. verl/GRPO 是当前最适合复用的主训练框架，因为已有适配经验，且 Search-R1 / ZeroSearch / verl search-tool 方向与其高度相关。
4. 项目的亮点不应只是“跑通 Search-R1”，而应体现在：
    * 国产硬件上跑通 30B MoE agentic RL；
    * 构建低依赖本地搜索环境；
    * 设计 search-and-verify 的 hybrid reward；
    * 用实验展示模型行为层面的改进。

5. 参考工作与可借鉴点

5.1 Baseline 相关

Search-R1

可借鉴点：

* Search + Reasoning interleaved training；
* 基于 verl 的 RL 训练范式；
* search tool call 格式；
* multi-turn rollout 中 observation 拼接和 reward 计算。

使用方式：作为 baseline 的主要工程和任务范式参考。

verl Search Tool Integration

可借鉴点：

* multi-turn RL 的工具调用接口；
* rollout 期间 search request / response 的处理；
* retrieved token mask / tool response mask 的思路；
* 与 GRPO/PPO 主训练框架的结合方式。

使用方式：作为项目主框架适配参考。

ZeroSearch

可借鉴点：

* 不依赖真实搜索引擎的 simulated search；
* 通过 relevant/noisy documents 构造可控搜索环境；
* curriculum rollout；
* 降低 API 成本和环境不稳定性。

使用方式：作为本地/模拟搜索环境 feature 参考。

5.2 Feature 相关

LiteResearcher

可借鉴点：

* local virtual search world；
* Search / Browse 两类 primitive tools；
* 本地 search/browse environment 替代 live web；
* difficulty-aware curriculum；
* direct retrieval、aggregation、enumeration、cross-verification、statistics 等 atomic search capabilities。

使用方式：参考其 local world 思路，但不复刻完整大规模网页库。

DR Tulu

可借鉴点：

* Reinforcement Learning with Evolving Rubrics；
* 不同阶段使用不同 reward/rubric；
* 从工具调用、证据覆盖到长答案质量逐步收紧训练目标；
* agent library / MCP tool backend 的设计思想。

使用方式：参考 evolving rubric，不直接迁移 Open-Instruct/Ray 框架。

Atom-Searcher / Research-Venus

可借鉴点：

* Atomic Thought Reward；
* 将复杂 reasoning 拆分为 plan、observe、verify、synthesize 等细粒度行为；
* 前期偏重 process reward，后期偏重 outcome reward。

使用方式：参考 process reward 设计，不直接依赖其代码。

Step-DeepResearch

可借鉴点：

* planning；
* information seeking；
* reflection / cross-validation；
* professional synthesis。

使用方式：参考能力拆解，用于设计任务 taxonomy 和 reward 维度。

5.3 对标与展示相关

Tongyi DeepResearch

可借鉴点：

* 30B MoE deep research model 的目标形态；
* long-horizon information-seeking benchmark；
* ReAct / heavy mode inference 设计。

使用方式：作为目标形态与 benchmark 参考。

MiroThinker

可借鉴点：

* interaction scaling；
* 长上下文、多轮工具调用、长程搜索任务；
* HLE、BrowseComp、BrowseComp-ZH、GAIA 等 benchmark 对齐。

使用方式：作为评测与项目叙事参考。

6. 系统设计

6.1 总体架构

30B MoE Policy Model
        |
        | generate action
        v
Tool Parser
        |
        | search / open / finish
        v
Local Search Environment
        |
        | observation
        v
Rollout Manager
        |
        | trajectory
        v
Reward Function
        |
        | reward
        v
verl / GRPO Trainer on Ascend 910B

6.2 模型

优先使用：

* Qwen3-30B-A3B 或内部可用的 30B MoE 模型；
* 若 30B MoE 首轮不稳定，可先用 4B/7B/14B dense 或 MoE 模型验证逻辑，再迁移到 30B MoE。

6.3 训练框架

主框架：

* verl；
* GRPO；
* Ascend 910B；
* 尽量复用已有昇腾适配经验。

不优先切换：

* Open-Instruct；
* AReaL；
* ART；
* 自研完整 RL 框架。

6.4 工具接口

第一版只保留三个工具。

search(query)

输入：

{
  "query": "..."
}

输出：

{
  "results": [
    {
      "doc_id": "doc_001",
      "title": "...",
      "snippet": "..."
    }
  ]
}

open(doc_id)

输入：

{
  "doc_id": "doc_001"
}

输出：

{
  "doc_id": "doc_001",
  "title": "...",
  "content": "..."
}

finish(answer, citations)

输入：

{
  "answer": "...",
  "citations": ["doc_001", "doc_003"]
}

输出：结束当前 episode，进入 reward 计算。

6.5 Action 格式

建议统一成 XML-like 或 JSON-like 格式，第一版以稳定解析为优先。

示例：

<search>query text</search>
<open>doc_001</open>
<finish>
answer: ...
citations: doc_001, doc_003
</finish>

如 JSON 格式解析稳定，也可以使用：

{"action": "search", "query": "..."}

第一阶段不要频繁变更 action 格式。

7. Local Search Environment 设计

7.1 第一版：BM25 / SQLite FTS

目标是快速可跑，不追求 retriever 最优。

可选实现：

* BM25；
* SQLite FTS；
* Elasticsearch；
* Tantivy。

优先级：

SQLite FTS / BM25 > Elasticsearch > dense retriever

7.2 数据形式

每条文档统一成：

{
  "doc_id": "...",
  "title": "...",
  "content": "...",
  "metadata": {
    "source": "...",
    "task_type": "..."
  }
}

每条 QA 样本统一成：

{
  "question": "...",
  "answer": "...",
  "gold_docs": ["doc_001", "doc_003"],
  "task_type": "direct_lookup | multi_hop | aggregation | verification"
}

7.3 后续扩展：Noisy / Simulated Search

在 baseline 稳定后，加入 ZeroSearch-style noisy search：

search(query) -> relevant docs + noisy docs

可控变量：

* top-k；
* relevant/noisy ratio；
* snippet length；
* query-document lexical overlap；
* 是否包含 distractor docs。

目标：让模型学会在有噪声的搜索环境中 open 正确文档、验证证据、避免被干扰。

8. 任务设计

8.1 Phase 1 任务：Direct Lookup

目标：验证工具调用闭环。

特点：

* 一个 search 基本能找到答案；
* gold doc 明确；
* reward 容易计算。

8.2 Phase 2 任务：Multi-hop QA

目标：训练多轮 search/open。

候选数据：

* HotpotQA；
* 2WikiMultiHopQA；
* MuSiQue；
* Bamboogle；
* 自建中文 multi-hop QA。

8.3 Phase 3 任务：Aggregation

目标：训练多文档信息聚合。

示例任务：

* 比较多个候选；
* 从多个文档归纳共同结论；
* 统计/枚举类问题。

8.4 Phase 4 任务：Verification / Conflict

目标：训练搜索-验证行为。

任务特点：

* 初始搜索结果可能不充分；
* 存在多个来源；
* 需要二次搜索或 open 多个文档；
* final answer 需要表达证据强弱和不确定性。

该阶段是本项目的特色效果重点。

9. Reward 设计

9.1 Baseline Reward

第一版只做 outcome reward：

r = r_answer

其中 r_answer 可用：

* exact match；
* token-level F1；
* normalized answer match；
* LLM judge score。

9.2 Hybrid Reward

第二阶段加入 process reward：

r_total = r_answer
        + alpha * r_evidence
        + beta  * r_verify
        + gamma * r_query
        - lambda * r_budget
        - mu * r_repeat

r_answer

最终答案正确性。

r_evidence

答案是否被 open 过的文档支撑。

可实现方式：

* final citations 是否命中 gold docs；
* final answer 中关键实体是否出现在 opened docs；
* LLM judge 判断答案 claim 是否有证据支撑。

r_verify

是否进行了合理验证。

可实现方式：

* verification 类型任务中，是否 open 至少两个相关文档；
* 是否出现 query refinement；
* 是否覆盖不同来源；
* 是否在 final answer 中体现证据对比。

r_query

搜索 query 质量。

可实现方式：

* query 是否包含问题中的关键实体；
* query 是否包含约束条件；
* multi-hop 任务中 query 是否逐步补充信息。

r_budget

工具成本惩罚。

可实现方式：

* search 次数惩罚；
* open 次数惩罚；
* generated tokens 惩罚；
* episode length 惩罚。

r_repeat

重复行为惩罚。

可实现方式：

* 重复 search query；
* 重复 open 同一 doc；
* 连续无效 action。

9.3 Reward Curriculum

训练早期：

format reward + evidence reward + answer reward

训练中期：

answer reward + evidence reward + query reward + budget penalty

训练后期：

answer reward + verification reward + citation support + budget penalty

目标是避免模型一开始因为 outcome reward 太稀疏而学不到工具使用行为。

10. 训练流程

10.1 SFT Cold Start，可选

如果模型工具格式不稳定，先做少量 SFT。

数据来源：

* 人工构造；
* teacher model 生成；
* Search-R1 / ZeroSearch 风格轨迹；
* 从 gold docs 反推 search/open trajectory。

目标：

* 学会 action 格式；
* 学会 search/open/finish 基本流程；
* 减少 RL 早期 invalid action。

10.2 GRPO Baseline

训练目标：

* outcome reward；
* local search environment；
* direct lookup + multi-hop QA。

10.3 Hybrid Reward Training

训练目标：

* verification-aware reward；
* noisy/local search environment；
* multi-hop + aggregation + verification tasks。

10.4 Evaluation

固定评测集：

* no-search baseline；
* SFT baseline；
* outcome-only GRPO；
* hybrid reward GRPO。

11. 实验矩阵

实验	Search Env	Reward	目标
Base Model	None	None	无搜索能力 baseline
SFT Cold Start	Local Search	Format / Answer	学会工具格式
GRPO Baseline	Local Search	Outcome Only	Search-R1-style baseline
GRPO + Noisy Search	Local + Noisy Docs	Outcome Only	测试噪声鲁棒性
GRPO + Hybrid Reward	Local + Noisy Docs	Answer + Evidence + Verify	项目主要增量
GRPO + Curriculum	Local + Noisy Docs	Scheduled Hybrid Reward	测试训练稳定性

12. 指标设计

12.1 训练稳定性指标

* reward curve；
* policy loss；
* entropy；
* KL；
* response length；
* episode length；
* checkpoint resume success；
* NPU memory usage；
* rollout throughput。

12.2 Tool-use 指标

* tool-call format success rate；
* invalid action rate；
* search call count；
* open call count；
* finish success rate；
* average turns；
* repeated query rate；
* repeated open rate。

12.3 Search 质量指标

* gold doc recall@k；
* opened gold doc rate；
* evidence hit rate；
* query entity coverage；
* noisy doc selection rate。

12.4 Answer 质量指标

* EM；
* F1；
* LLM judge score；
* citation support rate；
* unsupported claim rate；
* hallucination rate。

12.5 成本指标

* average search calls；
* average open calls；
* average generated tokens；
* wall time per episode；
* reward per tool call；
* accuracy-cost curve。

13. 里程碑计划

Week 1：昇腾训练主链路 smoke test

目标：

* 30B MoE 或小模型在 Ascend 上跑通 verl/GRPO；
* dummy reward；
* dummy tool observation；
* checkpoint save/load；
* 日志指标正常。

验收标准：

* 可稳定训练 100 step；
* reward/loss 正常记录；
* 无频繁 NPU hang / OOM；
* checkpoint 可恢复。

Week 2：Multi-turn tool-use rollout

目标：

* 接入 search/open/finish action parser；
* dummy search env；
* 完整 trajectory logging；
* invalid action 处理。

验收标准：

* episode 能正常多轮执行；
* observation 能拼回 prompt；
* finish 后能进入 reward；
* tool-call format success rate 可统计。

Week 3：Local Search Environment

目标：

* 构建本地 corpus；
* 实现 BM25 / SQLite FTS search；
* 实现 open(doc_id)；
* 接入 direct lookup / multi-hop QA 数据。

验收标准：

* search latency 可接受；
* gold doc recall@k 可统计；
* local search env 不依赖外部 API；
* eval 脚本可跑。

Week 4：Search-RL Baseline

目标：

* 跑通 outcome-only GRPO；
* base vs search-RL 对比；
* 完成第一版实验表。

验收标准：

* search-RL 在至少一个任务上优于 no-search baseline；
* tool-call format success rate 稳定；
* average tool calls 可控；
* 有训练曲线和 case study。

Week 5：Noisy / Simulated Search Feature

目标：

* 加入 noisy docs；
* 控制 relevant/noisy ratio；
* 评估模型在干扰文档下的 open 行为。

验收标准：

* noisy search env 可配置；
* noisy doc selection rate 可统计；
* 模型能在一定噪声下保持 evidence hit。

Week 6：Verification-aware Reward

目标：

* 实现 hybrid reward；
* 加入 evidence / verify / repeat / budget 项；
* 对比 outcome-only vs hybrid reward。

验收标准：

* citation support rate 提升；
* unsupported claim rate 降低；
* repeated query rate 降低；
* 平均工具调用不显著失控。

Week 7：Ablation & Case Study

目标：

* 完成主要 ablation；
* 整理成功/失败案例；
* 形成行为分析。

验收标准：

* 至少完成 3 组对照实验；
* 有 5–10 个典型 case；
* 能解释模型学到了什么、没学到什么。

Week 8：项目整理与对外展示

目标：

* 完成技术报告；
* 整理 README；
* 形成简历 bullet；
* 准备面试讲稿。

验收标准：

* README 可指导复现；
* 有方法图、训练曲线、实验表、case study；
* 项目叙事清晰。

14. 风险与降级方案

14.1 30B MoE 在 Ascend 上不稳定

降级方案：

* 先用 4B/7B/14B 跑通完整 pipeline；
* 30B 只做短训或 inference eval；
* 保留同一套 env/reward 代码。

14.2 verl + tool-use rollout 适配困难

降级方案：

* 先做 offline rollout + reward logging；
* 再接入 GRPO；
* 减少多轮数，只保留 search + finish。

14.3 Local search 质量太差

降级方案：

* 使用 gold docs 构造候选池；
* search 返回 gold + distractors；
* 先训练 open/verify/finish 行为，而不是训练真实检索。

14.4 Reward 太 noisy

降级方案：

* 先只用 answer + evidence；
* LLM judge 只用于 eval，不用于 train；
* process reward 做 clipped / binary。

14.5 模型工具格式不稳定

降级方案：

* 加 SFT cold start；
* 使用更严格 action template；
* 减少 action 类型；
* 增加 format reward。

14.6 训练时间不足

降级方案：

* 缩小数据集；
* 降低 max turns；
* 只做 outcome-only vs hybrid reward 两组主实验；
* 重点保留 case study 和行为指标。

15. 最小可交付版本

如果时间紧，最小可交付版本包括：

1. 30B MoE 或较小模型在 Ascend 上跑通 multi-turn search RL；
2. 本地 search/open/finish 环境；
3. outcome-only GRPO baseline；
4. hybrid reward 版本；
5. 至少一个 benchmark 上的对比结果；
6. tool-use、evidence、answer、cost 四类指标；
7. README + 技术报告 + case study。

16. 理想可交付版本

理想版本包括：

1. 30B MoE 在 Ascend 910B 上稳定训练；
2. Local + Noisy Search Environment；
3. Search-R1-style baseline；
4. ZeroSearch-style simulated search；
5. Verification-aware hybrid reward；
6. Difficulty curriculum；
7. Multi-hop / aggregation / verification 三类任务；
8. 完整 ablation；
9. 行为分析和失败案例；
10. 对标 Search-R1、ZeroSearch、LiteResearcher、DR Tulu、Atom-Searcher 等相关工作。

17. README 建议结构

最终 repo README 可以按以下结构组织：

# Ascend LocalSearch-RL
## Overview
## Motivation
## Method
  - Local Search Environment
  - Multi-turn Tool-use RL
  - Hybrid Search-and-Verify Reward
## Setup
## Data Preparation
## Training
## Evaluation
## Results
## Case Studies
## Ablations
## Related Work
## Limitations

18. 项目命名候选

英文：

* Ascend LocalSearch-RL
* Search-and-Verify RL
* LocalSearch-RL for 30B MoE Agents
* Training Search-and-Verify Agents with Local Environments
* Ascend-native Agentic Search RL

中文：

* 基于本地搜索环境的 30B MoE Agent 强化学习训练
* 昇腾环境下的 Search-and-Verify Agent RL
* 面向多轮搜索验证的 Agentic RL 训练框架

19. 简历描述草案

建议最终简历 bullet：

* 设计并实现昇腾 910B 上的 30B MoE Agentic Search RL 训练框架，基于 verl/GRPO 支持多轮 search/open/finish 工具调用与轨迹级 reward 建模。
* 构建本地可复现搜索环境，以 BM25/SQLite FTS 和离线文档库替代 live web search，降低 agentic RL rollout 的 API 成本、延迟和不可复现性。
* 设计 verification-aware hybrid reward，将答案正确性、证据支撑、query 改写、多源验证、工具预算和重复行为惩罚纳入统一优化目标，缓解长程搜索任务中的稀疏奖励问题。
* 在 multi-hop QA / aggregation / verification 任务上对比 base、SFT、outcome-only GRPO、hybrid-reward GRPO，分析 tool-call success rate、evidence hit rate、citation support、unsupported claim rate 和 average search budget 等指标。

20. 当前优先级

第一优先级：

跑通 verl + GRPO + 30B MoE + dummy tool。

第二优先级：

接入 search/open/finish + local search environment。

第三优先级：

跑出 Search-R1-style outcome-only baseline。

第四优先级：

加入 verification-aware hybrid reward。

第五优先级：

整理 ablation、case study 和技术报告。