本项目提供昇腾卡下的 code/math/agent RL 的训练示例

后续 AI 接手时先读：

1. `AGENTS.md`：仓库规则、Context Hub 读取/写入要求。
2. `docs/AI_QUICKSTART.md`：当前 CodeRL / DeepResearch / BrowseComp 状态和安全执行顺序。
3. `scripts/README.md`：实际训练、serve、评测命令。
4. `docs/README.md`：文档索引。

参考项目：
 - https://gitcode.com/cann/cann-recipes-train
 - https://github.com/verl-project/verl


3/4 月OKR：Done
1. verl （ascend 已适配，包括一些 triton kernel 和 vllm/ megtron 框架 等）上 跑通 code+agent RL的sandbox训练样例	
    - 可复现的 tutorial 和代码库 + 训练流程及性能+效果分析报告
    - 相关领域较新 rl 算法实践+分析报告
2. 现有RL 在 math/code/agent 三个领域的能力提升上的数据收集、训练效用的初步验证
    - 相关数据收集或补充，产生方法写文档说明，benchmark 对标 GPT oss
    - 基于开源权重初步训练在 benchmark 上的分数变化，每个测试至少有一个实验流程分析报告（rl实验+性能分析）

5/6 月 OKR（暂定）：
1. 在ascend npu 生态下至少打通 30B moe 模型的高级下游任务（两个） rl 训练，并且复现 benchmark 分数提升，保证训练稳定性，产出适配分析、debug+开发、训练启动、分数复现报告和训练框架适配代码
    - 更新，任务明确为 coding（在 livecodebench 上测试）+ deep research 两个 agent 跑通
2. 更进一步做到 可以自定义模型架构（比如 直接 读取30B 模型参数 double层数这样）的相同任务 的rl ，只需要跑通上面的流程即可，不需要有分数，但需要有多步验证（主要是训推稳定性验证，可以不更新参数实验），产出自定义模型架构框架适配文档，代码


个人想法：跑通一个 deep (re)search 流程，学习这块的相关知识
