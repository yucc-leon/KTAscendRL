# VibeThinker → 我们 CodeRL 的适配草案 (2026-06-21)

## 为什么重要:推翻"8B 边界"
VibeThinker-3B 基于 **Qwen2.5-Coder-3B(比我们 8B 还小)**,数学/代码难题达 flagship 水平。⟹ 难题解不出**不是模型大小边界,是多样性不足 + 训练方法**。这给我们之前的悲观判断翻案,且提供一套**和我们试过的(POPE/curriculum/DPO)完全正交**的打法:Spectrum-to-Signal。

## 三个可落地方法(按性价比排序)

### ① Long2Short —— 治"长文倾向"(最便宜,先做)⭐
**公式**(只对正确轨迹 r_i=1 重分配,零和):
```
r'_i = r_i + λ·(s_i − s̄) / max_{j∈C}|s_j − s̄|,   s_i = 1/L_i,  λ=0.2
```
- 零和(Σ(r'−r)=0 在正确集内)→ **不改 group baseline、不伤正确性**,只在"对的解里"偏好简洁。
- **两阶段**:先 accuracy RL(我们现有 POPE/curriculum 就是),再从 ckpt 续一段 Long2Short RL。
- **为啥比我们的 DPO 强**:DPO 偏好式叠加 −0.06(伤正确);Long2Short 零和只在正确解内重排,安全。直接治 67% overthinking 截断。
- **落地**:verl advantage 前,对每个 prompt 的 G 个 rollout,筛 score>0 的做上述重分配(改 `compute_score` 后处理 or core_algos advantage 阶段)。改动小。

### ② MGPO(MaxEnt 加权)—— 治"可学习带漂移 + 零梯度"
**公式**:prompt 按距 50% 正确率加权
```
w(q) = exp(−γ·D_ME(p(q) ∥ 0.5)),  p(q)=组内正确率=(1/G)ΣI(r_i=1)
GRPO loss × w(q)
```
- 接近 50% 正确率的 prompt(不确定性最大、信号最健康)给高权重;全对/全错降权。
- **比我们静态 curriculum 聪明**:curriculum 静态筛 0<pass<1(训练中漂移失效);MGPO **动态按当前组内正确率加权**,自适应。
- **落地**:verl advantage 计算时乘 w(q)(用组内 pass 率算)。γ 待调(~2-4)。

### ③ Diversity-Exploring Distillation —— 重做 SFT(最重,最根本)
- **多路径蒸馏**:每题保留**多条不同解法**的完整推理(不是单一标准解)。**我们的 aug-A(多approach traces)其实就是这个方向**——之前造了 915+2207 条没用好,可复用!
- query expansion(concept/skeleton/constraint/objective 多样化);
- 按 **Pass@K 选 checkpoint**(不是 val loss);两阶段 SFT(全量 5ep + hard 子集 2ep)。
- RL **单一 64K 长窗口**(不渐进扩展,"early truncation degrades long-thinking")——和我们 16k 不同,值得注意。

## 建议落地顺序
1. **Long2Short**(改 reward,便宜,可直接叠到现有 POPE step60 ckpt 上,治长文)——先验证;
2. **MGPO 加权**(改 advantage,治零梯度,替代/增强 curriculum);
3. **Diversity SFT**(重做 base,用 aug-A 多approach 数据,最根本但最重)。

## 关键超参(VibeThinker)
SFT batch 128, lr 5e-5→8e-8 cosine, stage1 5ep+stage2 2ep; RL 64K 单窗口; Long2Short λ=0.2; RL 顺序 Math→Code→STEM(我们纯 Code)。

## caveat
VibeThinker 主战场是数学(AIME),code 是次要;方法(多样性+Long2Short+MGPO)思路可借鉴,但 code RL 上的实际增益需自己验。先 Long2Short(最便宜+治我们最痛的 overthinking)试水。
