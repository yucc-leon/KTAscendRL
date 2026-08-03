# 实验计划:冷启成败 vs 基座洁净度(Qwen2.5-7B vs Qwen3-8B)

> 状态:草案,待 review 后交后台 subagent 执行。
> 主 session 负责叙事,本实验独立跑,结果回填。

## 1. 目标与假设

**要验证的命题**:同一份冷启 SFT 配方(数据+超参不变,只换基座),在 **Qwen2.5-7B-Base 上不会格式坍缩**,而在 **Qwen3-8B-Base 上会坍缩(已观测)**。

**含义**:若成立,则"SFT/蒸馏装原子"这套配方本身没问题,**问题出在 Qwen3-base 这个特定基座**(预训练/退火已被 reasoning/合成数据"塑形",headroom 小、对窄范式冷启更敏感)。这把 retrospective §四"格式坍缩"从"我们失败了"升级为"**冷启成败取决于基座洁净度**"这条可迁移洞见,并直接给出迁移自研基座前的必做 probing。

**这是一次"小范围 probing 先验证假设、再决定是否 scale"的样本**,本身就是叙事里要体现的迭代方法论的例子。

## 2. 实验设计(2×2,只缺 Qwen2.5 两格)

| | raw base(无 SFT) | 同一份 11k 冷启 SFT 后 |
|---|---|---|
| **Qwen3-8B-Base** | ✅ 已有(v6 0.206) | ✅ 已有:fast-64 **0.0312**,格式坍缩 **7/49** |
| **Qwen2.5-7B-Base** | ⬜ Step 0 | ⬜ Step 1–3 |

- **唯一变量 = 基座**。数据、超参、评测、诊断脚本全部复用。
- Qwen3 两格**不重跑**,直接引用既有产物:
  - cold-start 结果:`eval_results/lcb_coldstart-fast_official_v6_20250201_20250531_0624_2128/`
  - 冷启数据:`data/pope/coldstart_train.jsonl`(10978 条)
- (可选)Qwen3 raw base 的 call-based 格式跟随率:若历史只算了 cold-start 的 7/49,可拿已存 base 预测重跑诊断脚本补这一格,**不占 NPU**。

## 3. 主指标(判别性)

**不要只看 pass@1**(两个 base 原生水平不同会糊掉信号)。主指标是:

- **格式跟随率 = call-based 题里写对 `class Solution` 格式的比例**(Qwen3 cold-start = 7/49)。
- 判据:Qwen2.5 冷启后该比例**相对其 raw base 的跌幅**,显著小于 Qwen3 的跌幅 → 命题成立。
- pass@1 / v6 分数作辅证。

诊断脚本(复用):`scripts/analyze_lcb_extraction_diagnostics.py`(检测 `class Solution` / def / example shape)。需结合 LCB 题目 metadata 区分 call-based vs stdin。

## 4. 关键配置与地雷清单 ⚠️

### 4.1 Qwen2.5-7B-Base 架构(转换用,已核 config.json)

| 参数 | Qwen2.5-7B | (对照)Qwen3-8B |
|---|---|---|
| model_type / hf | **qwen2**(`Qwen2ForCausalLM`) | qwen3 |
| num_layers | **28** | 36 |
| hidden_size | **3584** | 4096 |
| ffn/intermediate | **18944** | 12288 |
| num_attention_heads | **28** | 32 |
| num_key_value_heads (GQA) | **4** | 8 |
| vocab_size | **152064** | 151936 |
| rope_theta | 1000000 | 1000000 |
| max_position_embeddings | 131072 | 32768 |
| tie_word_embeddings | false | false |
| dtype | bf16 | bf16 |

base 权重:`/sharedata/zzt/models/Qwen/Qwen2.5-7B`(完整,4 shard ~15GB)

### 4.2 eos / 模板(以 Qwen2.5-7B-Instruct 为准,已核)

- **训练 & 评测 eos = `<|im_end|>` = 151645**(对齐 Instruct 的 `config.eos_token_id`)。
- 评测停止符 = **[151645, 151643]**(对齐 Instruct `generation_config`)。
- pad = `<|endoftext|>` = 151643。
- 模板 = **Qwen2.5 ChatML(无 `<think>`)**,MindSpeed-LLM 用 `--prompt-type qwen`(**不是** qwen3)。
- longCoT 数据:reasoning 内容放 assistant 正文(Qwen2.5 无 think token),turn 以 `<|im_end|>` 收尾。
- ❗ **这是最大地雷**:base 原生 eos 是 151643,若不改成 151645,会重演 eos 错配 → 训练/生成不收口。

### 4.3 serve / 其它

- vllm-ascend serve 起不来时:`export CC=CXX=bisheng`(CANN clang-15),勿退 enforce-eager。
- 资源:**8 NPU**(16 不好起)。SFT(TP1/PP2)与评测(TP2)都够。
- 磁盘 /sharedata 已 96%,产物控制体积(mcore ckpt ~15GB,及时清中间档)。

## 5. 执行步骤

### Step 0 —— Qwen2.5 raw base 评测(零训练风险,~1h,先做)
- 用 LCB harness 直接评 `/sharedata/zzt/models/Qwen/Qwen2.5-7B`(fast-64,v6 子集),跑诊断脚本得 raw base 的格式跟随率与 pass@1。
- 目的:① 验证评测+诊断在 Qwen2.5 上跑通;② 拿到 raw base 基准格;③ 若 raw base 本就不会写 class 格式 → 对照逻辑需调整,**先停下报告**。

### Step 1 —— HF→mcore 转换(~1h)
- 参照 `scripts/run_hf2mcore_qwen3_8b.sh`,改为 qwen2:`--model-type-hf qwen2`(或 MindSpeed-LLM 对应名,**先确认 converter 支持**)、对应 qwen2 layer spec、arch 参数按 §4.1。
- 输出:`models/Qwen2.5-7B-Base-mcore-tp1pp2`。
- ❗ 不确定点:MindSpeed-LLM 的 qwen2 converter/spec 是否就绪。撞墙就停下报告,不硬改。

### Step 2 —— 冷启 SFT(数小时)
- 复制 `scripts/sft_l1_qwen3_8b.sh` → qwen2.5 版,改:
  - `CKPT_LOAD_DIR=models/Qwen2.5-7B-Base-mcore-tp1pp2`
  - `TOKENIZER_PATH=/sharedata/zzt/models/Qwen/Qwen2.5-7B`
  - `--prompt-type qwen`、eos 151645、arch 按 §4.1
  - 数据 = **同一份** `data/pope/coldstart_train.jsonl`(11k),超参不变
  - `EXP_NAME=cr25-7b-coldstart-<date>`
- 转回 HF 供评测(参照已有 mcore→hf 脚本)。

### Step 3 —— 冷启后评测 + 诊断(~1–2h)
- 同 Step 0 的 harness/参数评冷启后模型 → 跑诊断 → 填 2×2 右下格。

## 6. 结果判读

- **命题成立**:Qwen2.5 冷启后格式跟随率跌幅 ≪ Qwen3(7/49 那种坍缩);v6/pass@1 不崩。
- **命题不成立**:Qwen2.5 也坍缩 → "格式坍缩"是配方的普遍问题、与基座洁净度无关 → 叙事改写(这也是有价值的诚实结论)。
- 两种结果都要如实回填,**不预设结论**。

## 7. Subagent 执行协议

1. **严格按 Step 0→3 顺序**,Step 0 通过再往下。
2. 撞到本文档未覆盖的问题(尤其 Step 1 converter/spec、serve 崩、OOM)→ **停下报告,不反复瞎试**。
3. 每步产出落 `eval_results/` 与本文档"结果回填"区,命名带 `cr25` 前缀便于区分。
4. 不动主 session 的 `post-train-recipe.md` / `coderl_final_retrospective.md`。

## 8. 结果回填(subagent 填)

| 格 | 指标 | 值 | 产物路径 |
|---|---|---|---|
| Qwen2.5 raw | 格式跟随率 / pass@1 | **49/49 = 1.0000** / **0.0938** (6/64) | `eval_results/lcb_cr25-base-fast_official_v6_20250201_20250531_0629_1650/` |
| Qwen2.5 cold-start | 格式跟随率 / pass@1 | **18/49 = 0.3673** / **0.1250** (8/64) | `eval_results/lcb_cr25-coldstart-fast_official_v6_20250201_20250531_0629_1821/` ; ckpt `output/sft/cr25_coldstart/v0-20260629-165612/checkpoint-516` |
| (可选)Qwen3 raw | 格式跟随率 | 未跑(无现成 raw-base 预测;仅有 coderl pilot;锚点为冷启 7/49) | — |

### 8.4 2×2 结论(judgement)

| | raw base 格式跟随率 / pass@1 | 同一 11k 冷启后 格式跟随率 / pass@1 |
|---|---|---|
| **Qwen3-8B** | (raw FF 未测,强 base 估≈高) / 0.206 | **7/49 = 0.143** / **0.0312** |
| **Qwen2.5-7B** | **49/49 = 1.000** / 0.0938 | **18/49 = 0.367** / **0.1250** |

- **命题"部分成立"**:同一份冷启数据**两个基座都掉格式**,但 Qwen2.5 明显更稳:
  格式跟随率保留 **36.7%**(Qwen3 仅 14.3%,约 2.6×),且 pass@1 **不崩反升**
  (0.0938→0.1250),而 Qwen3 pass@1 从 0.206 崩到 0.0312。
- **同一坍缩签名**:Qwen2.5 冷启在 49 道 call-based 上 **31 道写成 stdin**(给了
  `class Solution` starter 仍忽略),6 纯 class、12 class+stdin 混写、0 空 →
  与 Qwen3 的 stdin 化坍缩同质,只是程度轻。
- 解读:**坍缩主因不是"基座洁净度"单一变量,而是冷启数据的协议单一化(monoculture)**
  (见 §9 根因)。基座鲁棒性只是**调节**损伤幅度——Qwen2.5 base 更抗,但同样被
  单一协议数据"洗掉" call-based→class 的映射。诚实结论:**修数据 > 换基座**。

### 8.1 ⚠️ 重要方法学更正(subagent 发现)
**产生 Qwen3 冷启 0.0312 / 7-49 坍缩的配方不是 MindSpeed,而是 ms-swift。**
证据:`logs/coldstart_pipeline.log` 显示冷启 SFT 走 `scripts/run_qwen3_8b_sft.sh`
(ms-swift,full FT,lr 1e-5,3 epoch,max_len 8192,bs1×ga8,zero3,8 NPU,
template qwen3),产出 `output/sft/coldstart_teach/.../checkpoint-516`,再由
`scripts/_eval_rl_ckpt.sh FAST=1` 评出 v6=0.0312。同一日志把 MindSpeed 的
`sft_l1_qwen3_8b.sh` 单独记为 "SFT-L1 0.244"(**未坍缩**)。
→ 为忠实复现"坍缩对照",Qwen2.5 必须用**同一 ms-swift 配方**(仅换 base +
`--model_type qwen2 --template qwen2_5`)。这一并消除了文档 Step1 的
HF→mcore converter 风险(ms-swift 直接吃/吐 HF,无需转换)。
若坚持 MindSpeed 路线则是在测"另一套配方",非苹果对苹果。
(注:MindSpeed 的 qwen2 dense 转换其实**可行**——legacy `convert_ckpt.py`
`--model-type-hf llama2 --add-qkv-bias`,见 `examples/mcore/qwen25/`——但本实验不需要。)

### 8.2 判别性指标定义(已对 Qwen3 冷启核验,精确复现 7/49=0.1429)
- call-based = LCB 行 `starter_code` 非空(LeetCode functional,期望 `class Solution`);
  fast-v6 共 64 题,其中 **49 call-based / 15 stdin**。
- 格式跟随率 = call-based 中"最终答案文本含 `class Solution`"的比例。
  脚本:`scripts/cr25_format_following.py`(注意 EvalScope 响应 content 是
  reasoning/text 结构化 list,需取 type==text 段)。
- Qwen2.5 raw 在此指标上 49/49=1.0(强 sanity:远非近零,对照逻辑成立)。

### 8.3 复现脚本(cr25)
- 评测:`scripts/submit_cr25_eval.sh`(FAST 64,v6,TP2,eos→151645,bisheng)。
- 冷启 SFT:`scripts/submit_cr25_coldstart_sft.sh`(ms-swift,同 Qwen3 超参)。
- raw-base 评测目录(symlink+patched eos,不改/不拷共享 base):
  `models/cr25-qwen25-7b-base-evalsrc/`。

## 9. 根因:冷启数据的协议单一化(monoculture)

主 session 已 pin 根因,本节用 subagent 独立复核的证据落档。

**证据(独立复核 `data/pope/coldstart_train.jsonl`,10978 条)**:
- prompt 含 `class Solution`:**0 / 10978**;prompt 含 stdin 信号:6344。
- assistant 输出含 `class Solution`:**0 / 10978**;输出用 stdin:**10977 / 10978**。
- 即冷启数据 **100% 是协议 A(stdin / 竞赛式:codeforces/taco/apps)**,完全没有
  协议 B(LeetCode `class Solution` starter)与协议 C(无协议→裸函数)样本。
- prompt↔output 对齐(stdin→stdin),**不是"协议错配 bug",而是 monoculture**:
  数据里只有一种协议,SFT 把"按题目协议产出对应格式"的映射**洗成了恒等→stdin**。

**与评测的交互**:LCB fast-v6 显式给 49/64 题协议 B(`class Solution` starter +
"use the provided format")。坍缩后的模型**无视 starter**:
- Qwen3 冷启:60/64 写 stdin,7 写 class(format-following 7/49=0.143),推理仍连贯;
- Qwen2.5 冷启:49 道 call-based 中 **31 纯 stdin / 6 纯 class / 12 class+stdin 混写**
  (format-following 18/49=0.367),0 空 / 0 截断为主。
→ 同一坍缩签名(协议 A 化),只是 Qwen2.5 base 更抗、保留更多 class。

**强教师 API 校准**(主 session,flash-lite / gpt-5.1-chat via 网关):给 class starter→class、
给 stdin spec→stdin、给无协议→裸函数。说明健康数据需**三种协议都在场**,模型才不会
把"协议→格式"映射坍成单点。

**结论**:坍缩 = 数据 monoculture(单协议)> 基座洁净度。**修数据 > 换基座**。
§8.4 的 2×2 用"基座"作单变量,结论应表述为:**基座只调节损伤幅度**;真正的可迁移修法
是让冷启数据**按协议条件化、覆盖三型**。

## 10. 纠偏实验设计(协议条件化冷启,污染安全)—— 待 2×2 后排队跑

**目标**:同一 ms-swift 配方 + 同基座(Qwen2.5-7B / 可加 Qwen3-8B 对照),
仅把冷启数据从"单协议 A"换成"**三协议条件化**",验证 format-following 恢复
(预期回到接近 raw 的 ≥0.9)而 pass@1 不降。

**数据重建(三型,protocol-conditional)**:
1. 协议 A(stdin spec → stdin):复用现有 `coldstart_train.jsonl`(已 100% A,直接抽样)。
2. 协议 B(class starter → class):来源 = `data/kodcode_coder1_refined`(LeetCodeDataset_rectified,
   19878 条 `class Solution`)。**必须先 MinHash 去污染**(见下)。
3. 协议 C(无协议 → 裸函数):由 B 去掉 starter/改写 prompt 为"实现函数 f(...)",
   或教师 API 生成裸函数解(flash-lite,非 gemini-pro)。
- 配比建议:A:B:C ≈ 1:1:1(或按 LCB call/stdin≈49:15 略偏 B),总量 ~10–11k 维持与原冷启可比。
- prompt 里**显式带协议线索**(starter / "read from stdin" / "implement function"),
  让模型学"协议→格式"的条件映射,而非单点。

**污染安全闸(关键约束)**:LCB call-based 评测来自 LeetCode,协议 B 数据必然 LeetCode 味,
有真实重叠风险。**任何 class 语料入训前先 MinHash 去污染 against LCB v5+v6**。
- 工具:`scripts/cr25_decontam_classdata.py`(复用 `decontam_audit.py` 的 5-gram MinHash,
  num_perm=128,near 阈值 0.7;另查 exact-hash + title 包含)。
- **已测 `data/kodcode_coder1_refined`(19878)vs LCB v5+v6(410,call-based 153)结果**:
  - exact 归一化重复:**0**;
  - near-dup(Jaccard≥0.7):**仅 1 条 pool 行**(占 pool 0.01%),对应 1 道 call-based 评测题;
  - call-based 评测题 best-Jaccard:0.773 / 0.68 / 0.609,其余全 <0.19;≥0.5 共 3 题。
  - **判定:kodcode 基本干净**,去污染闸保守取阈值 0.6 删 ~2–3 条 pool 行即可,
    剩余 ~19875 条可安全作协议 B 源。
- 产物:`data/cr25_correction/`(去污染后 B/C 语料 + 三协议混合 train.jsonl),
  `data/decontam/cr25_classdata_overlap.md`(重叠率 + 命中清单)。

**执行排队(8-NPU 预算,顺序)**:
1. (CPU,已做)kodcode 去污染分析 → 删近重复 → 建三协议混合 ~10k。
2. ms-swift 冷启 SFT(`submit_cr25_coldstart_sft.sh` 改 `DATA=三协议混合`,EXP `cr25-correction-sft`)。
3. eval fast-v6(`submit_cr25_eval.sh`)+ `cr25_format_following.py`。
4. 判读:format-following 是否从 0.367 回升到 ≥0.9 且 pass@1 不降 → 证"修数据"有效。
- ⚠️ **不在 2×2 跑完前启动**(NPU 预算,串行)。

## 11. 纠偏实验结果(已跑)—— "修数据 vs 换基座" 决定性确认

**配置**:基座 = **Qwen3-8B-Base**(与坍缩那次完全同一基座),配方 = 同一 ms-swift
(full FT,lr 1e-5,3ep,max_len 8192,template qwen3)。**唯一变量 = 数据协议多样性**。

**数据**:`data/cr25_correction/train.jsonl`,**A:B:C = 2275:2275:2275 = 6825**(均衡)。
- A(stdin spec→stdin):`data/pope/coldstart_train.jsonl` 随机 2275,原生 `<think>`。
- B(class starter→`class Solution`)/ C(无协议→裸函数):**配对**自同一批 2275 道
  `data/kodcode_coder1_refined` 的 lc2k(LeetCodeDataset_rectified)题
  (去污染后,排除 idx 2577/2578/2580),每题渲染成 class(B)与 bare(C)两版,
  共享一段由 flash-lite 教师生成的**协议无关**算法 `<think>`(2275 次调用,0 失败)。
  B/C 的代码均通过题面自带 `functional` 断言验证(只保留双双 PASS 的配对)。
- 注:净类格式(protocol-B)清洁供给上限 ≈ 2275 → 总量 6825 < 原坍缩集 10978。
  **这是"更少"的数据**:若格式恢复,绝不可能是"数据更多"所致 → 纯协议组成的因果更强
  (避免 size confound,反而是保守证据)。脚本:`cr25_build_correction_data.py`、
  `cr25_gen_reasoning.py`、`submit_cr25_correction_sft.sh`(只存 final ckpt)。

**结果(LCB fast-64 v6,同 harness)**:

| 运行(均 Qwen3-8B-Base,同配方) | 数据 | 格式跟随率 | pass@1 |
|---|---|---|---|
| 坍缩(原冷启) | 10978 单协议(100% stdin) | **7/49 = 0.143** | 0.0312 |
| **纠偏(本次)** | 6825 三协议均衡 | **49/49 = 1.000** | **0.0781** |

**协议条件化(决定性)**:纠偏模型在 49 道 call-based 上 **49 class / 0 stdin**,
在 15 道 stdin 上 **0 class / 15 stdin** —— **两种协议各 100% 写对格式**。
即模型学会了"prompt 协议线索 → 对应代码格式"的**条件映射**,而非单点坍缩。

**判读**:
- **格式坍缩被完全修复**(7/49 → 49/49),同基座同配方,仅改数据协议多样性 →
  **"修数据 > 换基座" 得到决定性确认**。§9 的 monoculture 根因成立。
- pass@1:0.0312 → 0.0781(为坍缩run 的 2.5×;fast-64 上 +3 题)。仍低于基座全量
  v6 0.206,但 0.206 是**全量 v6**、fast-64 是更难的分层子集(不可直接比);
  fast-64 同尺度的对照是坍缩 run 的 0.0312,纠偏明显更高。说明冷启 SFT 的职责是
  **装格式/协议**(现已做满),**真能力增益仍需 RL**(与 retrospective 主线一致)。

**产物**:
- ckpt:`output/sft/cr25_correction/v0-20260629-201125/checkpoint-321`(仅 final)。
- eval:`eval_results/lcb_cr25-correction-fast_official_v6_20250201_20250531_0629_2114/`。
- 数据:`data/cr25_correction/{train.jsonl,problems.jsonl,reasonings.jsonl}`。

## 12. 跨基座全流程验证(Qwen2.5-7B-Base:clean cold-start → GRPO RL)

复用 Qwen3 的同一数据/同一流水线,仅换基座,作为"配方跨基座是否成立"的验证点。
对照:Qwen3-8B-Base 路径 SFT 0.244 → RL 0.313。

### 12.1 Step 1 — clean cold-start SFT(已完成)
- 基座 `/sharedata/zzt/models/Qwen/Qwen2.5-7B`,数据 = 同一份纠偏三协议
  `data/cr25_correction/train.jsonl`(A:B:C=2275×3),ms-swift `--template qwen2_5`,
  full FT / lr 1e-5 / 3ep / max_len 8192,只存 final ckpt。
- ckpt:`output/sft/cr25_correction_qwen25/v0-20260630-151611/checkpoint-321`
  (root-owned;eos-patched 可写副本 = `models/cr25-q25-coldstart-hf`,symlink 权重)。
- **eos 一致性(关键)**:swift 存档时 tokenizer eos 仍是 `<|endoftext|>`(151643)——
  正是会复现 RL 不收口的地雷。已在 `models/cr25-q25-coldstart-hf` 统一patch为
  **config.eos=151645 / generation_config.eos=[151645,151643] / pad=151643 /
  tokenizer.eos=`<|im_end|>`**(对齐 Qwen2.5-Instruct ChatML)。
- **eval(LCB fast-64 v6)**:`eval_results/lcb_cr25-q25-cs-fast_official_v6_..._0630_1605/`
  - **格式跟随率 = 49/49 = 1.000**,协议条件化完美(call-based 49 class/0 stdin;
    stdin 15 stdin/0 class)。
  - **收口验证(eos tripwire #1 = GREEN)**:平均输出 399 tok,最大 1840,
    **0/64 触顶 max_len(16384)**,64/64 stop_reason=`stop` → 干净 `<|im_end|>` 收口。
  - pass@1 = 2/64 = 0.0312(冷启只装格式;能力由 RL 提)。

### 12.2 Step 2 — GRPO RL(进行中)
- 复用 verl + mbridge(在线 HF→mcore,**原生支持 Qwen2 dense**:qkv-bias 自动开、
  qk-layernorm 自动关、rope 自动读;无需离线转换)+ vllm-ascend rollout +
  SandboxFusion(:8080)+ 难度分层池 `data/code_rl_curriculum`(721/64,与 Qwen3 0.313 同池)。
- 配置:GRPO,**no-KL(USE_KL_LOSS=False)**,clip-high 0.28;8b 预设(TP2/PP1,INFER_TP2);
  MODEL_PATH = `models/cr25-q25-coldstart-hf`(eos 已 patch);60 步,TEST_FREQ=10,SAVE_FREQ=30。
- 脚本:`scripts/submit_cr25_coderl_qwen25.sh`(pod 7840)。
- **早期 tripwire(待查)**:前几步 group reward 需有方差(非全 0)且 rollout 收口;
  否则即停报告(eos 错配/全 0 梯度)。
- 结果(reward 曲线 + 周期 LCB fast-64 v6 pass@1)回填于此。

## 13. async + CP A/B(训推分离是否值得?)—— 2026-06-30

settle 一个问题:对**短上下文 code-RL**(Qwen3-8B、max_resp≤8K),**训推分离(async + context-parallel)**
是否真的更快、且精度中性 vs **colocated**。

### 13.1 根因:0618 async smoke 为何崩(data_format = bshd,已核实)

- 崩溃点(`logs/flo-async-smoke-0618.log:1599`):
  `AssertionError: Context parallel size without bshd is not supported yet`
  来自 `verl/models/mcore/util.py:468`,在 **`preprocess_bshd_no_padding` 内部**(bshd 分支),
  断言 `cp_size == 1`。报错文案有误导性,真实语义是:**bshd 路径不支持 CP>1;CP>1 必须走 thd**。
  traceback 经 `preprocess_bshd_no_padding`(`model_forward.py:244` 的 `else`/bshd 分支)→ 即
  forward 用了 `data_format="bshd"`。崩在 `actor_update_actor()`(rollout 之后的**第一个 actor 更新**),
  与 "workers 起来了、即将进第一个 train step" 的进展记录一致。

- `data_format` 怎么来的:
  - `verl/workers/actor/megatron_actor.py:683`(legacy megatron 路径)
    `data_format = "thd" if self.config.megatron.use_remove_padding else "bshd"`
  - `verl/workers/engine/megatron/transformer_impl.py:803`(**新 engine_workers 路径**)
    `data_format = "thd" if self.engine_config.use_remove_padding else "bshd"`
  - thd → `preprocess_thd_no_padding`(**支持 CP**);bshd → `preprocess_bshd_no_padding`(`assert cp==1`)。

- **为何 0618 走了 bshd(关键)**:async 用的是 `verl.experimental.one_step_off_policy.main_ppo`,
  走**新 engine_workers 路径**。`verl/workers/engine_workers.py:533`(actor)/`:501`(ref)
  在 runtime **强制** `engine_config.use_remove_padding = model_config.use_remove_padding`。
  而 `model.use_remove_padding` 的 yaml 默认 = **false**(`verl/trainer/config/ppo_megatron_trainer.yaml:42`)。
  → engine_config.use_remove_padding = False → bshd → CP=2 断言崩。
  - 0618 log 实测分块确认:`actor.megatron` 块 `use_remove_padding: True`,但 **`model` 块
    `use_remove_padding: False`**;engine_workers 让 model 的 False 覆盖生效。
  - 这也正是 verl **所有官方 one_step_off_policy 示例脚本**都显式写
    `actor_rollout_ref.model.use_remove_padding=True` 的原因;而我们的
    `code_rl_megatron_async.sh` / `_dense.sh` 漏了它。
  - 注:colocated/dense(`verl.trainer.main_ppo` + `ppo_megatron_trainer.yaml`,legacy megatron_actor 路径)
    直接读 `actor.megatron.use_remove_padding`(yaml 默认 True,无 model 覆盖)→ thd → CP 本来就能跑。
    **bug 只在 async/engine_workers 路径出现。**

### 13.2 修复(已应用)

`scripts/internal/code_rl_megatron_async.sh`,在 `hybrid_engine=False` 后加:
```
actor_rollout_ref.model.use_remove_padding=True \
actor_rollout_ref.actor.megatron.use_remove_padding=True \
```
`model.use_remove_padding=True` 是必需项(engine_workers 从它派生);
`actor.megatron.use_remove_padding=True` 双保险(legacy 路径也对)。→ 强制 data_format=thd → CP 可用。

### 13.3 实验设计(同模型/同数据/同 GRPO/同 CP=2)

- 模型:`models/rl_recovery_step200`(Qwen3-8B RL step200,与 0618 同一 ckpt)。
- 数据:`data/code_rl_curriculum`(721/64,与 0.313 同池);reward:`scripts/code_rl_reward.py` + SandboxFusion。
- GRPO:no-KL、clip-high 0.28。CP=2 两臂一致。总 NPU = 4(--gpu 2)两臂一致。
- **Arm A(colocated)**:`hybrid_engine=True`,4 卡 colocated(TP2×CP2),gen→train 串行时分。
- **Arm B(separation)**:`rollout.mode=async`、`hybrid_engine=False`、CP2(data_format=thd 已修)、
  `gpu_memory_utilization=0.5`;4 卡切 2 训(TP1×CP2)+ 2 推(TP2),gen/train 并发重叠。
- 关键 env(沿用已验证的 cr25 pattern):`CC=bisheng`(graph-mode enabler,修 vllm-ascend ACL
  graph capture 崩 `AclmdlRICaptureEnd 507903`;0630 的 cr25-q25-coderl-b/7846 正是栽在这)。
- 提交:`tp task submit --dc 19 --image 346 --gpu 2 --max-run-seconds 3600`(NPU = 2×--gpu)。

### 13.4 结果

**Arm B 修复验证(FIRST guardrail)**:
- **fix 已生效(关键)**:带 fix 的 async+CP2 run 干净地**跑过了 config 组装 + Megatron CP2 模型构建**,
  **不再触发 0618 的 bshd/CP 断言**——即 data_format=thd 在 async/engine_workers 路径已生效。
- 7849(--gpu 2 = 4 NPU,TP1×CP2)在模型构建阶段 **NPU OOM**:
  `RuntimeError: NPU out of memory. Tried to allocate 30.51 GiB`(fp32 grad buffer)
  `param_and_grad_buffer.py:628`。这是**纯 sizing 问题、与 data_format 正交**:TP1 不切参数 →
  单卡扛满 8B(grad fp32≈30.5G + 参数)→ 爆。8B + CP2 必须 **TP2×CP2 = 4 训练卡**(=0618 layout)。
- 重提 job **7850 `cr8b-armb-acp2-163712`**(--gpu 4 = 8 NPU,4 训 TP2×CP2 + 4 推 TP2):
  TP2 切参数后 grad buffer 减半可入。**状态(0630 16:37 起):一直 `资源准备中`(排队)**
  ——集群忙,8 NPU 暂未腾出(用户自己的 7847 占 8 NPU 在跑)。job 已留在队列,卡空即自动
  跑(8 步、跳 val、不存 ckpt、max 1h),数据落 `logs/cr8b-armb-acp2-163712.log`;不想跑可
  `tp task stop 7850 -y`。<!-- ARMB_RESULT -->

**复现命令(两臂,同 ckpt/data/GRPO/CP2/8NPU/8步;CC=bisheng 为 graph-mode enabler)**:
- Arm B(async+CP2):`ASYNC=1 MODEL_SIZE=8b MODEL_PATH=models/rl_recovery_step200
  N_GPUS_TRAIN=4 N_GPUS_ROLLOUT=4 TRAIN_TP=2 TRAIN_CP=2 INFER_TP=2
  ROLLOUT_GPU_MEMORY_UTILIZATION=0.5 USE_KL_LOSS=False CLIP_RATIO_HIGH=0.28
  TOTAL_TRAINING_STEPS=8 VAL_BEFORE_TRAIN=False SAVE_FREQ=1000 CLUSTER_RUN=1
  bash scripts/submit_code_rl_megatron.sh`(经 `tp task submit --dc 19 --image 346 --gpu 4`)。
- Arm A(colocated):同上但**去掉 `ASYNC=1`**、`TRAIN_TP=2 TRAIN_CP=2`(hybrid,8 卡 TP2×CP2×DP2)。

**吞吐 A/B 表(colocated vs async+CP2,~8 步,8 NPU)**:<!-- THROUGHPUT_TABLE --> 待 7850(+Arm A)跑完回填。

| arm | layout (8 NPU) | step time (s) | gen/rollout (s) | tokens/s | peak NPU mem |
|-----|--------|---------------|-----------------|----------|--------------|
| A colocated | hybrid TP2×CP2×DP2 | TBD | TBD | TBD | TBD |
| B async+CP2 | 4 train(TP2×CP2)+4 rollout(TP2) | TBD | TBD | TBD | TBD |

**精度**:<!-- ACCURACY --> 待(matched-step reward 曲线 / LCB fast-64 pass@1;NPU 紧时标 partial)。

### 13.5 verdict(理论先验,待吞吐数据确认)

短上下文 code-RL(max_resp≤8K),分离的收益面小:gen 阶段相对 train 占比不大、重叠窗口有限,
而分离要付 (a) 训练卡变少(并行度下降)+ (b) 每步 HCCL 权重重同步开销。0618 改分离的**原始动机**
是 colocated 的 straggler 同步等待(885s vs 均 366s,~80% 时间在 rollout)——那是 **16K 长响应**场景。
短上下文下该动机弱化。**先验判断:短上下文 code-RL,训推分离大概率不值得**;待 A/B 吞吐数确认/推翻。

### 12.3 Step 2 RL — 启动排障 + 早期信号(里程碑)
- **配置坑(已解)**:vllm-ascend rollout 默认 `enforce_eager=False`(图模式)在本栈上
  ACL 图捕获失败:`AclmdlRICaptureEnd error 507903 / rtStreamEndCapture ... stream
  capture sequence invalidated`。加 `CC=CXX=bisheng` **无效**(图捕获本身失败,非编译 ICE)。
  解法 = `ROLLOUT_ENFORCE_EAGER=True`(eager,跳过图捕获;即 doc §4.3"勿退 enforce-eager"
  的稳定档)。已写入 `scripts/submit_cr25_coderl_qwen25.sh`。pod 7847(0630c)。
- **mbridge 在线加载 Qwen2 dense 成功**:TransformerConfig num_layers=28 / bf16 / TP2/PP1。
- **eos tripwire #2 = GREEN**:首批 rollout reward 有方差且非全 0
  (0.70 / 0.00 / 0.15 / 0.00,14-20、0-20、3-20 passed),rollout 正常收口(沙箱可执行)。
- **step-0 验证基线(冷启模型,RL 前)**:code_contests reward 0.275 / taco 0.127 /
  apps 0.253(val pool 64)。reward 曲线随训练回填。

### 12.4 Step 2 RL — 结果(headline:跨基座全流程 SFT→RL 轨迹)

训练:reward 0.297(step1)→ 0.452(step60),internal val 上升。60 步、curriculum 池(721)、GRPO no-KL、eager rollout。

**LCB fast-64 v6 轨迹(同 harness,apples-to-apples):**

| 阶段(Qwen2.5-7B-Base) | pass@1 | 格式跟随率 | 收口 |
|---|---|---|---|
| raw base | 0.094 (6/64) | — | — |
| clean cold-start(RL 前) | 0.031 (2/64) | 49/49 | 干净 |
| **RL step30** | **0.0625 (4/64)** | **49/49** | 62/64 stop(2 触顶) |
| **RL step60** | **0.0625 (4/64)** | **49/49** | 64/64 stop(0 触顶) |

- **格式全程 49/49 = 1.000**:RL 下格式不坍缩,冷启装的协议映射稳定。
- **RL 真学到东西(非噪声)**:冷启只过 {55,63};RL 新解出 **51/54/61**(step30 过 4、step60 过 4),
  核心保留。→ GRPO 在本栈上对 Qwen2.5 有效,rollout/reward/梯度均正常。
- **pass@1 幅度有限且早饱和**:0.031→0.0625(翻倍但仅 +2 题),step30≈step60 已平台;
  仍低于 raw base fast-64 0.094。fast-64 仅 64 题、±1-2 题即 ±0.03,信号弱;
  更可靠的"RL 在动"信号是 reward 曲线(0.297→0.452)与新解题集。

**跨基座结论(诚实)**:同一套"clean cold-start(纠偏三协议)→ GRPO RL"**在 Qwen2.5-7B-Base 上端到端跑通**——
冷启把格式装满且 RL 下不坍缩;RL 正常训练(reward 升、解出冷启不会的题)。这验证了**配方与流水线可跨基座迁移**。
但 60 步 / 721 池在 held-out LCB fast-64 上的 pass@1 提升有限(0.031→0.0625,早饱和),
未达 Qwen3 线 0.313 量级——注意 **Qwen3 的 0.244/0.313 是全量 v6(131 题),与本 fast-64 不同尺度不可直比**;
要对标 0.313 需(a)全量 v6 评测 + (b)更长 RL / 更大更难池。

**产物**:
- RL ckpt:`checkpoints/cr25-q25-coderl-0630c/global_step_{30,60}/actor/huggingface`
  (eos 已随冷启源 = 151645 继承,bridge 未回退)。
- eval:`eval_results/lcb_cr25-q25-rl-step{30,60}-fast_official_v6_..._0701_1417/`。
