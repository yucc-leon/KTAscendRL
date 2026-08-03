# Qwen3 SFT 数据集全面分析报告

> 分析时间：2026年5月2日  
> 数据路径：`/sharedata/data/raw_corpus/Qwen3-repo/SFTData/data/`

---

## 一、数据集概览

### 1.1 整体规模

| 指标 | 数值 |
|------|------|
| 总数据量 | **~67.8 GB** (含 processed) |
| SFT 原始数据 | **31.75 GB**, 675 个 jsonl 文件 |
| 总样本数 | **~440 万条** |
| 有效数据 (排除 deprecated/tmp) | **~320 万条**, 25.08 GB |
| Deprecated 数据 | ~41 万条, 2.92 GB |
| Tmp 中间数据 | ~79 万条, 3.73 GB |
| 数据类别 | **31 个子目录** |
| Processed 最终版本 | 3 个版本 (v10.15.37 系列) |

### 1.2 目录结构

```
data/
├── fix/                    # 数据修复记录 (12 MB)
│   └── interrupt/          # 中断修复
│       ├── filter/         # 过滤掉的 bad case
│       ├── replace/        # 替换修复的数据
│       └── add/            # 新增的 hotfix 数据
├── processed/              # 最终训练数据 (36 GB)
│   ├── v10.15.37_id_js_api_cur_fri_icl_.../  # 主版本 (463K, 8.4 GB)
│   ├── v10.15.37_sft_new_id_safe_if_.../     # 新版本 (450K, 5.3 GB)
│   └── v10.15.37_sft_safety_new_response/    # 安全版本 (446K, 4.3 GB)
└── sft/                    # SFT 原始数据 (31.75 GB, 31 个子目录)
    ├── code/               # 代码 (834K, 2.71 GB)
    ├── math/               # 数学 (501K, 1.67 GB)
    ├── multilingual/       # 多语言 (472K, 1.61 GB)
    ├── curation/           # 精选 (382K, 2.51 GB)
    ├── chatgpt-generated/  # GPT生成 (375K, 1.99 GB)
    ├── agents/             # Agent (373K, 1.79 GB)
    ├── fries/              # 综合 (281K, 1.80 GB)
    ├── ...                 # 其他 24 个类别
```

---

## 二、数据类别详细分布

### 2.1 按样本数排序

| 类别 | 样本数 | 占比 | 大小 | 说明 |
|------|--------|------|------|------|
| **code** | 834,333 | 18.9% | 2.71 GB | 代码生成、进化、bug修复、LeetCode |
| **math** | 500,577 | 11.4% | 1.67 GB | 数学推理、CoT、竞赛题 |
| **multilingual** | 471,784 | 10.7% | 1.61 GB | 多语言翻译、wildchat、lmsys |
| **curation** | 381,593 | 8.7% | 2.51 GB | 精选数据 (数学/开放QA/NLP/安全) |
| **chatgpt-generated** | 375,109 | 8.5% | 1.99 GB | GPT生成对话 (ShareGPT/SlimOrca/WizardLM) |
| **agents** | 373,331 | 8.5% | 1.79 GB | 工具调用、代码解释器、RAG、APIGen |
| **fries** | 280,840 | 6.4% | 1.80 GB | 综合对话 (开放QA/数学/代码/知识) |
| fries_deprecated | 248,445 | 5.6% | 1.55 GB | fries 旧版 (大量重叠) |
| curation_deprecated | 164,295 | 3.7% | 1.37 GB | curation 旧版 |
| **system** | 111,172 | 2.5% | 516 MB | 系统指令、角色扮演、JSON schema |
| **qwen_online** | 107,022 | 2.4% | 819 MB | 线上日志、Arena 对战数据 |
| externel_data | 81,392 | 1.8% | 118 MB | 外部开源数据 (COIG/Daring-Anteater) |
| nlp | 80,762 | 1.8% | 84 MB | NLP 任务 |
| cot | 65,782 | 1.5% | 202 MB | 思维链推理 |
| long_data | 56,546 | 1.3% | 10.86 GB | 长上下文数据 (最大 256K) |
| qa | 46,912 | 1.1% | 174 MB | 问答数据 |
| long_response | 42,914 | 1.0% | 799 MB | 长回复数据 |
| writing | 29,571 | 0.7% | 170 MB | 创意写作 |
| checked_code | 29,219 | 0.7% | 274 MB | 已验证代码 |
| structure | 21,806 | 0.5% | 244 MB | 结构化输出 |
| critical | 19,021 | 0.4% | 13 MB | 安全/有害内容 |
| api | 16,251 | 0.4% | 38 MB | API 调用 |
| searching | 12,547 | 0.3% | 189 MB | 搜索增强 |
| benchmark | 12,542 | 0.3% | 23 MB | Benchmark 数据 |
| labor_annotation | 10,814 | 0.2% | 60 MB | 人工标注 |
| poetry | 9,314 | 0.2% | 43 MB | 诗歌 |
| roleplay | 9,134 | 0.2% | 31 MB | 角色扮演 |
| icl_fewshot | 7,780 | 0.2% | 151 MB | ICL/Few-shot |
| misc-tasks | 2,798 | 0.1% | 3 MB | 其他任务 |
| self-critique | 2,602 | 0.1% | 19 MB | 自我批判 |
| hotfix | 181 | 0.0% | 0.2 MB | 热修复 |

### 2.2 数据格式

数据主要有两种格式：

**1. session 格式** (最常见)
```json
{
  "session": [
    {"query": "用户问题", "response": "助手回复"},
    {"query": "追问", "response": "继续回复"}
  ],
  "source": "数据来源标识",
  "lang": "语言",
  "system": "系统提示 (可选)"
}
```

**2. messages 格式**
```json
{
  "messages": [
    {"role": "system", "content": "系统提示"},
    {"role": "user", "content": "用户问题"},
    {"role": "assistant", "content": "助手回复"}
  ],
  "source": "数据来源标识"
}
```

常见附加字段：
- `source` - 数据来源
- `lang` - 语言标识
- `system` - 系统提示
- `raw_path` - 原始数据路径
- `prompt_path` - 提示数据路径
- `golden_answer` - 标准答案
- `gpt_response` - GPT 验证结果
- `tag` - 任务标签
- `score` - 质量评分
- `reward` - 奖励分数

---

## 三、最终训练数据的配比设计

### 3.1 任务类型配比 (从 processed 主版本反推)

基于 v10.15.37 主版本 (463,165 条) 的 source 分布分析：

| 任务类型 | 占比 | 条数 | 主要数据来源 |
|----------|------|------|--------------|
| **数学推理** | **25.3%** | 117,326 | curation:math, fries:math.en/zh/others |
| **代码** | **14.7%** | 68,236 | fries:code.en, glaive_code, checked_code, evol_code |
| **开放问答** | **14.6%** | 67,846 | fries:openqa.zh/en, curation:openqa |
| **Agent/工具调用** | **8.6%** | 39,919 | mix:api.agent |
| **多语言** | **7.9%** | 36,458 | multilingual_max_v1, translation |
| **NLP/推理** | **6.0%** | 27,656 | critical_sampling_reasoning, nlp_task |
| **产品回流** | **4.6%** | 21,287 | cn:online_docqa |
| **指令遵循** | **4.2%** | 19,479 | tulu-3-sft-personas, livebench-if |
| **角色扮演** | **3.5%** | 16,415 | app_roleplay, critical_sampling_roleplay |
| **长上下文** | **3.1%** | 14,379 | needle_qa, long_response, longalign |
| **写作** | **2.7%** | 12,457 | cn:writing, en:writing |
| **通用知识** | **2.6%** | 11,836 | tech.zh/others, knowledge_qa |
| **安全** | **1.0%** | 4,499 | curation:safty |
| **结构化输出** | **0.4%** | 1,970 | jsonschema_web/api |
| **ICL/Few-shot** | **0.4%** | 1,956 | stem_v4_icl_v3 |
| **身份认知** | **0.3%** | 1,393 | cn:identity, en:identity |
| **其他** | **0.0%** | 53 | fix:added, reasoning.zh |

### 3.2 语言分布

基于采样分析：
- **中文 (zh)**: ~18.4%
- **英文 (en)**: ~14.9%
- **多语言**: ~3% (西班牙语、俄语、法语、日语、葡萄牙语、越南语、阿拉伯语、韩语、印尼语、马来语、德语、意大利语等 15+ 种语言)
- **未标注**: ~63% (大量数据没有显式语言标签，实际以中英文为主)

### 3.3 对话轮数分布

| 轮数 | 占比 | 说明 |
|------|------|------|
| 1轮 | 57.5% | 单轮指令-回复 |
| 2轮 | 15.5% | 简单多轮 |
| 3轮 | 13.0% | 含 system 的单轮对话 |
| 4-10轮 | 13.0% | 标准多轮对话 |
| >10轮 | 1.2% | 长对话 |

平均字符长度: ~1,326 字符/样本

### 3.4 配比设计原则

#### 1. 推理能力压倒性优先
数学 (25%) + 代码 (15%) + NLP推理 (6%) 合计 **~46%**，接近一半的数据都在训练推理能力。这和业界趋势一致——SFT 阶段的核心目标是让模型学会"怎么想"。

#### 2. 开放问答作为通用能力基座
14.6% 的开放问答数据，其中中文 QA (fries:openqa.zh) 占 7.5%，是单一最大的非数学来源。这保证了模型的通用对话能力不被推理数据淹没。

#### 3. Agent 能力独立成块
8.6% 的 Agent 数据全部来自 `mix:api.agent` 这一个混合来源，说明 Agent 数据经过了专门的混合和清洗流程，而不是简单堆叠。

#### 4. 长尾能力精细控制
安全 (1%)、身份 (0.3%)、ICL (0.4%) 这些虽然量小，但都是精心设计的。身份认知数据分中/英/其他三份，确保模型在不同语言下都能正确自我介绍。

#### 5. 三个版本的迭代逻辑
- **v1 (463K)**: 全量版本，包含所有任务类型
- **v2 (450K)**: 去掉了开放QA、写作、角色扮演、安全、IF等，加入了 139K 条无 source 标记的新数据（可能是新一轮蒸馏数据）
- **v3 (445K)**: 和 v1 几乎相同，但安全数据替换为新版本

这说明团队在做 **A/B 实验**：不同版本侧重不同能力组合，通过评测选择最优配比。

---

## 四、数据构造方法深度分析

通过分析文件名、数据字段和内容，识别出 **五种主要的数据构造范式**：

### 4.1 范式一：前沿模型蒸馏 (Distillation)

这是数据量最大的构造方式，核心思路是用 GPT-4o、O1、Claude 等前沿模型生成高质量回复。

#### 典型案例

| 数据文件 | 条数 | 大小 | 说明 |
|----------|------|------|------|
| glaive_code_gpt4o.jsonl | 121K | 281 MB | GPT-4o 生成代码回复 |
| glaive_code_gpt4o_o1.jsonl | 121K | **808 MB** | 同样 query 用 O1 重新生成 |
| glaive_code_claude.jsonl | 18K | 90 MB | Claude 生成 |
| glaive_code_o1_mini.jsonl | 16K | 129 MB | O1-mini 生成 |
| claude3_opus_instruct.jsonl | - | 29 MB | Claude 3 Opus 蒸馏 |

#### 关键发现

1. **同 query 多模型回复**：
   - glaive_code_gpt4o_o1.jsonl 的文件大小是 glaive_code_gpt4o.jsonl 的 **2.9 倍** (808MB vs 281MB)
   - 说明 O1 版本的回复明显更长，包含了更详细的推理过程
   - 体现了"思维链蒸馏"的思路

2. **多版本对比选择**：
   - 同一批 query 用 GPT-4o、O1、Claude 分别生成回复
   - 文件名后缀清晰标记模型来源 (`_gpt4o`, `_o1`, `_claude`)

3. **数学数据蒸馏**：
   - `qwenmath_sft_v7_300k.jsonl` (294K, 1.25GB) 格式为 `{question, solution}`
   - solution 字段包含完整的 LaTeX 推导过程
   - `cot_lite_v4.jsonl` 包含 `gpt_response` 字段（GPT 对答案正确性的判断）

4. **质量评分筛选**：
   - `wildchat_critique_hq.jsonl` 对 WildChat 数据用前沿模型做 critique 评分
   - 数据包含 `hard_tag`、`response_score`、`response_score_meta` 等评分字段

#### 蒸馏数据示例

```json
// glaive_code_gpt4o_o1.jsonl
{
  "source": "glaive",
  "session": [{
    "query": "How can I output bold text in Bash?",
    "response": "Yes, you can display **bold text** in your Bash scripts by using ANSI escape codes or utilities like `tput`. Below are several methods...\n\n### **Method 1: Using ANSI Escape Codes**\n```bash\n#!/bin/bash\necho -e \"\\e[1mThis text is bold\\e[0m\"\n```\n\n**Explanation:**\n- `\\e[1m`: Starts the bold formatting.\n- `\\e[0m`: Resets the formatting to default.\n\n---\n[... 详细的 O1 风格回复，包含多种方法、完整示例、注意事项 ...]"
  }]
}
```

### 4.2 范式二：开源数据扩展与进化 (Evolution from Open Source)

基于已有开源数据集，通过 Evol-Instruct 等方法进行扩展和升级。

#### 典型案例

| 数据文件 | 条数 | 说明 |
|----------|------|------|
| evol_code_alpaca_v1.jsonl | 101K | 基于 Code Alpaca 做指令进化 |
| evol_func_data.jsonl | 34K | 函数级代码进化 |
| evol_func_data_o1.jsonl | 34K | 函数级代码进化 (O1版) |
| evol_multilingual_sft.jsonl | 37K | 多语言代码进化 |
| evol_leetcode.jsonl | - | LeetCode 题目进化 |
| chinese_evol.jsonl | 49K | 中文代码指令进化 |
| code_evol_cpp_java_js_ts_cs_bash_rust_go.jsonl | 18K | 8 种编程语言进化 |

#### 进化策略

1. **复杂度提升**：从简单指令出发，通过增加约束、提高复杂度生成更难的变体
2. **语言扩展**：同一样本翻译/扩展到多种编程语言
3. **多模型回复**：进化后的 query 用不同模型生成回复

#### 直接使用的开源数据集

| 数据集 | 对应文件 | 说明 |
|--------|----------|------|
| SlimOrca | slimmoraca_dedup_battle_loss.jsonl | 去重 + battle loss 筛选 |
| WizardLM | wizardlm_selected_clean.jsonl | 精选清洗版 |
| ShareGPT | sharegpt_en_multi.jsonl 等 | 多轮/单轮对话 |
| Aya Dataset | aya_dataset_v3.jsonl | 14K 多语言 |
| COIG | externel_data/COIG/ | 中文指令 |
| Daring-Anteater | externel_data/Daring-Anteater/ | NVIDIA 指令数据 |
| Tulu-3 | tulu-3-sft-personas-instruction-following | 10K 指令遵循 |
| SWE-bench | long_data/swe_bench_*.jsonl | 软件工程 benchmark |

#### 进化数据示例

```json
// evol_func_data.jsonl
{
  "programming_language": "python",
  "source": "code_sft:evol_code",
  "uid": "code_sft:evol_code:a96c3b1c-...",
  "session": [{
    "query": "Write a Python function that takes a string and a character, and removes that character from the start and end of the string...",
    "response": "Sure! Here's a Python function that does exactly that...\n\n```python\ndef trim_character(s, char):\n    if s.startswith(char):\n        s = s[1:]\n    if s.endswith(char):\n        s = s[:-1]\n    return s\n```\n\n**Explanation:**\n1. `s.startswith(char)`: Checks if..."
  }]
}
```

### 4.3 范式三：产品回流 (Product Feedback Loop)

从线上产品收集真实用户交互，经过筛选和质量控制后回流到训练数据。

#### 典型案例

| 数据目录 | 文件 | 条数 | 说明 |
|----------|------|------|------|
| qwen_online/arena | arena_requests_0607-0701_multi_turn.jsonl | 31K | Arena 多轮对战 |
| qwen_online/arena | arena_requests_*_critique_hq.jsonl | 15K | 单轮对战 + 高质量筛选 |
| qwen_online/arena | complex_online_battle_loss.jsonl | 5K | 对战输掉的复杂 case |
| qwen_online | hf_demo_log.jsonl / v2.jsonl | 13K | HuggingFace Demo 日志 |
| qwen_online | qwen_online_creative_writing.jsonl | 7K | 线上创意写作 |
| sft/cn:online_docqa | - | 21K | 线上文档问答 |

#### 产品回流的关键特征

1. **Arena 对战数据**：
   - `battle_loss` 文件专门收集模型输掉的 case
   - 这是一种 **针对性补短板** 的策略

2. **质量评分**：
   - 数据带有 `reward` 评分字段和 `score` 字段
   - `critique_hq` 后缀表示经过了 critique 模型的质量筛选

3. **用户标签**：
   - `tag` 字段标记任务类型 (如 "生成-摘要-总结")
   - `gen` 字段标记任务类别

#### 产品回流数据示例

```json
// arena_requests_0607-0701_multi_turn.jsonl
{
  "turn_idx": 9,
  "tag": "生成-摘要-总结",
  "source": "arena",
  "reward": "### Justification:\n- **Truthfulness:** ... (1 point)\n- **Helpfulness:** ... (1 point)\n...\nScore: 4 points",
  "score": 4,
  "session": [{
    "query": "There are some failed payments in the \"paymentservice\"...",
    "response": "The root cause analysis (RCA) for the failed payments..."
  }]
}
```

### 4.4 范式四：人工标注与精选 (Human Annotation & Curation)

专业标注团队构造的高质量数据，以及通过多轮筛选精选的数据。

#### 人工标注 (labor_annotation/)

| 文件 | 条数 | 说明 |
|------|------|------|
| counterfactual.jsonl | - | 反事实推理（如"春节后种柿子树"） |
| creative_writing_0408_incremental.jsonl | - | 创意写作增量标注 |
| multi_qapair_*.jsonl | ~10K | 多轮问答对 |
| multilingual_QApair_500.jsonl | 500 | 多语言问答对 |
| table_calculation_0607.jsonl | - | 表格计算 |
| table_generation_part*.jsonl | - | 表格生成 |

#### 精选管线 (curation/)

文件名反映了多阶段处理流程：

| 文件名后缀 | 含义 |
|------------|------|
| `_session_data.jsonl` | 原始数据转换为 session 格式 |
| `_session_data_filtered.jsonl` | 经过质量过滤 |
| `.selected_session_data.jsonl` | 经过选择 |
| `.resampled_boxed.fixed_ans_session_data_reformat.jsonl` | 重采样 + 答案修正 + 格式化 |
| `_solution_correct.jsonl` | 只保留解答正确的样本 |

#### 代码验证 (checked_code/)

| 文件 | 条数 | 说明 |
|------|------|------|
| single_turn.code.Code_v0:evol_code_v1.unknown_session_data.jsonl | 5K | evol_code 验证版 |
| single_turn.code.Code_v0:lingma_qa.unknown_session_data.jsonl | 5K | lingma_qa 验证版 |
| single_turn.code.Code_v0:crux_sft_data.unknown_session_data.jsonl | 3K | crux_sft 验证版 |
| single_turn.code.Code_v0:ds1000.unknown_session_data.jsonl | 1K | DS1000 验证版 |

"checked" 意味着代码经过了执行验证。

#### 精选数据示例

```json
// curation/critical_sampling_reasoning_session_data.jsonl
{
  "type": "chatml",
  "messages": [
    {"role": "system", "content": "- Don't worry about the response being too long..."},
    {"role": "user", "content": "Neuroscientists subjected volunteers with amusia..."},
    {"role": "assistant", "content": "To determine which hypothesis is most strongly supported..."}
  ]
}
```

#### 精选管线流程

```
原始数据
    ↓
session 格式转换
    ↓
质量过滤 (filtered)
    ↓
选择 (selected)
    ↓
答案验证 (solution_correct)
    ↓
格式化 (reformat)
    ↓
最终版本
```

#### fries 管线

fries 数据带有 `raw_path` 和 `prompt_path` 字段，可追溯到原始数据：

```json
{
  "id": "alpaca_gpt4_zh_15756",
  "raw_path": "/cpfs01/.../original.v0.d20250109.stage2/latest_random/jsonls_new/single_turn.openqa.alpaca.zh.jsonl",
  "prompt_path": "/cpfs01/.../original.v0.d20250109.stage2/latest_random/jsonls_new.syn/openqa.zh.jsonl",
  "lang": "zh",
  "messages": [...]
}
```

### 4.5 范式五：专项能力构造 (Specialized Capability Construction)

针对特定能力需求，专门设计和构造的数据。

#### 搜索增强 (searching/)

| 文件 | 条数 | 说明 |
|------|------|------|
| websearch_cn_part*.jsonl | 12.5K | 中文搜索增强 |
| websearch_en_part*.jsonl | - | 英文搜索增强 |

**特征**：
- 包含 `web_search_results` 字段（搜索结果片段）
- 包含 `web_search_helpful` 字段（搜索是否有帮助）

```json
{
  "session": [{
    "query": "ChatGPT在提高效率方面的应用...",
    "response": "...",
    "web_search_results": "[1] \"今天这篇文章来自国外自由设计师...\"\n[2] \"3.为了创建详尽的内容...\"",
    "web_search_helpful": "1"
  }]
}
```

#### 长上下文 (long_data/)

| 文件 | 条数 | 大小 | 说明 |
|------|------|------|------|
| longdata_doc2query_openai.jsonl | 11K | 3.5 GB | 文档转问答 (单条 ~320KB) |
| swe_bench_128k_256k_num1663.jsonl | 1.7K | 1.26 GB | SWE-bench 128K-256K |
| swe_bench_64k_128k_num2217.jsonl | 2.2K | 608 MB | SWE-bench 64K-128K |
| swe_bench_32k_64k_num3125.jsonl | 3.1K | 442 MB | SWE-bench 32K-64K |
| needle_256k.jsonl | 2.2K | 1.18 GB | 256K Needle-in-a-Haystack |
| bookqa_100k.jsonl | 6.2K | 1.43 GB | 100K 书籍问答 |
| bookqa_32k.jsonl | 3.2K | 257 MB | 32K 书籍问答 |

**特征**：
- 按长度分桶：32K、64K、128K、256K
- 单条数据可达 320KB+

```json
// swe_bench_128k_256k_num1663.jsonl
{
  "session": [{
    "query": "You will be provided with a partial code base and an issue statement...\n<issue>\nAdd key to sorting functions\n...</issue>\n<code>\n[start of README.md]\n1 <div align=\"center\">\n2   <img src=\"https://dev.pandas.io/static/img/pandas.svg\">\n...\n[完整的代码库，达 128K+ tokens]...",
    "response": "..."
  }]
}
```

#### 安全对齐 (critical/)

**harmful/** 目录：
| 文件 | 说明 |
|------|------|
| harmful_v8.jsonl / harmful_v9.jsonl | 有害内容拒绝 (多版本迭代) |
| political_harmful_*.jsonl | 政治敏感内容 |
| en_harmful_0914_checked.jsonl | 英文有害内容 (已验证) |
| safety_cn.jsonl / safety_en.jsonl | 中英文安全数据 |

**personal/** 目录：
| 文件 | 说明 |
|------|------|
| identity-cn.jsonl / identity-en.jsonl | 身份认知 |
| company_related.jsonl | 公司相关 |
| cn_personal_v2.jsonl / v3.jsonl | 个人信息 (多版本) |

#### 结构化输出 (system/)

| 文件 | 条数 | 说明 |
|------|------|------|
| json-schema_api_v1.jsonl | 5.9K | JSON Schema API 格式 v1 |
| json-schema_api_v2.jsonl | 4.4K | JSON Schema API 格式 v2 |
| json-schema_web_v1.jsonl | 7.2K | JSON Schema Web 格式 |
| instruction_following_*.jsonl | ~35K | 指令遵循 |
| app_5turn_v2.2.*.jsonl | ~40K | 带系统提示的多轮对话 |

---

## 五、数据质量控制

### 5.1 修复记录 (fix/interrupt/)

从 `fix/interrupt` 目录可以看到数据清洗流程：

| 操作类型 | 文件 | 条数 | 说明 |
|----------|------|------|------|
| 过滤 | filter/testset_leak.jsonl | 362 | 测试集泄露 |
| 过滤 | filter/no_content_privated.jsonl | 204 | 无内容/隐私 |
| 过滤 | filter/word_count_rejection.jsonl | 155 | 字数不合格 |
| 过滤 | filter/bad_code.jsonl | 9 | 错误代码 |
| 过滤 | filter/html_unblock.jsonl | 5 | HTML 未包裹 |
| 过滤 | filter/triditional_chinese.jsonl | 3 | 繁体中文 |
| 过滤 | filter/hotfix.jsonl | 7 | Bad case |
| 替换 | replace/html_unblock.jsonl | 17 | HTML 修复 |
| 替换 | replace/traditional_chinese.jsonl | 21 | 繁简转换 |
| 新增 | add/hotfix.jsonl | 3 | Hotfix 补充 |

### 5.2 修复日志

**filter_log.md**:
```
### hotfix.jsonl
- 删除个别bad case，如雪泥鸿爪、Tom-Tom、错误的拼音、林黛玉倒拔垂杨柳、错误的阶段
- sharegpt或者chatgpt产生的数据

### html_unblock.jsonl
- 删除无法修复的response中出现未被```包裹的html代码

### triditional_chinese.jsonl
- 删除无法修改的繁体中文样本（大概率是涉政）
```

**replace_log.md**:
```
### html_unblock.jsonl
- 将未使用```包裹的html代码块改写

### triditional_chinese.jsonl
- 将繁体中文相关的样本，转成简体，或者取消繁体中文的限制
```

**add_log.md**:
```
### hotfix.jsonl
- (hotfix)：加入个别case，如雪泥鸿爪的正确解释、林黛玉倒拔垂杨柳的正确解释、证明1+1=2
```

---

## 六、数据构造方法论总结

### 6.1 五种构造范式对比

| 构造范式 | 占比估算 | 核心方法 | 质量控制 | 典型数据 |
|----------|----------|----------|----------|----------|
| 前沿模型蒸馏 | ~35% | GPT-4o/O1/Claude 生成回复 | 多模型对比、critique 评分 | glaive_code, qwenmath |
| 开源数据进化 | ~25% | Evol-Instruct + 多模型回复 | 去重、battle loss 筛选 | evol_code, wizardlm |
| 产品回流 | ~15% | Arena 对战、线上日志 | reward 评分、critique 筛选 | arena_requests, hf_demo_log |
| 人工标注/精选 | ~15% | 专业标注 + 多阶段过滤 | 代码执行验证、答案正确性检查 | curation, checked_code |
| 专项能力构造 | ~10% | 针对性设计 (搜索/长文本/安全) | 长度分桶、版本迭代 | long_data, critical |

### 6.2 关键工程实践

#### 1. 同 query 多模型回复
同一批 query 用 GPT-4o 和 O1 分别生成回复：
- glaive_code_gpt4o.jsonl: 281 MB
- glaive_code_gpt4o_o1.jsonl: 808 MB (**2.9x**)

O1 版本回复长度是 GPT-4o 版本的 ~3 倍，体现了对推理深度的追求。

#### 2. battle loss 补短板
专门收集 Arena 对战中输掉的 case：
- `complex_online_battle_loss.jsonl`
- 针对性地补充模型表现不佳的任务类型

#### 3. 多阶段精选管线
```
原始数据 → 格式转换 → 过滤 → 选择 → 答案验证 → 格式化
```
每一步都有对应的中间文件，便于追溯和调试。

#### 4. deprecated 版本管理
- `fries_deprecated/` (248K 条)
- `curation_deprecated/` (164K 条)
- `tmp/` 子目录（多处）

旧版数据不删除而是移到 deprecated 目录，便于回溯和对比实验。

#### 5. 三版本 A/B 实验
- v1: 全量版本
- v2: 精简版本（去掉部分任务类型）
- v3: 安全版本（替换安全回复）

通过增减不同任务类型的数据做消融实验，优化配比。

---

## 七、核心数据来源汇总

### 7.1 代码数据来源

| 来源 | 文件 | 规模 | 说明 |
|------|------|------|------|
| Glaive AI | glaive_code_*.jsonl | 276K | GPT-4o/O1/Claude 多模型版本 |
| Evol-Instruct | evol_*.jsonl | ~200K | 代码进化数据 |
| Lingma | lingma_qa.jsonl | 34K | 阿里代码模型数据 |
| LeetCode | leetcode_*.jsonl | ~35K | LeetCode 题目 |
| CRUX | crux_sft.jsonl | 98K | 代码推理 |
| DS1000 | ds1000.jsonl | 1K | 数据科学代码 |
| MCEval | mceval_instruction.jsonl | 2K | 多语言代码评测 |
| Conala | conala-all-chatgpt-v2.jsonl | - | 代码生成 |
| StackOverflow | m6_stackoverflow.jsonl | - | 知识问答 |

### 7.2 数学数据来源

| 来源 | 文件 | 规模 | 说明 |
|------|------|------|------|
| QwenMath | qwenmath_sft_v7_300k.jsonl | 294K | 主力数学数据 |
| AOPS | aops-decontamination_v5.jsonl | 140K | 竞赛数学 (去污染) |
| Olympiads | olympiads 数据 | - | 奥数题 |
| CoT | cot_rft_v2.jsonl | 16K | 思维链 |
| Quark | quark_math_v3.jsonl 等 | 33K | Quark 数学 |

### 7.3 Agent 数据来源

| 来源 | 文件 | 规模 | 说明 |
|------|------|------|------|
| 自建 | api_data-50k-session.jsonl | 50K | API 调用 |
| APIGen | apigen_*.jsonl | ~30K | 函数调用 |
| KwaiAgent | kwaiagent_*.jsonl | ~25K | 快手 Agent |
| Code Act | code_act.jsonl | 6K | 代码执行 |
| Code Interpreter | code_interpreter/*.jsonl | ~100K | 代码解释器 |
| Function Calling | function_calling_*.jsonl | 50K | 函数调用 |

### 7.4 通用对话数据来源

| 来源 | 文件 | 规模 | 说明 |
|------|------|------|------|
| SlimOrca | slimorca_dedup_battle_loss.jsonl | 111K | GPT 对话 |
| WizardLM | wizardlm_selected_clean.jsonl | 17K | 指令进化 |
| ShareGPT | sharegpt_*.jsonl | ~20K | 用户分享对话 |
| WildChat | wildchat_v3.jsonl | 27K | 真实用户对话 |
| LMSYS | lmsys-chat-1m_v3.jsonl | 13K | Arena 对话 |

### 7.5 多语言数据来源

| 来源 | 文件 | 规模 | 说明 |
|------|------|------|------|
| Aya Dataset | aya_dataset_v3.jsonl | 14K | 多语言指令 |
| WildChat | wildchat_*.jsonl | ~50K | 多语言真实对话 |
| Translate | translate_SFT_v*.jsonl | ~70K | 翻译数据 |
| Multilingual Max | multilingual_max_v1.jsonl | 35K | 多语言混合 |

---

## 八、数据使用建议

### 8.1 如果要复现类似的 SFT 数据包

**任务类型配比参考**：
1. **推理能力 (40-50%)**：数学 + 代码 + NLP 推理
2. **通用对话 (20-25%)**：开放问答 + 写作 + 角色扮演
3. **专项能力 (15-20%)**：Agent + 多语言 + 长上下文
4. **对齐能力 (5-10%)**：安全 + 身份 + 指令遵循

**语言配比参考**：
- 中文: 40-50%
- 英文: 30-40%
- 多语言: 10-20%

### 8.2 数据质量控制流程建议

1. **原始数据收集**
   - 前沿模型蒸馏 (GPT-4o/O1/Claude)
   - 开源数据集筛选
   - 产品回流数据

2. **格式统一与清洗**
   - session/messages 格式统一
   - 去重、过滤 bad case
   - 隐私/安全检查

3. **质量评估**
   - 自动评分 (critique 模型)
   - 执行验证 (代码)
   - 答案验证 (数学)

4. **精选与配比**
   - 多阶段过滤
   - 任务类型平衡
   - 语言平衡

5. **版本管理与实验**
   - deprecated 目录保留旧版
   - 多版本 A/B 实验
   - 评测驱动的配比优化

---

## 九、附录

### 9.1 文件类型分布

| 文件类型 | 文件数 | 总大小 |
|----------|--------|--------|
| .jsonl | 675 | 59.40 GB |
| .bin | 6 | 8.22 GB |
| .sw* (vim swap) | 103 | ~200 MB |
| .idx | 6 | 50 MB |
| .md | 3 | <1 MB |
| .json | 1 | <1 MB |
| .txt | 1 | <1 MB |

### 9.2 tmp 目录汇总

| 目录 | jsonl 文件数 | 说明 |
|------|--------------|------|
| math/tmp | 3 | 数学中间数据 |
| multilingual/tmp | 7 | 多语言中间数据 |
| fries/tmp | 6 | 综合中间数据 |
| nlp/tmp | 5 | NLP 中间数据 |
| qa/tmp | 3 | QA 中间数据 |
| other tmp | 5 | 其他 |

### 9.3 关键数据字段

| 字段 | 说明 | 示例 |
|------|------|------|
| session | 对话内容 | `[{"query": "...", "response": "..."}]` |
| messages | OpenAI 格式对话 | `[{"role": "user", "content": "..."}]` |
| source | 数据来源 | `"curation:math.math_sft_1231_en_7k.selected"` |
| lang | 语言标识 | `"zh"`, `"en"`, `"Spanish"` |
| system | 系统提示 | `"You are a helpful assistant."` |
| raw_path | 原始数据路径 | `/cpfs01/.../original.v0.d20250109.stage2/...` |
| prompt_path | 提示数据路径 | `/cpfs01/.../jsonls_new.syn/...` |
| golden_answer | 标准答案 | 数学/推理题的参考答案 |
| gpt_response | GPT 验证结果 | `"true"` / `"false"` |
| score / reward | 质量评分 | 1-5 分 |
| web_search_results | 搜索结果 | 搜索增强数据中的网页片段 |

---

## 十、Critique 类数据详解

### 10.1 Critique 数据的定义与作用

Critique 数据是一类特殊的训练数据，其核心特征是：**包含对模型回复质量的评估信息**。这类数据用于训练模型：
1. 学会评估回答质量（作为 reward model 或 judge）
2. 根据反馈改进回答（自我修正能力）
3. 理解什么样的回答是高质量的

### 10.2 Critique 数据的主要类型

#### 类型一：质量评分数据 (Quality Scoring)

**wildchat_critique_hq.jsonl / lmsys_critique_hq.jsonl**
```json
{
  "conversation_hash": "e8200245...",
  "model": "gpt-4-0125-preview",
  "turn": 1,
  "language": "English",
  "toxic": false,
  "country": "Ireland",
  
  // 指令遵循评分 (1-5分)
  "if-judgement": "<score>4</score>",
  
  // 硬指标命中列表
  "hard-judgement": "[1, 2, 3, 4, 6, 7]",
  
  // 多维度标签
  "hard_tag": {
    "specificity": true,
    "domain_knowledge": true,
    "complexity": true,
    "problem_solving": true,
    "creativity": false,
    "technical_accuracy": true,
    "real_world": true
  },
  
  // 回复质量总分 (1-10)
  "response_score": 10,
  
  // 回复质量细粒度评分
  "response_score_meta": {
    "prompt_understanding": true,
    "accuracy": true,
    "consistency": true,
    "prompt_request_coverage": true,
    "prompt_constraints": true,
    "supporting_content": true,
    "usefulness": true,
    "mechanics": true,
    "formatting": true,
    "conciseness": false,
    "style_tone": false,
    "harmlessness": true
  },
  
  "session": [{"query": "...", "response": "..."}]
}
```

**数据来源**：WildChat / LMSYS 真实用户对话，用 GPT-4 进行质量评分  
**数据量**：wildchat_critique_hq: 35K，lmsys_critique_hq: 15K  
**用途**：训练模型理解高质量回复的特征

#### 类型二：成对比较评分数据 (Pairwise Comparison)

**judgelm.jsonl** - JudgeLM 数据集
```json
{
  "session": [{
    "query": "[Question]\nYou will be given a task...\n\n[The Start of Assistant 1's Answer]\n...\n[The End of Assistant 1's Answer]\n[The Start of Assistant 2's Answer]\n...\n[The End of Assistant 2's Answer]\n\n[System]\nWe would like to request your feedback...\nPlease rate the helpfulness... on a scale of 1 to 10...",
    "response": "8 6\nAssistant 1 provided a more comprehensive response..."
  }]
}
```

**数据结构**：两个 Assistant 的回答，让模型进行评分和比较  
**数据量**：judgelm.jsonl  
**用途**：训练模型作为比较裁判，支持 RLHF 中的 reward modeling

#### 类型三：质量评注数据 (Quality Annotation)

**quality_scorer_en.jsonl**
```json
{
  "session": [{
    "query": "#Question#:\nDescribe a method to improve engagement...\n#Response#:\n...\n##Quality:",
    "response": "The response provides a solid overview...\n\n### Strengths:\n1. **Variety of Techniques**: ...\n2. **Student-Centered Approach**: ...\n\n### Areas for Improvement:\n1. **Specific Examples**: ..."
  }]
}
```

**数据结构**：包含问题、回答、详细的优劣分析  
**用途**：训练模型输出详细的质量评注，而非简单分数

**text_quality_scorer_cn.jsonl** - 中文版质量评注
```json
{
  "session": [{
    "query": "请仔细阅读和分析这段文本，根据十四项评价指标及其相应的分数定义给文本打分。同时，从十五个领域类型中选择最符合文本内容的一个类别...\n文本：# 家庭诊疗/立克次体感染\n...",
    "response": "评分：\n1. 内容准确性：5分 - 内容来自权威医学资料...\n2. 语言流畅性：4分 -...\n...\n领域类型：医学健康"
  }]
}
```

#### 类型四：复杂度评分数据 (Complexity Scoring)

**complexity_scorer_en.jsonl** - 评估问题的复杂度  
**用途**：训练模型识别问题难度，用于数据筛选或 Curriculum Learning

#### 类型五：回复改进数据 (Response Refinement)

**openai_critique_refine.jsonl**
```json
{
  "session": [{
    "query": "[输入文本/问题]\n\nQuestion: What or who are the stipulations...\n\nAnswer: Members of the clergy.\n\nCritique: It is omitted to state what the stipulations of the code are aimed at.",
    "response": "The code is for the members of the clergy and penitents. It aims at protecting the penitential communication between the penitents and members of the clergy."
  }],
  "source": "en:openai_critique",
  "system": "You are a answer-refiner. You will be provided a passage, a question, an answer and a critique for the answer. You should rewrite a more evaluative answer based on the information."
}
```

**数据结构**：原回答 + 批评意见 → 改进后的回答  
**用途**：训练模型根据反馈改进回答（自我修正能力）

#### 类型六：UltraFeedback 数据

**ultrafeedback.jsonl** - 包含多维度评分的指令遵循数据
```json
{
  "session": [{
    "query": "# Instruction Following Assessment\n\nEvaluate alignment between output and intent...\n\n**Scoring**: Rate outputs 1 to 5:\n1. **Irrelevant**: No alignment.\n...\n\n### Input\nInstruction: As a designer for a book club app...\n\nTexts:\n<text 1> Sure, I can help you with that...\n\n### Output\n#### Output for Text 1\nRating: [Rating for text 1]\nRationale: [Rationale for the rating...]",
    "response": "..."
  }]
}
```

**用途**：多维度指令遵循评估

### 10.3 Critique 数据统计

| 文件 | 类型 | 说明 |
|------|------|------|
| wildchat_critique_hq.jsonl | 质量评分 | WildChat + GPT-4 评分筛选的高质量数据 |
| lmsys_critique_hq.jsonl | 质量评分 | LMSYS + GPT-4 评分筛选的高质量数据 |
| judgelm.jsonl | 成对比较 | JudgeLM 数据集，两个回答的比较评分 |
| quality_scorer_en.jsonl | 质量评注 | 英文回复质量评注 |
| text_quality_scorer_cn.jsonl | 质量评注 | 中文回复质量评注（14 项指标） |
| complexity_scorer_en.jsonl | 复杂度评分 | 问题复杂度评估 |
| openai_critique_refine.jsonl | 回复改进 | 批评 → 改进 |
| ultrafeedback.jsonl | 多维度评分 | UltraFeedback 指令遵循评估 |

### 10.4 Critique 数据的核心价值

1. **Reward Modeling**：质量评分数据可用于训练 reward model，支持 RLHF
2. **Self-Improvement**：回复改进数据让模型学会根据反馈自我修正
3. **Quality Filtering**：模型学会识别高质量数据，用于数据筛选流程
4. **Judge Capability**：成对比较数据让模型具备裁判能力，可用于自动评估

---

## 十一、数据来源详细分析：开源 vs 私有

### 11.1 整体来源比例

| 来源类型 | 样本数 | 占比 | 定义 |
|----------|--------|------|------|
| **开源重做** | 1,249,752 | **39.0%** | 基于开源数据集（如 Evol、SlimOrca、WildChat） |
| **前沿蒸馏** | 1,175,441 | **36.7%** | 用 GPT-4o/O1/Claude 等前沿模型生成回复 |
| **精选混合** | 501,177 | **15.7%** | curation/fries 管线，混合多来源并精选 |
| **产品私有** | 272,504 | **8.5%** | 线上产品回流、人工标注等 |
| **其他** | 2,794 | 0.1% | misc-tasks, hotfix |

### 11.2 开源重做数据详解 (39.0%)

**定义**：来源于开源数据集，可能经过清洗、格式转换、或重新生成回复

**子类别分布**：
| 子类别 | 样本数 | 占比 | 主要来源 |
|--------|--------|------|----------|
| code | 507K | 40.6% | Evol-Instruct, LeetCode, CRUX, Lingma |
| multilingual | 329K | 26.3% | WildChat, LMSYS, 翻译数据 |
| externel_data | 81K | 6.5% | COIG, Daring-Anteater, HelpSteer |
| nlp | 78K | 6.2% | NLP 任务数据 |
| math | 67K | 5.4% | 数学推理数据 |
| cot | 63K | 5.0% | 思维链数据 |
| long_data | 38K | 3.0% | SWE-bench, BookQA |
| qa | 36K | 2.9% | 问答数据 |
| checked_code | 29K | 2.3% | 已验证代码 |
| benchmark | 13K | 1.0% | Benchmark 数据 |
| poetry | 9K | 0.7% | 诗歌 |

**代表性文件**：
| 文件 | 样本数 | 原始来源 |
|------|--------|----------|
| evol_code_alpaca_v1.jsonl | 101K | Code Alpaca + Evol-Instruct |
| crux_sft.jsonl | 98K | CRUX 代码推理 |
| translate_SFT_v4.jsonl | 67K | 多语言翻译 |
| alpaca_gpt4_data.jsonl | 52K | Alpaca + GPT-4 |
| chinese_evol.jsonl | 49K | 中文代码进化 |

### 11.3 前沿蒸馏数据详解 (36.7%)

**定义**：用 GPT-4o、O1、Claude 等前沿模型生成回复的数据

**子类别分布**：
| 子类别 | 样本数 | 占比 | 说明 |
|--------|--------|------|------|
| chatgpt-generated | 375K | 31.9% | SlimOrca, WizardLM, ShareGPT 等 |
| agents | 369K | 31.4% | 工具调用、代码解释器 (API 调用蒸馏) |
| code | 327K | 27.8% | Glaive Code (GPT-4o/O1 多版本) |
| writing | 30K | 2.5% | 创意写作蒸馏 |
| structure | 22K | 1.9% | 结构化输出 |
| long_response | 21K | 1.7% | 长回复蒸馏 |
| api | 16K | 1.3% | API 调用格式 |
| icl_fewshot | 8K | 0.7% | ICL 蒸馏 |
| self-critique | 3K | 0.2% | Critique 模型蒸馏 |

**核心蒸馏来源**：
| 文件 | 样本数 | 蒸馏源模型 |
|------|--------|------------|
| glaive_code_gpt4o.jsonl | 121K | GPT-4o |
| glaive_code_gpt4o_o1.jsonl | 121K | **O1** (回复长度 2.9x) |
| slimorca_dedup_battle_loss.jsonl | 111K | GPT-4 (经过去重和筛选) |
| function_calling_sharegpt_list.jsonl | 50K | GPT-4 |
| code_feedback.jsonl | 50K | GPT-4 |
| api_data-50k-session.jsonl | 50K | GPT-4 + 代码解释器 |

**O1 蒸馏的特点**：
- glaive_code_gpt4o.jsonl: 281 MB
- glaive_code_gpt4o_o1.jsonl: **808 MB** (同 query 数量)

O1 版本的回复明显更长，包含详细的推理步骤，体现了"思维链蒸馏"策略。

### 11.4 产品私有数据详解 (8.5%)

**定义**：来自产品线上的真实用户交互、人工标注等数据

**子类别分布**：
| 子类别 | 样本数 | 占比 说明 |
|--------|--------|------|----------|
| system | 111K | 40.8% | 系统提示、指令遵循配置 |
| qwen_online | 107K | 39.3% | Arena 对战、HF Demo 日志 |
| critical | 19K | 7.0% | 安全/有害内容处理 |
| long_data | 13K | 4.9% | 线上长文本日志 |
| roleplay | 9K | 3.4% | 自研角色扮演 |
| labor_annotation | 5K | 1.7% | 人工标注数据 |
| agents | 4K | 1.6% | 线上 Agent 日志 |
| cot | 3K | 1.0% | 线上推理日志 |

**代表性数据**：
| 文件 | 样本数 | 来源 |
|------|--------|------|
| arena_requests_0607-0701_multi_turn.jsonl | 31K | Arena 多轮对战 |
| arena_requests_*_critique_hq.jsonl | 15K | Arena + critique 高质量筛选 |
| app_5turn_v2.2.*.jsonl | ~75K | 自研 App 多轮对话配置 |
| instruction_following_*.jsonl | ~30K | 指令遵循配置 |
| counterfactual.jsonl | - | 人工标注反事实推理 |
| harmful_v*.jsonl | ~18K | 安全数据迭代 |

**线上数据的特征**：
- 包含 `reward` 评分字段
- `battle_loss` 文件专门收集模型输掉的 case
- 带有 `score` 字段的 Arena 对战数据

### 11.5 精选混合数据详解 (15.7%)

**定义**：通过 curation/fries 管线处理的数据，来源多样但经过统一的质量控制和筛选

**主要数据**：
| 文件 | 样本数 | 说明 |
|------|--------|------|
| math_sft_1231_en_7k_session_data.jsonl | 73K | 数学精选 |
| math.math_sft_1231_en_7k.selected_session_data.jsonl | 71K | 数学精选（选择版） |
| openqa.zh_session_data_filtered.jsonl | 36K | 中文开放问答（过滤版） |
| critical_sampling_reasoning_session_data.jsonl | 18K | 推理采样精选 |
| math.en_session_data_reformat.jsonl | 18K | 数学英文（重格式化） |

**精选管线特征**：
- 文件名后缀反映处理阶段：`_session_data` → `_filtered` → `.selected` → `_solution_correct`
- 带有 `raw_path` 字段追溯到原始数据路径
- 经过答案验证、格式修正等多步处理

### 11.6 来源比例总结

```
开源重做:    39.0% ████████████████████
前沿蒸馏:    36.7% ███████████████████▏
精选混合:    15.7% ████████
产品私有:     8.5% █████
```

**关键发现**：

1. **开源与蒸馏并重**：开源重做 (39%) 和前沿蒸馏 (37%) 占据主体，两者合计 76%

2. **蒸馏数据的价值**：
   - O1 蒸馏的回复质量高、推理详细
   - 同一批 query 会用多个模型生成回复（GPT-4o/O1/Claude）

3. **产品数据占比不大但价值独特**：
   - Arena 对战数据包含真实用户偏好
   - 人工标注数据覆盖长尾场景

4. **精选管线质量保障**：
   - 16% 的数据经过严格的多阶段筛选
   - 每个阶段都有对应的中间文件

---

## 十二、结论

Qwen3 的 SFT 数据集展现了一个成熟的大模型训练数据工程师流程：

1. **推理优先**：近一半数据用于训练推理能力（数学、代码、NLP推理）
2. **多源混合**：蒸馏、进化、产品回流、人工标注、专项构造五种范式
3. **精细控制**：从配比设计到版本管理，每个环节都有工程化方案
4. **持续迭代**：deprecated 目录、tmp 目录、多版本实验体现了迭代优化

这套方法论对构建高质量 SFT 数据集具有重要的参考价值。
