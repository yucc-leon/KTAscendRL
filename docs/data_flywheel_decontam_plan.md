# 数据飞轮 + 去污染:在不 hack 评测集的前提下持续提升 LCB 分数

**独立工作线**(2026-06-17 起)。本文件自包含,供**新 session** 直接执行。
**与主线隔离原则**:只用本文档约定的**独立数据目录 / 独立 EXP_NAME / 独立 pod**;审计部分是**只读**;不要改动主线在跑的东西(见末尾"隔离与共享资源")。

---

## 0. 背景(读这一段就够上手)

- 现状曲线(clean LCB v6):base 0.206 → SFT(l4hl-2000) 0.244 → RL step100 0.305 / step200 **0.313(最佳)**。hard@v6 卡在 ~3%,是天花板主因。
- 数据出处:
  - **RL 训练池** `data/code_rl/train.parquet` = 23652 题,来自 **code_contests(9954)+TACO(10388)+APPS(3310)**。
  - **增广 seed** `data/lcb_v13_distill/train.parquet` = 328 题,来自 **LCB v1–v3**(老题,≤2024-08)。
  - 增广产物:`data/augment_sft/aug_sft.jsonl`(3122 verified traces,gemini-3.1-pro)。
- **评测**:LCB **v5**(official_v5_20240801_20250131)+ **v6**(official_v6_20250201_20250531),held-out。
- 真命题(本线目标):**持续涨真分**,一阶靠**数据**(分布/难度/验证解/覆盖),不是换优化器。两件事:
  1. **不 hack** 的地基 = 去污染 + 诚实评测纪律;
  2. 持续涨分的引擎 = **数据飞轮(expert iteration / ReST‑EM)**。

---

## 1. Part A —— 去污染审计(先做,便宜,纯 CPU,验证现有分数是否虚高)

**风险**:TACO/APPS/code_contests 是老竞赛题集,LCB v5/v6 从 atcoder/leetcode/codeforces 策题——**训练池很可能本就含后来进 LCB 的题**。若重叠,0.313 里有背题成分 = 我们**无意中已在 hack**。

### 要查的重叠对
- `data/code_rl/train.parquet`(taco/apps/contests 23k)↔ LCB **v5 + v6**
- `data/lcb_v13_distill/train.parquet`(v1–3 seed 328)↔ LCB v5 + v6(v1-3 理论上时间不相交,但要确认)
- 增广变体 `data/lcb_v13_distill/variants_train.parquet`(763)↔ v5+v6(合成题,理论安全,抽查即可)

### LCB v5/v6 题面从哪取
- 评测走 EvalScope,LCB 题在其数据缓存里;先定位:`find / -path '*live_code_bench*' -name '*.jsonl' 2>/dev/null` 或看 `scripts/submit_eval_lcb_one_ckpt.sh` / `scripts/eval_livecodebench.sh` 里 LCB 数据路径与 subset 命名(official_v5_/_v6_)。
- 也可从 `data/livecodebench/code_generation_lite/`(v1-3 用的 test*.jsonl)同源结构找 v4/v5/v6 release 文件(按 `question_id`/`contest_date` 过滤时间窗)。

### 方法(三层,从严到松)
1. **精确**:归一化题面(去空白/大小写/markdown)后 hash 完全匹配;`question_id` / 题目标题 / 来源 URL 直接匹配。
2. **近重复**:MinHash/Jaccard(shingle=5-gram word)或 `datasketch` LSH,阈值 ~0.7;对高分对人工抽检。
3. **结构**:I/O 样例(public test inputs/outputs)指纹匹配——题面改写但样例相同 = 同题。

### 交付
- `data/decontam/contamination_report.md`:每个训练池对 v5/v6 的重叠率、命中清单、判定阈值。
- `data/decontam/code_rl_clean.parquet`:剔除命中后的干净 RL 池(供后续 honest 重训用)。
- 结论:现有 0.244/0.313 是否需要打折(用干净池重训一个对照点确认增益是否还在)。

### 脚手架
- 新写 `scripts/decontam_audit.py`(纯 pandas + datasketch,`verl-rl-train` env)。读 parquet 的题面:`code_rl` 是 nested `prompt[0]['content']`;`lcb_v13` 是 flat `prompt_str`。参考 `scripts/build_lcb_v13_for_distill.py` 解 LCB release 文件(public/private test 解码:`pickle.loads(zlib.decompress(base64.b64decode(priv)))`)。

---

## 2. Part B —— 诚实评测纪律(贯穿全程)

- **题源时间/来源与 v5/v6 不相交**:训练只用 ≤2024-07 的题(v5 起于 2024-08)或合成题或 Part A 清洗后的池。
- **绝不按 v5/v6 选 checkpoint**:留一个**冻结 dev held-out**(从干净老题里切,或 LCB v4 之类不参与汇报的窗)做模型选择;v5/v6 只在最终汇报跑一次。
- **eval 配置固定**:`LCB_MAX_TOKENS=30720 LCB_TEMPERATURE=0.7`,subset `official_v5_20240801_20250131,official_v6_20250201_20250531`(与历史一致,可比)。
- 每轮记录:v5、v6、hard 分桶、format-health、生成长度/截断率。

---

## 3. Part C —— 数据飞轮(expert iteration / ReST‑EM):持续涨分的引擎

> 一轮 = 取**不相交**题 → 当前模型采样 N 解 → 沙箱验证 → 留对的(SFT 正样本)、错的(偏好/hint 负样本)→ 前沿往更难推一档 → 重训(SFT 或 GRPO)→ 测冻结 held-out → 下一轮。

**为什么不是 hack**:题源与 v5/v6 隔离;模型用**自己**的可验证正确解自举,无外部标签泄漏;只要 Part A/B 守住,涨的是真能力。

### 每轮要素
1. **题池**(disjoint):干净 code_rl(Part A 后)+ 合成变体(`scripts/augment_variants.py`)+ 老 LCB v1-3。按当前 pass-rate 分频段。
2. **采样+验证**:复用沙箱 `http://127.0.0.1:8080/run_code` 与 `scripts/lcb_code_fence_reward.py`(`compute_score`,`max_cases`、`parallel`)。大 N、温度高一点,捞稀有成功。
3. **训练**:
   - 正样本 SFT:`scripts/sft_l1_qwen3_8b.sh`(env 可覆盖 `DATA_PREFIX/CKPT_LOAD_DIR/LR/TRAIN_ITERS`)。
   - 或直接 GRPO:`scripts/submit_code_rl_megatron.sh`(`CLUSTER_RUN=1`,题池换成本轮)。
   - 失败样本:偏好/hint(见 Part D,`docs/hint_curriculum_design.md` 已设计好)。
4. **前沿移动**:用 `scripts/build_curriculum_subset.py`(支持 `--emit-dead-hard`)重挖 pass-rate,把"刚够得着"的频段作为下一轮主体(动态课程,克服静态漂移)。
5. **评测**:冻结 held-out 选点,v5/v6 只最终跑。

### 收敛/停止
- 每轮 held-out 增益 < 噪声(~1 题)连续 2 轮 → 该题源榨干,需新题源或更强教师。

---

## 4. Part D —— 前沿定向数据(每轮质量)

针对模型**当前做不出的频段/题型**补数据(已有工具,直接复用):
- **强教师蒸馏**:`scripts/distill_codeRL_api.py` / `scripts/augment_multiapproach.py`(gemini-3.1-pro,两段式 + 沙箱验证)。
- **难度阶梯 / 脚手架**:`docs/hint_curriculum_design.md`(L3→L2→L1→none 退火;`scripts/gen_hints_for_hard.py` 出三档 hint;`scripts/build_hinted_curriculum.py` 烤进 prompt)。
- **变体扩题**:`scripts/augment_variants.py`(差分测试自验证)。
- **DeltaLearning(可选,你点名的)**:弱解配对做偏好——若数据飞轮的"失败样本"质量不够,这是补充信号源。

---

## 5. 资产 / 命令速查

- **env**:`/path/to/workspace/miniforge3/envs/verl-rl-train`(pandas/vllm0.17/数据)、`verl-megatron`(SFT/转换)。
- **教师网关**:`http://127.0.0.1:30131/v1/chat/completions`,key 在 `eval_results/.secrets/judge_api_key`。⚠️ **别用 `gemini-3.1-pro-preview`(太贵,2026-06-18 用户明确禁用)——需要教师时用便宜的 `gemini-3.1-flash-lite-preview`**。
- **⚠️ 代理坑**:`requests` 会被 `ALL_PROXY` 劫持到本地沙箱→503。所有数据生成进程必须 `env -u http_proxy -u https_proxy -u HTTP_PROXY -u HTTPS_PROXY -u ALL_PROXY -u all_proxy no_proxy=127.0.0.1,localhost,127.0.0.1 ...`(详见 memory/`coderl-ops-pitfalls.md`)。
- **沙箱**:`http://127.0.0.1:8080/run_code`(单 uvicorn;若 503 风暴先排除代理,再考虑重启:`cd SandboxFusion && nohup .../envs/sandbox/bin/python -m uvicorn sandbox.server.server:app --host 0.0.0.0 --port 8080 --log-level warning &`)。
- **tp 提交**(8 NPU):`tp task submit --name <n> --dc 19 --image 346 --cpu 64 --mem 512 --gpu 4 --replicas 1 --max-run-seconds <s> -y --cmd "bash /abs/path/script.sh"`。**cmd 必须用绝对路径**(相对路径秒挂无日志)。
- **eval**:`MODEL_PATH=<hf> MODEL_NAME=<n> LCB_SUBSETS=official_v5_20240801_20250131,official_v6_20250201_20250531 LCB_MAX_TOKENS=30720 LCB_TEMPERATURE=0.7 bash scripts/submit_eval_lcb_one_ckpt.sh`。
- **mcore↔HF**:HF→mcore `scripts/run_hf2mcore_qwen3_8b.sh`(注意 verl 存的 HF config 可能缺 `torch_dtype`,需 staging dir 补);mcore→HF `scripts/mcore2hf_sft_l1.sh`(自带 eos=151645 补丁)。
- **eos 坑**:verl auto-saved HF 的 `config.json` 会把 eos 退回 151643,eval/serve 前必须补回 **151645**。

---

## 6. 隔离与共享资源(别撞主线)

- **独立目录**:本线产物一律放 `data/decontam/`、`data/flywheel/`、`checkpoints/flywheel-*`、`logs/flywheel-*`;**不要**碰 `data/augment_sft`、`data/code_rl_hintcurric_*`、`checkpoints/cr8b-rl-curriculum-step200-0617`、`checkpoints/cr8b-augsft-*`、`models/rl_recovery_*`、`models/rl_step200-mcore-tp1pp2`(主线在用)。
- **独立 EXP_NAME / 任务名**(前缀 `flywheel-`)。
- **共享沙箱(:8080)**:主线 RL pod 用的是**各自 pod 内**的沙箱;本机 :8080 这个是数据生成用的。大批量采样验证前先确认没和别的数据生成进程抢(`ps aux|grep run_code` 不直接显示,看 `ps aux|grep -E 'augment|distill|gen_hints'`)。
- **共享教师网关**:并发别堆太高(12 worker 实测稳;有 429 重试兜底)。
- **NPU pod 是全所共享、排队**:`tp task list` 看占用,本线 pod 别和 6773 抢到饿死;训练便宜、eval(~2h/8NPU)是瓶颈,gate 后再跑 v5/v6。

---

## 7. 建议执行顺序

1. **Part A 去污染审计**(立刻,CPU,~30-60min)→ 报告 + 干净池。**这步结论可能改变整个项目对 0.313 的解读。**
2. 若有显著污染 → 用干净池重训一个对照 RL/SFT 点,确认真实增益。
3. 搭 **Part C 飞轮**最小闭环(1 轮:采样→验证→SFT→held-out),跑通再迭代。
4. Part D 在每轮按前沿缺口补数据。
5. 全程守 Part B 诚实纪律。

**第一条命令通常是**:定位 LCB v5/v6 题面文件 + 写 `scripts/decontam_audit.py`。
