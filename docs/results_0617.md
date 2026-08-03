# Results log — 2026-06-17 night

Baselines (clean LCB v6): base 0.206 · SFT(l4hl-2000) 0.244 · RL step100 0.305 · **RL step200 0.313 (best)**.
Eval config: official_v6_20250201_20250531, max_tokens 30720, temp 0.7.

## R1 — aug-continue-SFT from step200  (task 6790 train, 6795 eval)
- **v6 = 0.2977** (vs step200 **0.313** → **−0.015, ~2 problems WORSE**).
- output_tokens mean **18208** (vs step200 much shorter) — long-reasoning aug data → longer CoT, NOT more passes.
- Data: 209 packed docs (3122 verified gemini-pro traces), 1 epoch, LR 1e-6, continue from step200 mcore.
- **Verdict: negative.** Bolting skill-SFT data onto the best RL checkpoint slightly degrades it.
  Consistent with "full-SFT after RL hurts the tuned policy" + small distribution-shifted data.
- **Caveat:** this is SFT-*after*-RL (the pure SFT base l4hl-2000 was deleted, so we continued from
  step200). It does NOT cleanly test "aug data as a fresh SFT stage" — only "don't graft it onto the RL model."
- Takeaway: capability gains here must come from **RL** (curriculum / hint), not from adding SFT on top.

## R2 — pure-721 curriculum RL from step200  (6773→6858)  — EVAL IN PROGRESS
- pod1 (6773) ran to **step40**, train critic/score 0.45→0.28 (declining as easy problems saturate → dead-easy).
- step40 eval submitted (6857, v5+v6); score waiter `bzasa5856`. Continuation 40→150 running (**6858**).
- Question: does gradient-efficiency alone beat 0.313?

## R3 — hint-curriculum RL from step200 (l3→l2→l1→none)  (6811)  — STAGE l3 RUNNING
- step34, **train score declining 0.335→0.18** (YELLOW FLAG: interpret via no-hint eval — could be
  frontier-shift, or policy strain from hinted distribution). Stage still l3; will fade l2→l1→none at pod boundaries.
- headline = none-stage (faded) final ckpt. Question: does scaffolding the dead-hard frontier move hard@v6?

### R3 update (0618 07:34): hint pod 6811 CRASHED
- vLLM **EngineDeadError** mid-rollout ~step34 (last ckpt step20). Likely longer L3-hinted prompts
  stress the rollout engine (data-dependent long-seq edge). Two yellow flags now: declining train
  score (0.335→0.18) + crash. Resubmitted ONCE (6860, resume from step20, stage l3) per rule 6.
- **Decision pending user**: if 6860 also crashes → stop hint line, don't keep burning pods; the
  hint-data RL may be unstable on this vLLM/CP4 config (would need redesign, not overnight).
- Did NOT eval the step20 hint ckpt (pre-fade, L3-only → no-hint eval uninterpretable).

## 跨实验关键发现(0618)
1. **从 step200 续训 = 逆风(长度漂移)**:R1(SFT)和 R2(RL)都"越训越长、不越准"。R2 到 step45:
   response 均长 9k→**13.2k**、训练截断率 **0.61**;R1 eval 生成 18k token。step200 已接近长度上限。
2. **训练 response cap=16k 在掐死硬题**:61% 的 RL rollout 撞 16k 上限被截断 → 模型看不到完整的长解
   → 硬题的长推理学不进去。这可能是 hard@3% 天花板的一个**直接机械原因**(不是纯能力,是长度预算)。
   注:eval 用 30720,训练只 16384 —— 训练/评测长度预算不一致。
3. **SFT-after-RL 掉分**(R1):别往 RL 调好的模型上再叠 SFT。
4. **hint 数据撑爆 rollout**(R3 vLLM 崩):加长提示 → 长序列 edge → 引擎挂。

## 下一步优化思路(候选,见对话/待定)
- T1 治长度漂移:overlong/长度惩罚 reward(DAPO 式)+ 训练 max_response 16k→24k+(看显存/CP)。
- T2 稳住并跑完 hint 课程(缩短 L3 提示、降并发)——唯一直攻 hard。
- T3 去污染审计(验证 0.313 是否虚高)+ 重建干净 SFT base(旧的被删)。
- T4 数据飞轮(expert iteration,新 session)。

## Live task IDs (morning 0618, updated)
6858 curric-continuation(train), 6857 curric-step40-eval, 6860 hint-curric-l3-retry(train).
Waiters: bzasa5856 (step40 eval score), bunh8cdmi (6858 pod-end), bmg7e0cxo (6860 pod-end).

- POPE step20 FAST eval (6958, status=任务失败) — from 

- POPE step20 FAST eval (6959, status=任务成功) — from logs/eval_pope-step20-fast_eval_20260618_212718.log
| pope-step20-fast | live_code_bench | mean_acc_pass@1 | official_v5_20240801_20250131 |    64 |   0.375 | default |
| pope-step20-fast | live_code_bench | mean_acc_pass@1 | official_v5_20240801_20250131 |    64 |   0.375 | default |
| pope-step20-fast | live_code_bench | mean_acc_pass@1 | official_v6_20250201_20250531 |    64 |  0.2188 | default |
| pope-step20-fast | live_code_bench | mean_acc_pass@1 | official_v6_20250201_20250531 |    64 |  0.2188 | default |

- pope step20 FAST eval (6959): v5=0.375 v6=0.2188  [FAST 64题子集+16k 口径,需对比 step200-fast 基准(6969),勿直接比全量 0.313]

- step200-fastbase (6969) FAST 基准: v5= v6= — POPE/curric 的 fast-v6 与此比才有意义

- pope step40 FAST eval (autopilot, pod 6973): v5=0.4219 v6=0.2031  [vs step200 0.313]

- pope step60 FAST eval (autopilot, pod 6985): v5=0.4062 v6=0.3125  [vs step200 0.313]

## 2026-06-20 重大诊断:v6 主瓶颈是 overthinking 截断(非能力)
step200 v6 @30720 (0.313, 41/131) 逐题拆 fail(用 usage.output_tokens,stop_reason 不可靠):
- fail 90 题: 67%(60)=@30720 打满写不完(overthinking); 33%(30)=写完真做错(p50 8480 tok)
- 全题 46% 打满; 打满 0/60 能 pass; 抽样 5/5 打满题烧满 token 自我怀疑、从没写到代码(但多摸到正解算法)
- 理论上界: 救回打满 → v6≈0.77
→ 之前 POPE/curric/蒸馏/aug 治"难题信号/能力",治错病;差异化方向=治收敛性(delta-pairwise / budget-forcing)

- POPE step60 全量 v6 (7047, headline) = 0.3435 vs step200 0.313

## 🎯 POPE step60 全量 v6 = 0.3435 (headline,破天花板)
- step200 全量 v6 = 0.313 (天花板) → POPE step60 = **0.3435 (+0.0305, +9.7%)**
- fast(0.3125)→全量(0.3435) 一致甚至更高; step20/40 低是早期适应,step60 显效(全量口径坐实)
- POPE(0.3435) > curriculum step40(0.3282, +0.015): POPE 目前最强破天花板线
- caveat: 0.3435 最终可信度待去污染审计(T3,对所有线一样); POPE 续训(7048)看 step80+ 能否更高
- 正交未治: v6 fail 67% 仍是 overthinking 截断 → delta-learning DPO 治它可在 0.3435 之上叠加

## 去污染审计(2026-06-20):破天花板结论可信
code_rl 训练池(POPE/curriculum 都用它)vs LCB v5/v6 评测:
- code_rl: **0/23652 重叠 (0.00%)** | variants: 0/763 (0%) | lcb_v13(distill,已弃): 5/328 (1.5%)
→ POPE 0.3435 / curriculum 0.3282 破天花板是真实提升,非数据泄漏虚高。code_rl_clean.parquet 删 0 行。

- DPO-full(治overthinking, full+SP=2, train-acc0.78) fast v6 = 0.2812  [fast 口径; vs step200-fast 0.2656 / POPE-step60-fast 0.3125]

## DPO delta-learning 结论(2026-06-21)
- DPO-full fast v6 = 0.2812 (vs step200-fast 0.2656 = +0.0156 有效但温和; vs POPE-step60 0.3125 偏低)
- full DPO train-acc 0.78 >> LoRA 0.44 → 全参才治得动 overthinking(行为级改变)
- 治 overthinking 方向验证有效但温和; 最有潜力=叠加到 POPE step60(正交); 待全量确认

## 训练效率:max_num_seqs 16→32 smoke(2026-06-21)
- max_num_seqs=32: timing_s/gen=558s, max_mem=55.2GB(不OOM,colocated 放得下 32 并发)
- vs POPE@16 gen ~800-1046s → 明显降(但 response 长度有噪声,clip 0.34 vs 0.5-0.6,需同数据严格对比坐实)
- 结论:max_num_seqs=16 是瓶颈,提到 32 可行+提速;建议未来 RL 采用 32,可再试 48/64

## ⚠️ POPE 续训卡在 step60(2026-06-21 凌晨)
- autopilot cont.count=7,反复从 step60 resume 被抢(集群挤),SAVE_FREQ=20 > pod 寿命 → 存不上 step80
- POPE step60 全量 v6=0.3435 已是确凿成果(够);step80 上限暂未达
- 醒来决断:① 降 SAVE_FREQ(需同步 autopilot 的 SAVE_FREQ=20)让续训保进度推 step80;② 或接受 step60,等集群空闲单独推;③ 当前 cont7(7117,step61)在跑,给它机会看能否到 step80

## POPE 续训止损决断(2026-06-21 10:25)
- autopilot 跑满 24h 退出; POPE 续训累计被抢 8 次(cont8), ckpt 始终停 step60, 集群结构性跑不动 step80
- 决断: 不重启自动续(止损), POPE 最终结论 = step60 全量 v6=0.3435(破天花板 +0.0305, 已确凿)
- cont8 当前在跑(step63), 给最后一搏: 到 step80→手动 eval 看 bonus; 被抢停→收尾
- step80 上限若要推: 等集群空闲 + 降 SAVE_FREQ(同步 autopilot) 单独做

## ✅ max_num_seqs 16→32 严格对比坐实(2026-06-21,同数据控噪声)
| max_num_seqs | clip | gen | step | mem |
| 16 | 0.289 | 805s | 1029s | 56.4GB |
| 32 | 0.313 | 540s | 763s | 55.3GB |
→ clip 可比下: gen −33%, step −26%, 不 OOM(显存还略低)。确认 max_num_seqs=16 是瓶颈,32 真实提速。
→ apply 主线: _launch_pope_rl.sh ROLLOUT_MAX_NUM_SEQS=32; cont8(已跑16)不打断让它到 step80,未来 RL 用 32。可试 48/64。

## ✅ 图模式(ACL graph)收益坐实(2026-06-21,同数据 max_num_seqs=16)
- 图(enforce_eager=False) gen=765s  vs  eager(True) gen=1375s,clip 0.30 vs 0.29 可比 → 图模式 gen −44%
- 我们 rollout 默认就开图(enforce_eager=False),已享受此收益;之前"图模式已开"判断对,现量化=−44%
- 训练效率两杠杆: 图模式 −44%(已开) + max_num_seqs16→32 −26%(已apply); 正交

## DPO 叠加 POPE 定论(2026-06-21):负面,DPO 收口
- DPO 叠加 POPE step60: fast v6 0.3125→0.25 (−0.0625,损害!) — over-optimization(margins 9.0 压 rejected 太狠,破坏 POPE 解题能力)
- DPO 线总结: 单独 from-step200 +0.016 温和; 叠加强 RL 模型有害 → delta learning 非有效加分路径
- 最终最优 = POPE step60 全量 v6=0.3435; DPO 不 apply

- pope-exp step10 FAST eval (autopilot, pod 7252): v5=0.4688 v6=0.2344  [vs step200 0.313]

- pope-exp step30 FAST eval (autopilot, pod 7296): v5=0.375 v6=0.2812  [vs step200 0.313]

- pope-exp step40 FAST eval (autopilot, pod 7300): v5=0.4219 v6=0.2812  [vs step200 0.313]

- pope-exp step50 FAST eval (autopilot, pod 7301): v5=0.4062 v6=0.25  [vs step200 0.313]

- pope-exp step60 FAST eval (autopilot, pod 7302): v5=0.4844 v6=0.2344  [vs step200 0.313]

- pope-exp step80 FAST eval (autopilot, pod 7315): v5=0.4375 v6=0.2031  [vs step200 0.313]

## 2026-06-23 — code_rl_reward function_call bug(我们引入的)+ 影响范围
**触发**:用户追问"桥给了参考解模型还打不对" → 做参考解 ceiling 对照,发现 dead-hard 参考解 0/30 过 harness。逐层定位:
- bug1:`_build_function_call_wrapper` 用 `json.loads` 吃 Python-repr 单引号输入(`['123567']`)→ 崩溃。修:`ast.literal_eval` 兜底。
- bug2:`print(_result)` 输出裸值 `254`,而期望是 list 包裹 `[254]` → 不匹配。修:`print([_result])`。
- bug3:字符串比较过严(`[True]` vs `[1]`,Python 里 True==1)→ 修:`_compare_structural`(两边 literal_eval 比对象)。
提交:`a2faf2c` 分支 `fix/coderl-reward-function-call`。
**影响**:function_call 题(~8% code_rl,dead 池 240/2845)此前**恒判 0**(就算答对)→ 训练死重 + 误标 dead-hard。stdin_stdout(92%)正常。
**关键血缘**:Pass@K / fast-v6 走**官方 evalscope LCB harness**,**完全不受此 bug 影响** → "54% 能力墙 / 30% 可捞" 战略结论不塌;POPE step60=0.3435(全量 v6 官方)也是干净的。
**但**:expanded-RL 的 flat 结果 = 死题稀释(learnable 59%→12%)+ 这个 reward bug 双重污染 → "难题学不会/RL 到顶" 的悲观判断**证据被污染,不可信**。
**清洗**:`deadhard_clean.parquet`(2605 纯 stdin_stdout)。240 function_call 假死要复活需修复后 harness 重跑 rollout(NPU)。
**教训**:手搓 reward 适配层必须先做"已知正确解过测例"的 ceiling 测试;我没做,一路误判到 expanded-RL 才暴露,且中途连犯多个诊断脚本错(串行/双重fence/参数误判)。

- armc step10 FAST eval (autopilot, pod 7367): v5=0.4844 v6=0.25  [vs step200 0.313]

- armb step10 FAST eval (autopilot, pod 7368): v5=0.3906 v6=0.2969  [vs step200 0.313]

- arma step10 FAST eval (autopilot, pod 7369): v5=0.4062 v6=0.25  [vs step200 0.313]

- armb step20 FAST eval (autopilot, pod 7378): v5=0.4531 v6=0.25  [vs step200 0.313]
