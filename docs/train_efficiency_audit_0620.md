# 训练效率审计 vs cann-recipes-train (2026-06-20)

参考 `cann-recipes-train/llm_rl/qwen3` + `.../rollout_optimize/README.md`,对比我们 RL rollout 配置。

## 结论速览
| 优化项 | CANN recipe | 我们 | 判断 |
|---|---|---|---|
| 图模式 enforce_eager=False | ✓ | ✓**已开** | 没落后 |
| cudagraph 多档位 capture_sizes | [16,32,64,128] | **[1,4,16,...,160] 11档已开** | 没落后(我们档位更细) |
| rollout rebalance(跨DP长尾均衡) | ✓ DP128,收益 57-62% | DP小(colocated 8卡) | **基本不适用** |
| max_num_seqs | 128 | **16** | ⚠️ 瓶颈 |
| gpu_memory_utilization | 0.87 | 0.55 | colocated 受限 |

## 关键发现
1. **图模式不是优化点**——已开(`enforce_eager=False` + 11 档 cudagraph),和 CANN 一致甚至档位更细。你的直觉对(单轮能开图),但我们早开了。
2. **rollout rebalance(CANN 的 57-62% 大招)对我们收益有限**:它解决的是 **DP128 跨 rank 长尾负载不均**(少数极长 response 拖慢整个 DP 组);我们是 **colocated 8 卡(CP4×TP2,rollout DP 很小)**,跨 rank 长尾问题轻得多,且要 patch `rollout_rebalance.py`。性价比低。
3. **真瓶颈 = `max_num_seqs=16` + colocated 显存**:每 step 有 128 个 rollout(batch16×n8),但 `max_num_seqs=16` 让 vLLM 一次只处理 16 个 → 串行多批。提高它受 **colocated KV cache 约束**(训练占 56/64GB,gpu_mem 只能给 rollout 0.55 → KV 空间小,放不下太多并发 seq)。

## 可执行建议(醒来验证,按性价比)
1. **低风险快验证:`max_num_seqs` 16→32**。看 `timing_s/gen` 降没降 + 显存会不会 OOM(colocated 紧)。若 KV 放得下,rollout 并发翻倍可能明显提速。成本:改一个 env,smoke 一步。
2. **已落地:n-gram spec-decode +13%**(保持)。
3. **根本解:训推分离**(rollout 独占显存 → max_num_seqs/gpu_mem 拉满)。但之前评估 `one_step_off_policy` bug 多;CANN 也是靠大规模 DP + 分离拿收益。我们 8 卡 colocated 是结构性约束。

## 你调研的两点回应
- "多轮上昇腾没搞定" → 我们是**单轮**(num_turns 是 think+answer 计数,非 tool-call 多轮),不受影响。
- "单轮可开图模式" → **已开**,没优化空间;真瓶颈是 colocated 的并发/显存,不是图模式。
