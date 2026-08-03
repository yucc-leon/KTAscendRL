# 训推分离 + 全异步 (one_step_off / fully_async) — 进展与可恢复状态

**2026-06-18.** 目标:RL 训练 ~80% 时间在 rollout、且同步等 straggler(885s vs 平均 366s)。改成
train/inference 分离 + 异步,重叠生成与训练、并支持 partial_rollout(续跑式,不丢长响应)。

## ✅ 已验证(大命门已过)
- **单节点 8 NPU 切 4 训 + 4 推可行**;`hybrid_engine=False` + one_step_off_policy 在 Ascend 跑得起来。
- **CP2@16K 显存塞得下**(训练卡独占后,colocated 时的 OOM 不再):workers 全部起来了
  (AgentLoopWorker 生成 + RewardLoopWorker 奖励),即将进入第一个 train step。
- 框架原生支持(NPU CI 验证过):`verl/experimental/one_step_off_policy`、`fully_async_policy`
  (后者带 `async_training.partial_rollout=True`、`staleness_threshold`、`trigger_parameter_sync_step`)。

## 已建/已改
- `scripts/internal/code_rl_megatron_async.sh`:由 dense 复制 + 改:入口 `one_step_off_policy.main_ppo`、
  `--config-name=one_step_off_ppo_megatron_trainer.yaml`、**绝对 hydra.searchpath**、`hybrid_engine=False`、
  `rollout.checkpoint_engine.backend=hccl`、4训(TP2/CP2)+4推(TP2)pool。
- `scripts/submit_code_rl_megatron.sh`:8b 分支加 `ASYNC=1` 路由。
- `scripts/_launch_async_smoke.sh`:3 步 smoke(step200、16K)。
- verl 补丁(3 个真 bug):
  1. one_step_off yaml 的相对 searchpath → 启动脚本里用绝对 searchpath 覆盖。
  2. `verl/experimental/one_step_off_policy/main_ppo.py` `OneStepTaskRunner.run()`:加 `OmegaConf.create()`
     re-wrap(run_ppo 把 config 转成 dict 过 Ray,这里漏了 re-wrap,标准 TaskRunner 有)。
  3. `verl/utils/reward_score/prime_code/testing_util.py`:`from pyext import RuntimeModule` 改成可选
     (pyext 在 py3.11 装不上;PRIME scorer 我们不用)。

## ⛔ 当前拦路点(reward 接口)
async 的 `verl/experimental/reward_loop/reward_loop.py` 用自己的 reward 子系统,**没吃到我们的
`custom_reward_function`(lcb_code_fence_reward)**:
- `NotImplementedError: Reward function is not implemented for data_source='code_contests'`(走到了默认
  按 data_source 分发的 scorer,没用我们的自定义 reward)。
- `KeyError: 'inputs'`(reward_loop 的数据 schema 和我们 reward 的入参不一致)。
- 注:reward_loop **理论上支持** custom_reward_function(`_migrate` line 56-59 把
  `config.custom_reward_function` → `config.reward.custom_reward_function`;docstring 说"提供则直接用")。
  需要查 `load_reward_manager` 为何没用上 + RewardLoopWorker.compute_score_batch 期望的 'inputs' schema,
  把 lcb_code_fence_reward 适配进去(可能要调 reward.reward_manager.name / 入参签名)。

## 下一步(恢复点)
1. 读 `verl/trainer/ppo/reward.py: load_reward_manager` + `reward_loop.py compute_score_batch`(~line 133),
   搞清 custom reward 怎么被调、'inputs' 是啥 → 把我们的 reward 接进去(1-2 个 cycle)。
2. 跑通 3 步 smoke,拿 `timing_s/step`,对比 colocated ~1110-1240s/step(= 提速多少)。
3. Phase 2:换 `fully_async_main` + `partial_rollout=True` + `staleness_threshold`,拿真异步+续跑。

## 命令
`tp task submit --name flo-async-smokeN --dc 19 --image 346 --cpu 64 --mem 512 --gpu 4 --replicas 1 \
  --max-run-seconds 3600 -y --cmd "bash /path/to/KTAscendRL/scripts/_launch_async_smoke.sh"`
log: `logs/flo-async-smoke-0618.log`。
