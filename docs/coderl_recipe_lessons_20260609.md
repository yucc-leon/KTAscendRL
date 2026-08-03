# CodeRL Recipe — Lessons Log (2026-06-09)

Testbed: **Qwen3-8B-Base** as a proxy for the real mission — a robust code(+agent) RL recipe that
fixes the code/agent degradation a colleague saw when SFT-ing Qwen3-30B-A3B on StepFun-Flash data
(everything improved *except* code/agent). Goal: get the pipeline working + show LCB v6 improvement,
transferable to another base and later fused with other tasks. Not aiming for instruct-level quality.

This log is the consolidated record for the final write-up. It supersedes scattered notes for this phase.
See also: `code_rl_failed_experiments.md` (older deprecated paths), `coderl_handoff_20260607.md`.

---

## 0. TL;DR

Two findings, one solid and one not-yet-proven:

**(A) SOLID — the eos fix revives GRPO's training signal.** After a long stretch where RL never improved,
RL from an **eos-fixed** L3-SFT checkpoint moves on the *train* objective:

| step | critic/score mean | response clip_ratio (16K truncation) |
|------|------------------|--------------------------------------|
| 1    | 0.129            | 0.789 |
| 2    | 0.327            | 0.516 |
| 8    | 0.292            | 0.570 |

train critic-score ↑ and truncation ↓. The change that converts "no signal" → "signal" is the
**eos_token_id fix** (§2). Steps 6-7 dipped (~0.10) then recovered — small-batch (16) noise, not instability.

**(B) NOT YET PROVEN — train gains did NOT transfer to LCB v6 at step15.** Clean v6 eval (2026-06-10):

| model | v6 |
|-------|-----|
| base | 0.206 |
| SFT iter1250 | 0.191 |
| **SFT iter2500** (RL start) | **0.229** |
| **RL step15** (from SFT-2500) | **0.2366** |

RL-step15 vs its actual start (SFT-2500) = **+0.0076 ≈ 1 problem on 131 = noise**. What actually moved v6
was **more SFT** (1250→2500: +0.038 ≈ 5 problems). **Caveat**: RL only ran **15 steps × batch 16 = ~240
prompts** before the 10h cap killed it — that is very little RL, so "step15 didn't transfer" means "15
steps isn't enough", NOT "RL doesn't work". A fair test needs many more steps. Open question for the user.

⚠️ Earlier in this log I prematurely called (A) a "v6 breakthrough" — corrected: (A) is a *training-signal*
fix; v6 improvement from RL is unproven. The clearest v6 lever so far is **SFT scaling/quality**.

---

## 1. The working recipe (current best-known-good)

- **Init**: `checkpoints/cr8b-l3-sft-hf-2500` — Qwen3-8B-Base SFT (MindSpeed-LLM) on code/math longCoT,
  iter 2500, mcore→HF, **eos_token_id patched to 151645** in `config.json`+`generation_config.json`.
- **RL**: verl-megatron, GRPO, `scripts/submit_code_rl_megatron.sh` → `internal/code_rl_megatron_dense.sh`.
- **Key knobs that matter** (env-overridable in the dense script):
  - `USE_KL_LOSS=False`, `KL_LOSS_COEF=0` — **no KL** (don't anchor to the non-terminating reference).
  - `CLIP_RATIO_HIGH=0.28` (clip_low 0.2) — DAPO-style asymmetric clip.
  - Soft/natural reward: `LCB_REWARD_REQUIRE_SINGLE_CODE_BLOCK=0`, `LCB_REWARD_FORMAT_SCORE=0`,
    `LCB_REWARD_BAD_FORMAT_SCORE=0`, `LCB_REWARD_FORBID_EXAMPLE_USAGE=0` (reward = `lcb_code_fence_reward.py`).
  - `MAX_RESPONSE_LENGTH=16384`, `TRAIN_CP=4` (context parallel — see §5), `ROLLOUT_N=8`,
    `TRAIN_BATCH_SIZE=16`, `ACTOR_PPO_MAX_TOKEN_LEN_PER_GPU=20480`, rollout `gpu_mem 0.6`, `max_num_seqs 16`.
  - Online wandb via `WANDB_PROXY` + `tracking.py` https_proxy plumbing.
- **Data**: `data/code_rl` (taco 10388 / code_contests 9954 / apps 3310), SandboxFusion `/run_code` reward.
- Current run: task **6296** (`cr8b-rl-l3sft-j3`), `EXP_NAME=cr8b-rl-from-l3sft-0609j3`,
  `VAL_BEFORE_TRAIN=False`, `SAVE_FREQ=TEST_FREQ=15`, 20h cap.

---

## 2. Root cause #1 — the eos_token_id bug (the prime mover)

**Symptom for months**: "RL doesn't improve LCB." **Actual mechanism**: RL never received a gradient.

- Model was SFT-trained to end turns with `<|im_end|>` (151645). The mcore→HF converter copied the
  **base** model's `eos_token_id=151643` (`<|endoftext|>`) into the HF config.
- At rollout, vLLM's stop token = 151643. The model emits `<|im_end|>` to stop, but it is **not** a stop
  token → generation runs to `max_len` → **~100% truncated → ~0 reward → every GRPO group is uniform-0 →
  advantage 0 → no gradient.** Training was a no-op.
- Fix: after convert, set `eos_token_id=151645` in both `config.json` and `generation_config.json`
  (baked into `scripts/mcore2hf_sft_l1.sh`).
- Evidence it was the cause: with eos fixed, the fraction that *does* terminate (now 20–48%) gets real
  reward and GRPO immediately moves (§0). Pre-fix rollout dumps showed 0/128 clean terminations.
- **Caveat (honesty)**: this run also changed reward (soft) and KL (off) vs past failures; no clean ablation
  was run. eos is the prime suspect because it is the only change that turns *zero* signal into signal;
  soft-reward and no-KL are amplifiers. An ablation (old eos, else identical → expect immediate death)
  would confirm, but was deprioritized in favor of the v6 eval.

**Action for the 30B pipeline**: ~~check the colleague's mcore→HF conversion for the same eos mismatch~~
**CHECKED 2026-06-11 — hypothesis REFUTED**: the colleague's 30B SFT HF conversions
(`/sharedata/sy/code/rl/model/Qwen3-30B-A3B-Base-sft-new-full-iter_*-hf`) have eos correct at all three
layers (config 151645, generation_config [151645,151643], tokenizer `<|im_end|>`). Their code/agent
degradation has a DIFFERENT cause — do not attribute it to the eos bug. The eos bug was OUR pipeline's
(convert_ckpt_v2 default), and remains real for us (and re-introduced by verl's auto-saved RL HF).

---

## 3. Root cause #2 — capability/fidelity gap, NOT a data-difficulty gap (corrected)

Diagnostics on the eos-fixed model still showed **~73–79% of code_rl rollouts hit the 16K cap**.
Reading the rollout dumps: the truncated outputs are **coherent reasoning that never converges** (not
degenerate repetition) — the model "thinks forever" on hard problems and never commits to code.

**Initial (WRONG) diagnosis**: "SFT data too easy". Corrected 2026-06-09 after the user pushed back and we
actually measured the data: the l3 SFT subset is **39% competitive/IO problems** (Codeforces-level — e.g.
"DZY loves chemistry", "Smart Beaver from ABBYY" are real Codeforces problems), 35% easy-func, 26% other.
The source StepFun corpus is **55% competitive**. So the SFT data is **NOT lacking hard problems**.

**Actual cause**: a capability/fidelity gap. On those same competitive problems the StepFun teacher
(Step-3.5-Flash, far stronger than 8B) reasons concisely — verified-trace p50 ≈ 2954 tokens. Our
Qwen3-8B-Base-SFT **cannot reproduce that concise hard-solving skill**: on equivalent code_rl problems it
flails for ~11.5K tokens and 60–80% never finish. SFT *showed* it concise hard solutions; the 8B couldn't
*internalize* the underlying solving ability. This is a model-strength + SFT-fidelity problem, not a data
gap. (User concurred: "大差不差".)

Note: also **partly inherent** — DeepCoder-14B truncated heavily at 16K too and only took off after
16K→32K. So 16K is partly a ceiling.

**Implication**: the lever is NOT "add hard data" (we have it). It is (a) **RL teaching convergence** —
which is working (§0, step1→2) — plus possibly (b) more/better SFT to internalize concise hard-solving, or
(c) longer budget. This **weakens the distillation rationale**: distillation was justified as "add hard
problems"; since hard problems are already present, task #7 is downgraded to an optional probe (does an
8B-followable, on-distribution teacher trace help more than the StepFun traces?), not the main line.
**Main line = RL from the eos-fixed SFT.**

---

## 4. SFT data — provenance & issues

- **Source**: `/sharedata/sy/data/Step-3.5-Flash-SFT/json/general/chunk_*.json` — the **StepFun
  Step-3.5-Flash SFT corpus**, i.e. the *same* data the colleague used for Qwen3-30B-A3B. Only a
  **"general"** split exists; there is **no dedicated code/agent split**. Our "code" data is the
  code-classified slice of general SFT (via StepFun's own `classify_tasks.py`). **It is NOT easy/generic**
  (corrected — see §3): the l3 subset is 39% competitive/IO (Codeforces-level), source is 55% competitive.
  The difficulty is there; the model just can't match the teacher's concise solving (§3).
- **Build**: `scripts/build_l1_codemath_subset.py` → `data/coderl_l3_codemath/l3.jsonl` (19093).
  Filters: exactly-2-turn, `reasoning_content` ≥ 300 chars, has ``` (code), total ≤ 50K chars.
  Merges StepFun's separate `reasoning_content` field into `<think>\n{rc}\n</think>\n\n{answer}` (MindSpeed
  ReasoningTemplate reads think from `content`, not a side field).
- **Issue flagged (revisit)**: the build **drops ALL multi-turn examples** (`if len(convs)!=2: continue`),
  ~27% of source, rather than the standard "keep multi-turn, train only last/all assistant turns". This is
  biased and wasteful — and the dropped multi-turn data likely contains the **agent-style** interactions we
  most want for the code/agent mission. Deprioritized for now (focus on score) but to be fixed.

---

## 5. Operational pitfalls (cost real time — don't repeat)

- **tp submit needs an explicit cd / absolute path**: a job CMD like `bash scripts/x.sh` runs from the
  container default CWD, not the repo → `No such file or directory`, pod fails in ~7s with **no log**.
  Always: `cd /path/to/KTAscendRL && ... bash <ABSOLUTE path>`.
- **Don't misread instant-fails as a "bad node"**: several 7s failures looked node-correlated but were the
  missing-cd bug + NPU-not-yet-released-after-cancel. A job that ran 1h then shows "Failed" may just be a
  manual stop. Check the actual error before blaming hardware.
- **CP4/DP1 forces offload ON**: CP4×TP2=8 → DP=1 → optimizer can't shard → full Adam (~48GB/card) → must
  `optimizer_offload=True`. "Turn off offload to go faster" is **not available** at this parallelism.
- **Colocated (hybrid_engine) is generation-bound**: ~80% of step time is rollout generation (gen 1240s of
  1539s step). The only large speedup is separated/async placement (gen↔train overlap) — not yet done.
- **16K needs CP4 on 8×NPU**; CP2 OOMs at step2–3 on activations. `max_memory_reserved ≈ 56/64GB` at CP4.
- **Monitor grep must be tight**: broad patterns (`HCCL|Error|CUDA|not supported|Killed`) match benign NPU
  INFO/Warning lines → false "crash" alarms. Match only true fatals (`Traceback`, `Error executing job`,
  `RuntimeError:`, `OutOfMemory`, `core dumped`, `Engine core ... failed`).
- **save_freq vs max-run-seconds**: at ~25min/step a 10h cap reaches only ~step23; `save_freq=50` would
  **never checkpoint**. Set save_freq within the runtime budget.
- **vLLM env split**: `verl-megatron` has vLLM 0.14 (no qwen3_5); `verl-rl-train` has vLLM 0.17 (supports
  Qwen3_5 / Qwen3_5Moe). Pick the env by model arch.

---

## 6. The thorough fix in progress — on-distribution verified distillation SFT (task #7)

- **Teacher**: `Qwen3_5_35B_A3B` (newest thinking MoE; served via verl-rl-train/vllm 0.17, 4×TP2,
  `KTASCEND_PATCH_MOE_RENORM=0` since that patch was for qwen3_moe). Qwen3-30B-A3B-**Instruct-2507** is
  non-thinking → unsuitable for longCoT distillation.
- **Pipeline** (`scripts/distill_codeRL_teacher.py` + `submit_distill_pilot.sh`): for each code_rl problem,
  sample N thinking traces at 16K → **drop finish_reason≠stop** (enforces termination discipline) → verify
  against SandboxFusion tests (reuse `lcb_code_fence_reward.compute_score`) → keep only all-passing →
  write SFT `conversations` jsonl. Doubles as a diagnostic (teacher's own termination/pass rate on these
  problems = "is 16K-within-budget solving achievable?").
- **Format gotcha (fixed)**: the chat template with `enable_thinking=True` **prefills `<think>\n`** into the
  prompt, so the completion only carries the closing `</think>`. Must **prepend `<think>\n`** to the saved
  assistant content to match the SFT format. (Script fixed; the pilot's early traces need this post-process.)
- Pilot v1: task **6295** (`distill_35b_pilot_0609c`), 255 problems × 4. Chain works, traces high quality.
  Results: teacher **termination_rate 0.76** (35B terminates within 16K far better than our 8B SFT's
  ~0.2-0.5); solved 46/255 = 18% (**a 3-4× underestimate** — see bug below); verified traces skew
  **short/easy** (tok-len p50 1137, p90 1938) → hard problems get truncated/unsolved, confirming the
  difficulty ceiling and the need for solution-conditioned distillation.
- **Verification bug (fixed in 6313)**: v1 verified with default **strict** extraction
  (`REQUIRE_SINGLE_CODE_BLOCK=True`, `FORBID_EXAMPLE_USAGE=True`) → **612/1020 gens rejected as
  `multiple_code_blocks` before tests ran** (reasoning models draft code in `<think>` then give the final
  block). Must verify with the SAME soft extraction as the RL reward
  (`LCB_REWARD_REQUIRE_SINGLE_CODE_BLOCK=0`, `LCB_REWARD_FORBID_EXAMPLE_USAGE=0`; take last block). Re-run =
  task **6313** (`distill_35b_pilot_0609d_soft`).
- **Filling the hard-problem gap (important)**: free-form verified distillation has a difficulty ceiling =
  the teacher's own solve rate — problems the 35B can't solve yield no trace and get dropped, re-biasing the
  SFT set toward mid-difficulty. Fix = two-stage:
  1. **Free-form + verify** (above) for problems the teacher solves.
  2. **Solution-conditioned distillation** for the hard tail the teacher fails: code_rl has a reference
     solution for **100%** of problems (1 each, all of taco/code_contests/apps). Feed the reference solution
     to the teacher and ask for a *terminating CoT that arrives at / explains it*, then re-verify against
     tests. This breaks the teacher-ability ceiling → correct+terminating traces at **any** difficulty.
     TODO: add a `--solution-conditioned` mode to `distill_codeRL_teacher.py`.
  - Difficulty proxy = `data_source` (code_contests hardest); finer labels recoverable from original
    TACO/APPS metadata if needed. Track yield by difficulty to confirm hard coverage.
- **Next RL stage levers** (after better SFT): DAPO **overlong masking/soft penalty**
  (`reward_model.reward_manager=dapo` + `overlong_buffer.{enable,len,penalty_factor}`; note our async
  agent-loop reward path needs the penalty applied at the right point) and **progressive 16K→24K→32K**.

---

## 7. Open items / to revisit

1. **Multi-turn data drop** (§4) — FIXED in L4 (multi-turn kept). Label masking VERIFIED 2026-06-11 by
   decoding packed labels: every user turn masked (-100), every assistant turn trained, neat-pack segment
   isolation correct. (Earlier assistant turns carry empty `<think>\n\n</think>` — official Qwen3
   multi-turn format, expected.)
2. **eos ablation** (§2) — optional confirmation that old eos kills RL with all else equal.
3. **Separated/async placement** (§5) — the real RL speedup; investigate verl-megatron support.
4. **v6 eval at RL step15** — the actual recipe validation (does 0.19 → up?). Baseline real v6 ≈ 0.206;
   official Qwen3-8B ≈ 0.42 (harness sound).
5. Sync the eos fix + these findings to the colleague's 30B pipeline.
6. **Increase train_batch_size** (currently 16): per-step critic score is very noisy (e.g. step6-7 dipped
   to ~0.10 then step8 recovered to 0.29 — batch variance, NOT instability; entropy/grad/clipfrac all
   stable). Larger batch reduces noise + steadier signal. Deferred — "先走通" first (get the pipeline
   end-to-end), then tune. Trade-off: larger batch = slower steps.

---

## 7b. SFT-scaling test (the proven v6 lever) — L4 dataset

The v6 eval showed SFT scaling is the one proven lever (SFT iter1250→2500: +0.038; RL@step15 flat).
Diagnosis: L3 SFT used only **~10% of available code data** (19093 of ~187K StepFun-general code examples)
and trained only **~2 epochs** (L3 packed=19093 docs, 1193 iters/epoch GBS16, iter2500=2.1ep — empirical
from the .idx; an earlier "10 epochs" estimate was wrong). v6 still rising at 2ep → train more/bigger.

**L4 dataset (built 2026-06-10, CPU-only):** `scripts/build_l4_codemath_full.py` → all 100 chunks, KEEPS
multi-turn (merges reasoning per assistant turn), no per-class cap. Result `data/coderl_l4_codemath_full/
l4.jsonl` = **186,889 examples** (118,915 code + 67,974 math; 2,664 multi-turn) — ~10× L3.
Preprocessed (sharegpt + pack + neat-pack, seq16K, `scripts/preprocess_l4_sft.sh`) → **57,404 packed docs
≈ 940M tokens (~14× L3's ~67M)**. Note L4 docs are densely packed full-16K (≈4.7× tokens/iter vs L3's
~1:1 unpacked docs), so iters are slower.

**LR finding (2026-06-10)**: our SFT used LR **1.25e-6**, but the colleague's 30B recipe (and the
qwen3 references) use **1.25e-5 (10×)** + GBS32. Our ultra-low "entropy-preserving" LR likely leaves SFT
**underfit** (loss plateaus ~0.6, "more training keeps helping"). This may be a bigger lever than data
quantity.

**L4 results so far (v6):**
| run | data | LR | GBS | iter | epoch | tokens | v6 |
|-----|------|----|----|------|-------|--------|-----|
| L3 SFT-2500 | 19K | 1.25e-6 | 16 | 2500 | 2.1 | 0.14B | 0.229 |
| 6348 L4 | 187K | 1.25e-6 | 16 | 1000 | 0.28 | 0.26B | **0.176** |
| 6396 L4-hl | 187K | 1.25e-5 | 32 | 500(pending) | 0.28 | 0.26B | (running) |

**Key correction**: token-count is NOT the right equalizer for SFT — **epochs/consolidation are**. L4-iter1000
is only 0.28 epoch (vs L3's 2.1) → severely underfit at LR 1.25e-6 (even below base 0.206 — early SFT
disrupts base before consolidating). So "more data hurts" is the WRONG read; "low-LR + big-data is
impractically slow to consolidate" (2 epochs of L4 ≈ 7000 iters, won't fit 10h cap) is the right read. This
sharpens the test: 6396 (10× LR) should consolidate in far fewer iters — if 6396-iter500 ≫ 0.176, LR was
the bottleneck.

**L4 SFT launch** `scripts/_launch_l4_sft.sh` (from base, GBS16 seq16K, LR 1.25e-6, TRAIN_ITERS 6000≈1.7ep,
save every 1000 → checkpoints to plot v6-vs-SFT-tokens). Submitted as task **6348** (queued). When
checkpoints land → eval v6 at each → see if the SFT-scaling curve keeps climbing toward instruct (0.42).
TODO when evaluating L4 ckpts: re-patch eos to 151645 if the converted-HF config reverts it (§5).

## 7b2. MAJOR FINDING (2026-06-12) — high-LR over-SFT breaks longCoT termination format

The L4 high-LR (1.25e-5) run's v6-vs-epoch curve is **non-monotonic and collapses**:
- iter1000 (0.56ep): v6 **0.214**, normal termination.
- iter3000 (1.67ep): interim n=4 eval shows **0/56 outputs emit `</think>`** — the model reasons 9-16K
  tokens and either hits the cap or ends the turn *inside* `<think>` without ever producing the answer
  block → extraction fails → acc ~0. Train loss meanwhile kept *improving* (0.43). Judgment eval on this
  ckpt aborted (pointless); peak-scan of iter2000/2500 submitted (task 6507) to locate where it broke.

**Peak-scan results (2026-06-12, task 6507)** — the full high-LR curve (single-run v6, ±0.035):
| epoch | iter | v6 | format |
|---|---|---|---|
| 0.56 | 1000 | 0.214 | healthy |
| **1.12** | **2000** | **0.2443 (best SFT point overall)** | healthy (~12.2K len) |
| 1.40 | 2500 | 0.2366 | healthy |
| 1.67 | 3000 | ~0 | **collapsed (0/56 close think)** |

The collapse is a **cliff between 1.4–1.67ep**, not a slope. Peak ≈ 1.1ep. iter2000 beats L3-2500 (0.229)
and base (0.206), though within single-run noise of L3. RL gate (≥0.23) triggered → **RL launched from
iter2000** (task 6514, EXP cr8b-rl-l4hl2000-0612, proven j3 config, SAVE/TEST_FREQ=10, 100 steps).

Also learned: platform `max-run-seconds` is apparently NOT enforced on dc19 (6396 ran 25h+ under a 10h
setting; SFT job hangs after "[after training is done]" and must be stopped manually).

Third arm queued: task 6510 `cr8b-l4-sft-5e6-0612` — StepFun-official LR (5e-6 **constant**, warmup 20
steps, GBS32, 2ep, ckpt every 600) after user surfaced the official report values; our two arms straddled
it (1.25e-6 = 1/4×, 1.25e-5 = 2.5×).

**Why this matters beyond our 8B**: this reproduces the colleague's mystery — "SFT improves everything
except code/agent" — as a *mechanism*: continued SFT on general-mixed data (their recipe: same corpus,
LR 1.25e-5, GBS32, multi-epoch) silently degrades the structured think→answer termination behavior that
code/agent tasks require, while loss and general tasks keep improving. Their 30B had no eos bug (§2) —
THIS could be the real cause. Verifiable on their 30B ckpts: check `</think>`-closure rate vs training
step on code prompts.

Implications for the recipe: (a) SFT has a format-health sweet spot — checkpoint selection must gate on
**termination/format metrics, not loss**; (b) high LR reaches the sweet spot faster but overshoots faster
too; (c) RL init should use the format-healthiest checkpoint (currently iter1000, 0.214), not the
lowest-loss one.

## 7b3. DECISIVE (2026-06-12) — the ceiling is DATA QUALITY, not truncation/budget/LR/quantity

Re-evaluated the best SFT ckpt (l4hl iter2000) at 30.7K budget (task 6536) to test whether 16K truncation
was hiding real ability:
- 16K: v6 0.244 (67% truncated) → 30.7K: v6 **0.252** (+0.008 = noise), while mean output **doubled
  12.2K→21.5K tokens**. Giving 2× budget bought 1 more problem. **Truncation is NOT the bottleneck** — the
  model isn't "almost finishing", it reasons longer and still gets it wrong.

**Conclusion**: the StepFun-general code/math slice has a hard LCB-v6 ceiling of **~0.25** (base 0.206 →
~0.25, +0.045 max). Ruled out: data quantity (187K plenty), budget (32K same), LR (three LRs all ~0.21-0.24
at peak). What remains is **data NATURE**: "code samples that happen to be in a general SFT corpus" ≠
"verified competitive-code solving traces". This is the SAME ceiling that makes the colleague's 30B not
improve on code with this corpus.

→ Decision (user, pre-agreed branch): re-elevate task #7 (verified-distillation, code-specialized data) to
main line. Prep CPU-only now, discuss scale tomorrow. RL (6514) continues in parallel — it tests an
orthogonal question (can RL add on top of fixed data + compress reasoning length).

## 7d. Distillation execution (2026-06-13) — API teacher, two-section trick

Goal: produce verified code-specialized SFT data (deliverable = data + RL recipe, base-agnostic) to test
breaking the 0.25 ceiling. Self-hosting a teacher avoided (qwen3.5 needs CANN9 upgrade); used OpenAI-compat
API gateway (`http://127.0.0.1:30131/v1`, key in shell history).

Teacher selection (measured, not assumed):
- **0.25 ceiling = DIFFICULTY** (best-SFT @30.7K by difficulty: easy 69% / medium 20% / hard 3%; by
  platform atcoder 28% ≈ leetcode 22% → NOT a format gap). So eval the **medium subset** as the real signal.
- qwen3.6-plus: true longCoT but **18K-char reasoning** (too verbose → slow 100s+/prob, api timeouts,
  long SFT samples). Concise system-prompt did NOT shorten it. Rejected.
- claude/gpt/gemini on the gateway don't expose `reasoning_content` and ignore `<think>` format requests.
- **Winner: two-section trick on `gemini-3.1-flash-lite-preview`** — prompt forces `## Reasoning` + `##
  Solution` sections; we split and reassemble into `<think>{reasoning}</think>\n\n{code}`. Smoke (30 prob
  ×2): termination 100%, solved 60%, reasoning **p50 ~500 tok** (concise!), ~4s/prob, cheapest tier.
  Solves every prior problem (verbosity, truncation, speed, cost, format control) at once.

Pipeline: `scripts/distill_codeRL_api.py` (two-section split + sandbox verify + assemble) + local
SandboxFusion (:8080, CPU). FULL run launched 2026-06-13: 19078 problems (stratified) ×n2, w16, ~3-4h.
Next: assemble → SFT (5e-6 const, format-gated) → eval v6 BY DIFFICULTY → gate on medium-subset lift.

## 7e. Distill-SFT result (2026-06-14) — iter126 CRASHED to 0.11, diagnosis in progress

SFT on the 20,134 verified gemini traces (5 epochs, 5e-6 const, GBS32) → iter126(3ep) v6 = **0.1145**,
FAR BELOW base (0.206) and StepFun-SFT (0.25). Diagnosis:
- Training data/labels are CORRECT (decoded packed labels: each = `<think>{reasoning}</think>\n\n```code```` 
  well-formed; minor cosmetic double `<|im_end|>`).
- At eval the model produces broken output: **only 49/131 emit any ```python; 82/131 write short prose
  (~1.1K chars) and STOP with no code**. `reasoning_content` empty, content starts with `</think>`.
- `<think>`-prefill eval made it WORSE (0.053, degenerate `</think></think></think>`).
- Same eval serve made l4hl (StepFun-SFT) work at 0.25 → not a serve bug; the distill MODEL is impaired.

Leading hypothesis: **overfitting / format collapse** — only 1371 packed docs (traces are short, ~500 tok),
5 epochs at 5e-6 is heavy → model locks into a degenerate think-then-stop and loses code emission. Same
class as the high-LR L4 collapse at 1.67ep (§7b2): over-SFT breaks the think→answer→code structure.
Testing iter42(1ep)/iter84(2ep) (task 6608) — if early ckpts recover, it's overfitting (use early stop +
fewer epochs / lower LR / mix general data to prevent forgetting); if not, the gemini two-section style
fundamentally doesn't transfer.

## 7f. BREAKTHROUGH (2026-06-15) — RL works: base 0.206 → SFT 0.244 → RL 0.305

First clear, significant, above-noise win. RL (100 steps, GRPO no-KL/clip-high/soft-reward) from the
StepFun-SFT checkpoint (l4hl iter2000, v6 0.244) → **v6 0.305** (eval @30.7K). By difficulty:
| | SFT-start | RL-100 |
|---|---|---|
| easy | ~0.47 | 0.88 |
| **medium** | ~0.05 | **0.25** (5×) |
| hard | 0 | 0.06 |
| code-emit rate | 52/131 | 72/131 |

This MATCHES the literature (RL sharpens base capability into pass@1; doesn't add hard-problem capability —
hard still ~0). The recipe that works end-to-end: **eos-fix → SFT cold-start → no-KL/clip-high GRPO**.
NOT from raw base — RL needs the SFT cold-start (0.244) first; raw-base RL was the early dead-gradient trap.

**Why SFT alone looked flat (the user's long-standing puzzle), resolved**:
- Pipeline verified sound: think tokens ARE trained (not masked), mcore→HF converter is bit-exact, eval is
  fair (truncation on hard problems, not score-eating).
- The StepFun corpus is a *general* SFT set (README: "NOT a benchmark"; only 10.5% code, mostly agent/repo
  `code_with_context`) — never a code-v6 booster. SFT data quantity hit diminishing returns (19K L3 ≈ 187K
  L4 on v6). Reproduced on colleague's 30B (code didn't lift either).
- We also never ran StepFun's official recipe (their README requires StepTronOSS + sequential sampler +
  loss only on last assistant turn via per-turn `loss_mask` + their tokenizer snapshot; we used MindSpeed,
  shuffled, ignored loss_mask, re-tokenized). Control running (task 6647) on their compiled
  `general_megatron` data to isolate recipe vs data.

In flight: **6646** RL continue 100→300 (auto-resume; can it push 0.305 higher?); **6647** official-data SFT
control. Gemini text-distillation SFT failed (§7e) — wrong distillation form (literature: logit/on-policy
distillation is the proven path to 0.4+, out of our compute).

## 7g. Ops note (2026-06-15) — RL OOM on long-batch + curriculum prep

- **RL continue OOM'd at step ~118** (resume from 100): a data-dependent batch where many of the 128
  rollouts hit the 16K cap → peak activation spike (tried 5.96GB, 5.91 free). Fix: lower
  `ACTOR_PPO_MAX_TOKEN_LEN_PER_GPU` 20480→16384 + `gpu_mem` 0.6→0.55, resume from step100 (task 6669).
  Lesson for 30B transfer: leave headroom for the worst-case all-long-batch; the per-GPU token budget is the
  safe knob (finer chunking of the compute phase). verl auto-resumes from `default_local_dir` (`resume_mode:
  auto`) — re-submit same EXP_NAME after lowering memory.
- **Curriculum is a real need, quantified**: mining rollout_logs (102 steps, 1554 problems) shows **65% of
  RL problems are dead-zone** (0/N dead-hard 53% + N/N dead-easy 11%) → zero GRPO gradient. Only 35% are
  learnable (mixed-pass). Built data-side density filter `scripts/build_curriculum_subset.py` →
  `data/code_rl_curriculum/` (721 problems: 439 learnable + 30% of dead-hard as progressive). In-trainer
  filter_groups is NOT available in our verl (config-only, no impl, no recipe/dapo) → data-side is the path.
  Caveat: difficulty buckets are vs the step100 model; re-mine periodically for true online curriculum.

## 7h. ANTI-PATTERN — scale SFT epochs to dataset size (the distill-SFT self-destruct)

The gemini-flash distill-SFT (§7e) failed BELOW base partly because of a dumb config: **1371 packed docs
× 5 epochs × LR 5e-6** (params copied from the L4 run which had 57K docs). For 1371 docs, 5 epochs = seeing
the same data 5× → catastrophic overfit + format collapse. v6 monotonically degraded: 1ep 0.145 → 2ep 0.122
→ 3ep 0.11 → 4ep 0.053. RULES going forward:
- **Scale epochs to packed-doc count**: small sets (~1-2K docs) → 1 epoch (or less), NOT 5. Big sets (50K+)
  can take 2-5.
- **Pick SFT ckpt by FORMAT HEALTH (`</think>` close-rate, code-emit rate), not loss** — loss keeps dropping
  while behavior collapses.
- LR conservative on small data (≤2e-6); save frequently; early-stop.
- "Mix general data to prevent forgetting" helps but the bigger fix is epoch/LR discipline. To isolate
  variables, test pure-augmented-code SFT (防过拟 config) FIRST; add general ballast only if it still
  collapses. "General data" = the non-code slice of StepFun general (`json/general`), same format.

## 7i. Augmentation data (2026-06-16) — strong-teacher, LCB v1-v3, skill-decomposition

Teacher = gemini-3.1-pro (LCB-v13 pilot: 96.7% solve incl hard, 127 t/s). Data = LCB v1-v3 (328 stdin
problems, ≤2024-08, disjoint from v6). Two augmentation generators, both VERIFIED, both passed manual
inspection:
- **A `augment_multiapproach.py`**: per problem, K angles (direct/efficient/alternative), each = `## Skill
  Analysis` + scaffolded solution, sandbox-verified. Smoke 11/15; real transferable skill framing; alt
  angle gives genuine approach diversity.
- **B `augment_variants.py`**: synthetic variant + solution + brute-force oracle + input generator;
  DIFFERENTIAL TESTING (sol vs oracle on R random inputs, keep only if all agree) → trustworthy synthetic
  tests. Smoke 6/6; variants well-posed, sol≠oracle, diverse inputs; add >0.8 similarity dedup at scale.
- **Compose**: B multiplies problems (328→~700+ verified), A generates skill traces over (seeds+variants)
  → ~1.5-2K verified skill-rich traces. SFT pure-code first (1ep, LR≤2e-6, format-gated) to test efficacy.

## 7c. Methodology audit (2026-06-11, user-requested review)

- **Eval noise**: all v6 numbers are single-run on 131 problems → 1σ ≈ ±0.035 at p≈0.2. Most of our deltas
  (incl. "SFT works" +0.023) are within ~1σ. RULE going forward: key comparisons use n=4-8 sampled pass@1
  or ≥3 eval runs.
- **Colleague 30B eos**: checked — CORRECT at all layers; "same-bug" hypothesis refuted (§2).
- **Multi-turn masking**: verified correct by decoding packed labels (§7 item 1).
- **Contamination**: 1/131 v6 problems' statement found in L4 SFT data (~0.008 max effect) — negligible,
  note in reports.
- **Open**: entropy gate-check on the high-LR SFT before committing to it as the RL init (low-LR was chosen
  for entropy preservation; never measured after switching to 1.25e-5). One-variable-at-a-time discipline.
- **Strategic re-anchor**: deliverable is the code+agent RL recipe, not SFT tuning — after best SFT
  checkpoint, immediately run a ≥50-step RL to close the loop (RL@15steps was inconclusive, not negative).

## 8. Live experiment status (2026-06-09 → 0610)

- **6296** `cr8b-rl-l3sft-j3` — RL baseline from eos-fixed L3-SFT. Running. step2 reached, healthy (§0).
  Checkpoint+train-val at step15 (~tonight) → convert HF → eval v6.
- **6295** `distill-35b-p3` — distillation pilot. Running, traces accumulating, stats pending.
