# 24h autonomous run — 2026-06-18 ~19:30 → +24h (user away, no computer)

User pre-approved this plan; execute continuously, no further input expected for ~24h.

## Locked decisions
1. **Focus = POPE to the best result** (prefix-exploration RL from step200, the only line showing
   held-out-hard transfer: apps 0→0.12, contests 0.05→0.08, entropy intact). Park curriculum RL (its
   0.328 datapoint is enough). Do NOT rebuild SFT base. Do NOT touch other sessions' pods
   (`flywheel-r0b-*`, `broad-screen`, `sw-*`, `glm-*` = 李宇琛's other work).
2. **Speedup = 6956 (n-gram clamp) is the LAST shot.** Win → record speedup#, optionally enable n-gram
   for the POPE long run (lossless: see [[]] recompute argument). Fail → **stop ALL speedup**, free pods,
   never touch it again this run.
3. **Eval spend**: intermediate POPE checkpoints → **FAST eval** (64-problem subset + 16k, ~35min,
   `FAST=1 ... scripts/_eval_rl_ckpt.sh`). The BEST checkpoint → **full v5+v6** (30720) = headline,
   comparable to step200's 0.313. (Key: any checkpoint is eval'd no-hint, so fast-v6 of an l3 ckpt
   already answers "beats 0.313?" — the l3→none fade is a refinement, NOT needed for the headline.)

## EXECUTOR: `scripts/_pope_autopilot.sh` (self-driving daemon)
Launched via `setsid nohup bash scripts/_pope_autopilot.sh &` — runs ~24h independent of the chat
session/harness. State in `logs/autopilot_state/`; live status in **`docs/pope_autopilot_status.md`**
(read this on return); event log in `logs/pope_autopilot.log`. It auto-handles every branch below.
To restart after a kill: just relaunch the same line (state files make it resume). To stop:
`pkill -f _pope_autopilot.sh`. NOT auto-handled (needs me): entropy collapse (it logs, doesn't stop
training), interpreting the full-eval headline number, deciding the l3→l2 fade.

## Autonomous loop (event-driven)
- **POPE new checkpoint** (`checkpoints/cr8b-rl-pope-step200-0618/global_step_N`, SAVE_FREQ=20):
  submit a FAST eval pod — **MUST be `--gpu 4` (8 NPU)**: the serve default is `DEVICE_GROUPS=0,1;2,3;4,5;6,7`
  = 4×TP2 = 8 NPU. `--gpu 1/2` → backends 1-3 get no device → "backend exited before health check" pod fail.
  `tp task submit --name flo-pope-stepN-fasteval --dc 19 --image 346 --cpu 32 --mem 256 --gpu 4 --replicas 1
  --max-run-seconds 7200 -y --cmd "FAST=1 CKPT_HF=$(pwd)/.../global_step_N/actor/huggingface
  MODEL_NAME=pope-stepN-fast bash $(pwd)/scripts/_eval_rl_ckpt.sh"`. Record fast v5/v6 in docs/results_0617.md.
- **POPE pod ends** (10h cap / preempt): resubmit to continue (same EXP_NAME, verl resume):
  `tp task submit --name flo-pope-contN --dc 19 --image 346 --cpu 64 --mem 512 --gpu 4 --replicas 1
  --max-run-seconds 36000 -y --cmd "MTP_ENABLE=True STAGE=l3 bash /sharedata/.../scripts/_launch_pope_rl.sh"`.
  (Stay on STAGE=l3; the unguided half + held-out val already give no-hint transfer. Fade later w/ user.)
- **Best checkpoint so far** (highest fast-v6, clearly > step200 0.313): once identified, fire full v5+v6
  (no FAST) = headline. Pick best by fast-v6 + held-out val trend.
- **6956 RESULT (win)**: n-gram lossless ~13% step / ~22% gen speedup (gen 893→695s, step 1110→960s,
  score 0.41 normal). ENABLED for POPE resubmits via MTP_ENABLE=True (above). 6956 stopped.
- Heartbeat snapshot every ~90min; fatal in any run → 1 retry with known-good config, else record+park.

## Guardrails
- Footprint: keep ≤ 2 of MY training/eval pods at once (POPE + 1 eval); cluster is shared (other
  sessions running). If queueing starves POPE, prioritize POPE over eval pods.
- Pre-flight before any new pod: `python -m verl... --cfg job` (config) + `py_compile`/`bash -n`
  (see [[debug-preflight-discipline]]). No blind submit→fail chains.
- eos: RL HF re-introduces 151643; `_eval_rl_ckpt.sh` re-patches to 151645 (already handles it).

## Morning deliverable
Table: POPE fast-v6 across checkpoints (step20/40/60/...) + held-out-hard val trend (apps/contests/taco)
+ entropy + full v5/v6 on the best checkpoint, all vs step200 0.313. Verdict: did prefix-exploration
break the hard ceiling? + the n-gram speedup verdict (6956).
