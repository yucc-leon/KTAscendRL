# Overnight autonomous ops — 2026-06-17 night → morning

User went home; approved these rules. Work the MAIN line autonomously; do NOT touch the data-flywheel
line (`docs/data_flywheel_decontam_plan.md` — that's a separate new session).

## Live jobs
- **6773** `cr8b-rl-curric-s200-0617f` — pure-721 curriculum RL from step200. EXP_NAME `cr8b-rl-curriculum-step200-0617`.
- **6811** `flo-hintcurric-l3-0617` — hint-curriculum RL from step200, stage **l3**. EXP_NAME `cr8b-rl-hintcurric-step200-0617`.
- **6795** `cr8b-augsft-eval-0617` — aug-continue-SFT v6 eval (one-shot).

## Background waiters (fire once on key event → I react)
- `bi4xjw1tf` → aug-SFT (6795) v6 score lands.
- `b7kpefljw` → 6773 pod ends.
- `bm8eoa14a` → 6811 pod ends.

## Autonomous rules (user-approved)
1. **6773 pod ends** → (a) **auto-eval its final ckpt**: `CKPT_HF=checkpoints/cr8b-rl-curriculum-step200-0617/global_step_<N>/actor/huggingface MODEL_NAME=curric-step<N>-v56 bash scripts/_eval_rl_ckpt.sh` as a root pod (v5+v6, eos auto-patched); (b) **auto-resubmit** 6773 (same EXP_NAME, verl resume) UNTIL global_step ≈ **150**, then stop. Resubmit cmd: `tp task submit --name flo-curric-cont-<N> --dc 19 --image 346 --cpu 64 --mem 512 --gpu 4 --replicas 1 --max-run-seconds 36000 -y --cmd "bash /path/to/KTAscendRL/scripts/_launch_curriculum_rl.sh"`.
2. **6811 pod ends** → (a) **auto-eval final ckpt** (MODEL_NAME=hintcurric-<stage>-step<N>-v56); (b) **advance the scaffold fade**: stages l3→l2→l1→none, ~37 steps each (150/4). Resubmit with `STAGE=l2` (then l1, none) via `STAGE=<s> bash .../_launch_hint_curric_rl.sh` once accumulated steps cross each ~37-step boundary; else resubmit same stage to keep accumulating. Same EXP_NAME resumes. The **`none`-stage final ckpt is the headline** (scaffold fully faded → fair no-hint eval).
3. **6795 v6 lands** → record vs step200=0.313; write to `docs/` conclusion; NO auto follow-on training.
4. Re-arm a pod-end waiter after each resubmit (same pattern).
5. Footprint discipline: at most ~2 training pods (6773, 6811) + 1 eval pod at a time; if cluster starves, queue evals serially.
6. On FATAL (Traceback/OOM/HCCL error in a run log): record, do NOT redesign; resubmit once with the known-good config (per `coderl-ops-pitfalls`: tp cmd needs abs path; strip ALL_PROXY for data-gen; eos=151645).

## Eval config (fixed, comparable to history)
v5+v6, `LCB_MAX_TOKENS=30720 LCB_TEMPERATURE=0.7`. Baselines to beat: SFT 0.244, RL step200 **0.313**.

## Morning deliverable
A results table: {pure-curriculum, hint-curriculum(faded), aug-continue-SFT} × {v5, v6, hard} vs step200 0.313, + 1-para takeaway on what (if anything) broke the ceiling.
