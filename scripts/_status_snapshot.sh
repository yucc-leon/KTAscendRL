#!/bin/bash
# Global status snapshot for the CodeRL experiment lines (heartbeat).
cd /path/to/KTAscendRL
echo "===== SNAPSHOT $(date '+%m-%d %H:%M') ====="
echo "--- our pods ---"
tp task list 2>/dev/null | grep -iE "flo-|curric|pope|augsft|hint" | head -12
echo "--- POPE 6872 (logs/cr8b-rl-pope-step200-0618.log) ---"
grep -aoE "training/global_step:[0-9]+|actor/entropy:[0-9.]+|val[^ ]*score[^ ]*:[0-9.]+|val-core[^ ]*:[0-9.]+" logs/cr8b-rl-pope-step200-0618.log 2>/dev/null | tail -4
grep -aE "EngineDeadError|Error executing job|OutOfMemory" logs/cr8b-rl-pope-step200-0618.log 2>/dev/null | tail -1
echo "--- curric line (6857 eval / 6858 train) ---"
grep -aoE "Evaluating\[live_code_bench\]: +[0-9]+%" logs/eval_curric-step40-v56*eval*.log 2>/dev/null | tail -1
for sub in v5 v6; do f=$(find eval_results/lcb_curric-step40-v56_official_${sub}_* -name live_code_bench.json 2>/dev/null|head -1); [ -n "$f" ] && /path/to/workspace/miniforge3/envs/verl-rl-train/bin/python -c "import json;print('curric-step40 $sub =',json.load(open('$f'))['metrics'][0]['score'])" 2>/dev/null; done
echo "--- latest curric step saved ---"
ls -d checkpoints/cr8b-rl-curriculum-step200-0617/global_step_* 2>/dev/null | grep -oE '[0-9]+$' | sort -n | tail -1
echo "===== END SNAPSHOT ====="
