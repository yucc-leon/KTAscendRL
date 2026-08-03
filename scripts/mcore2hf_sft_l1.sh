#!/bin/bash
# Convert L1 SFT mcore checkpoint -> HF (for vLLM gate-check, RL init, LCB eval).
# Runs on the platform (root) so it can read the root-owned SFT mcore checkpoint;
# umask + final chmod make the HF output world-readable for downstream claude jobs.
set -e
umask 0022
export CUDA_DEVICE_MAX_CONNECTIONS=1
source /usr/local/Ascend/ascend-toolkit/set_env.sh 2>/dev/null || true
export HOME=/path/to/KTAscendRL/.cache/claude_home
export PATH=/path/to/workspace/miniforge3/envs/verl-megatron/bin:$PATH
export PYTHONPATH=/sharedata/sy/code/MindSpeed-LLM:/sharedata/sy/code/MindSpeed:/sharedata/sy/code/Megatron-LM:$PYTHONPATH
cd /sharedata/sy/code/MindSpeed-LLM
WS=/path/to/KTAscendRL
LOAD="${LOAD:-$WS/checkpoints/cr8b-l1-sft-mcore-0607b}"
SAVE="${SAVE:-$WS/checkpoints/cr8b-l1-sft-hf-0607}"
mkdir -p "$SAVE"
python convert_ckpt_v2.py \
    --load-model-type mg --save-model-type hf \
    --load-dir "$LOAD" --save-dir "$SAVE" \
    --hf-dir /path/to/workspace/models/Qwen3-8B-Base \
    --model-type-hf qwen3
python - "$SAVE" <<'PYEOS' || true
import json,sys
for f in ("config.json","generation_config.json"):
    p=f"{sys.argv[1]}/{f}"
    try:
        d=json.load(open(p)); d["eos_token_id"]=151645; json.dump(d,open(p,"w"),indent=2)
    except Exception as e: print("eos patch skip",f,e)
PYEOS
chmod -R a+rX "$SAVE" 2>/dev/null || true
echo "HF checkpoint written to $SAVE"
ls -la "$SAVE" | head
