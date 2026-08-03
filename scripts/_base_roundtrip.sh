#!/bin/bash
# Round-trip test: convert the base mcore (Qwen3-8B-Base-mcore-tp1pp2) back to HF.
# If the round-tripped base is degenerate, the mcore<->HF converter corrupts weights.
set -e
source /usr/local/Ascend/ascend-toolkit/set_env.sh 2>/dev/null || true
export HOME=/path/to/KTAscendRL/.cache/claude_home
export PATH=/path/to/workspace/miniforge3/envs/verl-megatron/bin:$PATH
export PYTHONPATH=/sharedata/sy/code/MindSpeed-LLM:/sharedata/sy/code/MindSpeed:/sharedata/sy/code/Megatron-LM:$PYTHONPATH
cd /sharedata/sy/code/MindSpeed-LLM
WS=/path/to/KTAscendRL
python convert_ckpt_v2.py --load-model-type mg --save-model-type hf \
  --load-dir "$WS/models/Qwen3-8B-Base-mcore-tp1pp2" \
  --save-dir "$WS/models/Qwen3-8B-Base-roundtrip-hf" \
  --hf-dir /path/to/workspace/models/Qwen3-8B-Base --model-type-hf qwen3
echo "ROUNDTRIP CONVERT DONE"
