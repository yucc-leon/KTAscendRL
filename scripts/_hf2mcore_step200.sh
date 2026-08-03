#!/bin/bash
set -e
export CUDA_DEVICE_MAX_CONNECTIONS=1
source /usr/local/Ascend/ascend-toolkit/set_env.sh 2>/dev/null || true
export HOME=/path/to/KTAscendRL/.cache/claude_home
export PYTHONPATH=/sharedata/sy/code/MindSpeed-LLM:/sharedata/sy/code/MindSpeed:/sharedata/sy/code/Megatron-LM:$PYTHONPATH
cd /sharedata/sy/code/MindSpeed-LLM
WS=/path/to/KTAscendRL
/path/to/workspace/miniforge3/envs/verl-megatron/bin/python convert_ckpt_v2.py \
    --load-model-type hf --save-model-type mg \
    --target-tensor-parallel-size 1 --target-pipeline-parallel-size 2 \
    --load-dir "$WS/models/_stg_step200_hf" \
    --save-dir "$WS/models/rl_step200-mcore-tp1pp2" \
    --model-type-hf qwen3
echo "HF2MCORE_STEP200_DONE"
