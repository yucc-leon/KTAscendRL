#!/bin/bash
set -e
export CUDA_DEVICE_MAX_CONNECTIONS=1
source /usr/local/Ascend/ascend-toolkit/set_env.sh 2>/dev/null
export HOME=/path/to/KTAscendRL/.cache/claude_home
export PYTHONPATH=/sharedata/sy/code/MindSpeed-LLM:/sharedata/sy/code/MindSpeed:/sharedata/sy/code/Megatron-LM:$PYTHONPATH
cd /sharedata/sy/code/MindSpeed-LLM
WS=/path/to/KTAscendRL
/path/to/workspace/miniforge3/envs/verl-megatron/bin/python convert_ckpt_v2.py \
    --load-model-type hf --save-model-type mg \
    --target-tensor-parallel-size 1 --target-pipeline-parallel-size 2 \
    --load-dir /path/to/workspace/models/Qwen3-8B-Base \
    --save-dir "$WS/models/Qwen3-8B-Base-mcore-tp1pp2" \
    --model-type-hf qwen3
