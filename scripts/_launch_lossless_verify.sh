#!/bin/bash
set -uo pipefail
export PATH=/path/to/workspace/miniforge3/envs/verl-megatron/bin:$PATH
source /usr/local/Ascend/ascend-toolkit/set_env.sh 2>/dev/null || true
export PYTHONPATH=/path/to/KTAscendRL/verl:$PYTHONPATH
export VLLM_ASCEND_ENABLE_NZ=0 TASK_QUEUE_ENABLE=1
cd /path/to/KTAscendRL
python scripts/_verify_specdecode_lossless.py 2>&1 | tee logs/lossless_verify.log
echo "LOSSLESS_VERIFY_DONE"
