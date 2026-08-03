#!/bin/bash
# Preprocess L4 code+math SFT jsonl -> packed mcore mmap (matches colleague's 30B sharegpt+pack recipe).
set -uo pipefail
umask 0022
export HOME=/path/to/KTAscendRL/.cache/claude_home
export PATH=/path/to/workspace/miniforge3/envs/verl-megatron/bin:$PATH
source /usr/local/Ascend/ascend-toolkit/set_env.sh 2>/dev/null || true
export PYTHONPATH=/sharedata/sy/code/MindSpeed-LLM:/sharedata/sy/code/MindSpeed:/sharedata/sy/code/Megatron-LM:${PYTHONPATH:-}
# preprocessing is CPU tokenization; avoid grabbing NPU
export ASCEND_RT_VISIBLE_DEVICES=""
WS=/path/to/KTAscendRL
cd /sharedata/sy/code/MindSpeed-LLM
PY=/path/to/workspace/miniforge3/envs/verl-megatron/bin/python
IN="${IN:-$WS/data/coderl_l4_codemath_full/l4.jsonl}"
OUTPREF="${OUTPREF:-$WS/data/coderl_l4_codemath_full/l4}"
SEQ="${SEQ:-16384}"
MAP_KEYS='{"tags":{"role_tag":"role","content_tag":"content","user_tag":"user","assistant_tag":"assistant","system_tag":"system"}}'
$PY preprocess_data.py \
    --input "$IN" \
    --tokenizer-name-or-path /path/to/workspace/models/Qwen3-8B-Base \
    --tokenizer-type PretrainedFromHF \
    --output-prefix "$OUTPREF" \
    --handler-name SharegptStyleInstructionHandler \
    --prompt-type qwen3 \
    --map-keys "$MAP_KEYS" \
    --seq-length "$SEQ" \
    --pack --neat-pack \
    --enable-thinking true \
    --append-eod \
    --workers 16 --log-interval 2000
echo "PREPROCESS_L4_DONE -> $OUTPREF"
ls -la "$(dirname "$OUTPREF")" | grep "$(basename "$OUTPREF")"
