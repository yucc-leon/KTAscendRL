#!/bin/bash
# L1 cold-start SFT: Qwen3-8B-Base on code+math longCoT (Step-3.5), MindSpeed-LLM.
# Packed 16K, TP1/PP2/DP4 on 8 NPU, conservative LR (entropy-preserving), ~2 epochs.
# Runs inside the platform pod (8 NPU). Outputs mcore ckpt + log to the workspace.
set -e
umask 0022
export CUDA_DEVICE_MAX_CONNECTIONS=1
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
source /usr/local/Ascend/ascend-toolkit/set_env.sh 2>/dev/null || true
export HOME=/path/to/KTAscendRL/.cache/claude_home
export PYTHONPATH=/sharedata/sy/code/MindSpeed-LLM:/sharedata/sy/code/MindSpeed:/sharedata/sy/code/Megatron-LM:$PYTHONPATH
export no_proxy=127.0.0.1,localhost,0.0.0.0
# Pod default python3 is miniconda 3.13 (no pybind11) which forces a failed rebuild of
# megatron's helpers_cpp; verl-megatron is 3.11 and matches the prebuilt cp311 .so.
# Prepend its bin so python3/torchrun/etc all resolve to the right (3.11) env.
export PATH=/path/to/workspace/miniforge3/envs/verl-megatron/bin:$PATH
cd /sharedata/sy/code/MindSpeed-LLM

WS=/path/to/KTAscendRL
PY=/path/to/workspace/miniforge3/envs/verl-megatron/bin/python

NPUS_PER_NODE=${NPUS_PER_NODE:-8}
NNODES=1; NODE_RANK=0; MASTER_ADDR=localhost; MASTER_PORT=6001
TP=1; PP=2; MBS=${MBS:-1}; GBS=${GBS:-16}
SEQ_LENGTH=16384
TRAIN_ITERS=${TRAIN_ITERS:-80}     # ~2 epochs over 599 packed docs (GBS16)
SAVE_INTERVAL=${SAVE_INTERVAL:-40}

CKPT_LOAD_DIR="${CKPT_LOAD_DIR:-$WS/models/Qwen3-8B-Base-mcore-tp1pp2}"
CKPT_SAVE_DIR="$WS/checkpoints/${EXP_NAME:-cr8b-l1-sft-mcore-0607b}"
DATA_PATH="${DATA_PREFIX:-$WS/data/coderl_l1_codemath_2k/packed16k/l1}"
TOKENIZER_PATH="/path/to/workspace/models/Qwen3-8B-Base"
mkdir -p "$CKPT_SAVE_DIR" "$WS/logs"

DISTRIBUTED_ARGS="--nproc_per_node $NPUS_PER_NODE --nnodes $NNODES --node_rank $NODE_RANK --master_addr $MASTER_ADDR --master_port $MASTER_PORT"

GPT_ARGS="
    --use-mcore-models \
    --spec mindspeed_llm.tasks.models.spec.qwen3_spec layer_spec \
    --kv-channels 128 --qk-layernorm \
    --tensor-model-parallel-size ${TP} --pipeline-model-parallel-size ${PP} \
    --recompute-granularity full --recompute-method uniform --recompute-num-layers 1 \
    --use-distributed-optimizer --use-flash-attn \
    --num-layers 36 --hidden-size 4096 --ffn-hidden-size 12288 \
    --num-attention-heads 32 --group-query-attention --num-query-groups 8 \
    --use-rotary-position-embeddings --rotary-base 1000000 \
    --max-position-embeddings 32768 --seq-length ${SEQ_LENGTH} \
    --make-vocab-size-divisible-by 1 --padded-vocab-size 151936 \
    --micro-batch-size ${MBS} --global-batch-size ${GBS} \
    --disable-bias-linear --swiglu --untie-embeddings-and-output-weights \
    --train-iters ${TRAIN_ITERS} \
    --tokenizer-type PretrainedFromHF --tokenizer-name-or-path ${TOKENIZER_PATH} \
    --normalization RMSNorm --position-embedding-type rope --norm-epsilon 1e-6 \
    --hidden-dropout 0 --attention-dropout 0 \
    --no-gradient-accumulation-fusion --attention-softmax-in-fp32 \
    --exit-on-missing-checkpoint --no-masked-softmax-fusion \
    --lr ${LR:-1.25e-6} --min-lr ${MIN_LR:-1.25e-7} --lr-warmup-fraction ${WARMUP:-0.03} --lr-decay-style cosine \
    --weight-decay 0.1 --clip-grad 1.0 --adam-beta1 0.9 --adam-beta2 0.95 \
    --initial-loss-scale 4096 --no-load-optim --no-load-rng --seed 42 --bf16
"
PACK_FLAGS=""; [ "${PACK:-1}" = "1" ] && PACK_FLAGS="--pack --neat-pack"
DATA_ARGS="--data-path ${DATA_PATH} --split 100,0,0 --prompt-type qwen3 $PACK_FLAGS"
# Force legacy (mp_rank) sync checkpoint format: avoids the async torch_dist
# _write_item/serialization_format API mismatch in this env, and matches what
# convert_ckpt_v2 consumes (the base mcore is legacy mp_rank format).
OUTPUT_ARGS="--log-interval 1 --save-interval ${SAVE_INTERVAL} --eval-interval 100000 --eval-iters 0 --ckpt-format torch"
RESET_FLAG=""; [ "${PACK:-1}" = "1" ] && RESET_FLAG="--reset-attention-mask"
TUNE_ARGS="--finetune --stage sft --is-instruction-dataset --prompt-type qwen3 $RESET_FLAG --no-pad-to-seq-lengths"

$PY -m torch.distributed.run $DISTRIBUTED_ARGS posttrain_gpt.py \
    $GPT_ARGS $DATA_ARGS $OUTPUT_ARGS $TUNE_ARGS \
    --distributed-backend nccl \
    --load ${CKPT_LOAD_DIR} --save ${CKPT_SAVE_DIR} \
    2>&1 | tee "$WS/logs/${EXP_NAME:-cr8b-l1-sft-0607}.log"
