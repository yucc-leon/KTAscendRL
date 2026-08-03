#!/usr/bin/env bash
# Self-contained flywheel round-0 pod job (ReST-EM sampling).
# On the NPU pod: start a pod-local SandboxFusion (:8080) + serve the step200 8B model
# on isolated flywheel- ports, then sample+verify our own solutions over the clean,
# v5/v6-disjoint pool (held-out dev excluded). All outputs land on /sharedata (persist).
#
# Submit (NPU pool is shared — don't starve the main line):
#   tp task submit --name flywheel-round0 --dc 19 --image 346 --cpu 64 --mem 512 \
#     --gpu 2 --replicas 1 --max-run-seconds 14400 -y \
#     --cmd "bash /path/to/KTAscendRL/scripts/flywheel_round0.sh"
#
# ⚠️ CLUSTER NPU FACTOR: actual NPUs = 2 x --gpu. So --gpu 2 => 4 NPUs.
#    DEVICE_GROUPS below MUST use exactly that many (here 4: "0,1;2,3"), else idle cards.
#
# Dry-run plan only: CHECK_ONLY=1 bash scripts/flywheel_round0.sh
set -euo pipefail

WS=/path/to/KTAscendRL
cd "$WS"

# Distributed sharding for tp --replicas: each replica pod is INDEPENDENT (own sandbox+serve+sampler,
# no rendezvous) and samples a disjoint 1/SHARD_N slice. Cluster can't place one 8-NPU block but can
# spread 4x(--gpu 1=2 NPU) pods across nodes. Derive rank like the multinode scripts.
SHARD_N="${SHARD_N:-1}"
if [ "$SHARD_N" -gt 1 ]; then
    HOST="$(hostname)"
    RANK="${NODE_RANK:-}"
    if [ -z "$RANK" ]; then
        case "$HOST" in
            *-master-*) RANK=0;;
            *-worker-*) RANK=$(( ${HOST##*-worker-} + 1 ));;
            *) RANK=0;;
        esac
    fi
    SHARD_ARG="$RANK/$SHARD_N"
fi
RANK_SFX="${SHARD_N:+${SHARD_ARG:+_shard$RANK}}"   # e.g. _shard2 when sharded, else empty
LOG_DIR="$WS/logs${RANK_SFX:+/$RANK_SFX}"; mkdir -p "$LOG_DIR" "$WS/data/flywheel"

# isolated runtime caches (don't collide with main line)
export HOME="$WS/.cache/flywheel_home"; export XDG_CACHE_HOME="$HOME/.cache"
export TRITON_CACHE_DIR="$HOME/.triton/cache"; export VLLM_CACHE_ROOT="$HOME/vllm"; export TORCH_HOME="$HOME/torch"
mkdir -p "$TRITON_CACHE_DIR" "$VLLM_CACHE_ROOT" "$XDG_CACHE_HOME"
export no_proxy="127.0.0.1,localhost,0.0.0.0,::1"; export NO_PROXY="$no_proxy"

# Route triton's runtime kernel/launcher compile (it reads $CC) off the system gcc-11, which
# ICEs on launcher_cxx11abi1.cxx ("internal compiler error: build_simple_base_path, cp/class.c:553"
# — flaky per-container, vllm-ascend issue #7782; hits eager AND graph mode since triton JITs
# kernels either way). bisheng = CANN's clang-15; verified it compiles the launcher cleanly.
BISHENG="${BISHENG:-/usr/local/Ascend/cann-8.5.0/aarch64-linux/bin/bisheng}"
[ -x "$BISHENG" ] && export CC="${CC:-$BISHENG}" CXX="${CXX:-$BISHENG}"
echo "triton host compiler CC=${CC:-<default gcc>}"

# ---- config (env-overridable) ----
MODEL_PATH="${MODEL_PATH:-$WS/models/flywheel-step200-hf}"   # isolated copy of step200 8B
SERVED_MODEL_NAME="${SERVED_MODEL_NAME:-flywheel-step200}"
FRONTEND_PORT="${FRONTEND_PORT:-30341}"
BACKEND_BASE_PORT="${BACKEND_BASE_PORT:-30351}"
# TP1 x 4 data-parallel replicas, NOT TP2 x 2: the 8B fits on one 64GB card (weights ~15.3GB +
# ~39GB KV), so tensor-parallel just adds all-reduce overhead. 4 independent engines decode in
# parallel with no cross-card sync — the real throughput win. (== --gpu 2 = 4 NPU, used as 4 replicas.)
DEVICE_GROUPS="${DEVICE_GROUPS:-0;1;2;3}"
TENSOR_PARALLEL_SIZE="${TENSOR_PARALLEL_SIZE:-1}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-16384}"   # room for prompt + 12288-tok gen; KV ample per replica on 64GB card
# enforce-eager avoids the gcc ICE (cp/class.c:553) on launcher compile — but with CC=bisheng the
# ICE is gone, so EAGER=0 (graph mode) works and is faster. Default graph mode (EAGER=0).
VLLM_EXTRA_ARGS="${VLLM_EXTRA_ARGS:-}"; [ "${EAGER:-0}" = "1" ] && VLLM_EXTRA_ARGS="--enforce-eager"
# FULL_DECODE=1: capture the DECODE graph fully (incl. attention) instead of default PIECEWISE
# (which leaves attention eager => host-bound, slow long-context decode). JSON must have NO spaces
# so serve's `EXTRA_ARGS=($VLLM_EXTRA_ARGS)` word-split yields exactly 2 argv tokens.
# FULL_DECODE_ONLY (default ON): A/B-confirmed ~+30% per-req decode vs PIECEWISE (reduces host-bound
# overhead by capturing the decode graph incl. attention). Set FULL_DECODE=0 to revert to PIECEWISE.
[ "${FULL_DECODE:-1}" = "1" ] && [ "${EAGER:-0}" != "1" ] && \
    VLLM_EXTRA_ARGS="$VLLM_EXTRA_ARGS --compilation-config {\"cudagraph_mode\":\"FULL_DECODE_ONLY\"}"
SANDBOX_PORT="${SANDBOX_PORT:-8080}"

POOL="${POOL:-$WS/data/decontam/code_rl_clean.parquet}"
EXCLUDE="${EXCLUDE:-$WS/data/flywheel/heldout_dev_idx.json}"
OUT="${OUT:-$WS/data/flywheel/round0}"
OUT="${OUT}${RANK_SFX:+/$RANK_SFX}"          # per-replica output subdir when sharded (avoid clobber)
N_PROBLEMS="${N_PROBLEMS:-1000}"
N_SAMPLES="${N_SAMPLES:-8}"
MAX_TOKENS="${MAX_TOKENS:-12288}"            # don't truncate hard-problem CoT (p99 gen ~10.5K tok); throughput comes from TP1, not budget cuts
TEMPERATURE="${TEMPERATURE:-1.0}"
TOP_P="${TOP_P:-0.95}"
WORKERS="${WORKERS:-64}"                      # COMMITTED known-good: FULL_DECODE_ONLY + workers 64 ran stable (~2046 tok/s, +30% per-req vs piecewise). workers 96 + FULL_DECODE graph mem => OOM/pod-kill (6923 failed). 64 is the safe ceiling at gpu_mem 0.90.
HEALTH_TIMEOUT="${HEALTH_TIMEOUT:-2400}"

VENV_RL=/path/to/workspace/miniforge3/envs/verl-rl-train/bin/python
VENV_SANDBOX=/path/to/workspace/miniforge3/envs/sandbox/bin/python

echo "=== flywheel round-0 plan ==="
echo "  model:     $MODEL_PATH ($SERVED_MODEL_NAME)"
echo "  serve:     frontend :$FRONTEND_PORT  backends $DEVICE_GROUPS  TP$TENSOR_PARALLEL_SIZE  max_len $MAX_MODEL_LEN"
echo "  sandbox:   :$SANDBOX_PORT (pod-local)"
echo "  pool:      $POOL  (exclude held-out: $EXCLUDE)"
echo "  sampling:  n_problems=$N_PROBLEMS n_samples=$N_SAMPLES max_tokens=$MAX_TOKENS T=$TEMPERATURE"
echo "  out:       $OUT"
[[ ! -f "$MODEL_PATH/config.json" ]] && { echo "ERROR: $MODEL_PATH/config.json missing"; exit 1; }
[[ "${CHECK_ONLY:-0}" == "1" ]] && { echo "CHECK_ONLY=1, exiting."; exit 0; }

SANDBOX_PID=""; SERVE_PID=""
cleanup() {
    echo "$(date '+%T') cleanup: killing serve($SERVE_PID) sandbox($SANDBOX_PID)"
    [[ -n "$SERVE_PID" ]] && kill -- -"$SERVE_PID" 2>/dev/null || true
    [[ -n "$SANDBOX_PID" ]] && kill "$SANDBOX_PID" 2>/dev/null || true
}
trap cleanup EXIT

# ---- 1) pod-local SandboxFusion ----
echo "$(date '+%T') starting SandboxFusion on :$SANDBOX_PORT ..."
( cd "$WS/SandboxFusion" && exec "$VENV_SANDBOX" -m uvicorn sandbox.server.server:app \
    --host 0.0.0.0 --port "$SANDBOX_PORT" --log-level warning ) \
    > "$LOG_DIR/flywheel-sandbox.log" 2>&1 &
SANDBOX_PID=$!
for i in $(seq 1 120); do
    if curl -s -m 5 "http://127.0.0.1:$SANDBOX_PORT/run_code" -X POST -H 'Content-Type: application/json' \
        -d '{"code":"print(1)","language":"python","run_timeout":10}' 2>/dev/null | grep -q '"stdout":"1'; then
        echo "$(date '+%T') sandbox healthy"; break; fi
    kill -0 "$SANDBOX_PID" 2>/dev/null || { echo "ERROR: sandbox died, see flywheel-sandbox.log"; exit 1; }
    sleep 3
done

# ---- 2) serve the 8B model (reuse generic multi-backend driver) ----
echo "$(date '+%T') launching model serve ..."
MODEL_PATH="$MODEL_PATH" SERVED_MODEL_NAME="$SERVED_MODEL_NAME" \
FRONTEND_PORT="$FRONTEND_PORT" BACKEND_BASE_PORT="$BACKEND_BASE_PORT" \
DEVICE_GROUPS="$DEVICE_GROUPS" TENSOR_PARALLEL_SIZE="$TENSOR_PARALLEL_SIZE" \
SERVE_PROFILE=long MAX_MODEL_LEN="$MAX_MODEL_LEN" GPU_MEMORY_UTILIZATION="${GPU_MEMORY_UTILIZATION:-0.90}" \
ENABLE_AUTO_TOOL_CHOICE=0 VLLM_EXTRA_ARGS="$VLLM_EXTRA_ARGS" \
    setsid bash "$WS/scripts/serve_qwen3_30b_sft_8card.sh" \
    > "$LOG_DIR/flywheel-serve.log" 2>&1 &
SERVE_PID=$!
echo "$(date '+%T') waiting for frontend :$FRONTEND_PORT (timeout ${HEALTH_TIMEOUT}s) ..."
t0=$(date +%s)
until curl -fsS "http://127.0.0.1:$FRONTEND_PORT/v1/models" >/dev/null 2>&1; do
    kill -0 "$SERVE_PID" 2>/dev/null || { echo "ERROR: serve died before healthy, see flywheel-serve.log"; exit 1; }
    [[ $(( $(date +%s) - t0 )) -gt $HEALTH_TIMEOUT ]] && { echo "ERROR: serve health timeout"; exit 1; }
    sleep 5
done
echo "$(date '+%T') frontend healthy"

# ---- 3) sample + verify (clear ALL_PROXY so requests hit localhost) ----
echo "$(date '+%T') sampling ..."
env -u http_proxy -u https_proxy -u HTTP_PROXY -u HTTPS_PROXY -u ALL_PROXY -u all_proxy \
    no_proxy=127.0.0.1,localhost \
    "$VENV_RL" "$WS/scripts/flywheel_sample_verify.py" \
        --parquet "$POOL" --exclude-idx-file "$EXCLUDE" \
        ${INCLUDE_IDX_FILE:+--include-idx-file "$INCLUDE_IDX_FILE"} \
        ${SHARD_ARG:+--shard "$SHARD_ARG"} \
        --url "http://127.0.0.1:$FRONTEND_PORT/v1/chat/completions" --model "$SERVED_MODEL_NAME" \
        --sandbox-url "http://127.0.0.1:$SANDBOX_PORT/run_code" \
        --n-problems "$N_PROBLEMS" --n-samples "$N_SAMPLES" \
        --max-tokens "$MAX_TOKENS" --temperature "$TEMPERATURE" --top-p "$TOP_P" \
        --repetition-penalty "${REPETITION_PENALTY:-1.0}" \
        --workers "$WORKERS" --keep-negatives --out "$OUT"

echo "$(date '+%T') round-0 sampling done -> $OUT"
