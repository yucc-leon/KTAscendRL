#!/bin/bash
# ============================================================================
# Code RL 30B-A3B Megatron multi-node entrypoint.
#
# Run this same script on every node in a submitted multi-node task. It detects
# master/worker from the hostname, starts or joins Ray, and only the master
# launches scripts/submit_code_rl_megatron.sh with MODEL_SIZE=30b.
# ============================================================================
set -euo pipefail

cd /path/to/KTAscendRL

WORKSPACE="/path/to/KTAscendRL"
CONDA_BASE="/path/to/workspace/miniforge3"
ENV_NAME="verl-megatron"
PYTHON="$CONDA_BASE/envs/$ENV_NAME/bin/python"
RAY_PORT="${RAY_PORT:-6379}"
RAY_DASHBOARD_PORT="${RAY_DASHBOARD_PORT:-8265}"
NNODES="${NNODES:-2}"
N_GPUS_PER_NODE="${N_GPUS_PER_NODE:-16}"
N_CPUS_PER_NODE="${N_CPUS_PER_NODE:-$(nproc 2>/dev/null || echo 128)}"
RAY_START_TIMEOUT="${RAY_START_TIMEOUT:-600}"
SKIP_RAY_RESTART="${SKIP_RAY_RESTART:-0}"
START_SANDBOX="${START_SANDBOX:-1}"
SANDBOX_PORT="${SANDBOX_PORT:-8080}"
HOST="$(hostname)"

export PATH="$CONDA_BASE/envs/$ENV_NAME/bin:$CONDA_BASE/bin:$PATH"
export PYTHONPATH="$WORKSPACE/verl:$WORKSPACE/third_party_megatron/Megatron-LM:${PYTHONPATH:-}"
export PYTHONNOUSERSITE=1

build_visible_devices() {
    local n="$1"
    "$PYTHON" - "$n" <<'PY'
import sys

n = int(sys.argv[1])
print(",".join(str(i) for i in range(n)))
PY
}

# Match verl's NPU examples: keep all local NPUs visible to worker processes and
# let verl/vLLM assign per-rank device groups explicitly.
export RAY_EXPERIMENTAL_NOSET_ASCEND_RT_VISIBLE_DEVICES="${RAY_EXPERIMENTAL_NOSET_ASCEND_RT_VISIBLE_DEVICES:-1}"
export ASCEND_RT_VISIBLE_DEVICES="${ASCEND_RT_VISIBLE_DEVICES:-$(build_visible_devices "$N_GPUS_PER_NODE")}"
export HCCL_HOST_SOCKET_PORT_RANGE="${HCCL_HOST_SOCKET_PORT_RANGE:-60000-60050}"
export HCCL_NPU_SOCKET_PORT_RANGE="${HCCL_NPU_SOCKET_PORT_RANGE:-61000-61050}"
export DISABLE_L2_CACHE="${DISABLE_L2_CACHE:-1}"

set +eu
source /usr/local/Ascend/ascend-toolkit/set_env.sh 2>/dev/null || true
source /usr/local/Ascend/nnal/atb/set_env.sh 2>/dev/null || true
source /usr/local/Ascend/nnal/asdsip/set_env.sh 2>/dev/null || true
set -eu

LOG_DIR="$WORKSPACE/logs"
mkdir -p "$LOG_DIR"

cluster_name() {
    local h="$1"
    h="$(echo "$h" | sed -E 's/-(master|worker)-[0-9]+$//')"
    echo "$h"
}

CLUSTER_NAME="${CLUSTER_NAME:-$(cluster_name "$HOST")}"
DONE_FILE="$LOG_DIR/.ray_${CLUSTER_NAME}_done"
LOGFILE="$LOG_DIR/code_rl_30b_cluster_${CLUSTER_NAME}_${HOST}.log"
exec > >(stdbuf -oL tee -a "$LOGFILE") 2> >(stdbuf -oL tee -a "$LOGFILE" >&2)

detect_role() {
    if [ -n "${NODE_ROLE:-}" ]; then
        echo "$NODE_ROLE"
    elif [ -n "${ROLE:-}" ]; then
        echo "$ROLE"
    elif [[ "$HOST" == *"-master-"* || "$HOST" == *"master"* ]]; then
        echo "master"
    else
        echo "worker"
    fi
}

derive_head_host() {
    if [ -n "${HEAD_HOST:-}" ]; then
        echo "$HEAD_HOST"
    elif [ -n "${MASTER_ADDR:-}" ]; then
        echo "$MASTER_ADDR"
    elif [[ "$HOST" == *"-master-"* ]]; then
        echo "$HOST"
    elif [[ "$HOST" == *"-worker-"* ]]; then
        echo "$HOST" | sed -E 's/-worker-[0-9]+$/-master-0/'
    else
        echo "${CLUSTER_NAME}-master-0"
    fi
}

first_ip() {
    hostname -I | awk '{print $1}'
}

resolve_host() {
    local host="$1"
    "$PYTHON" - "$host" <<'PY'
import socket
import sys

host = sys.argv[1]
try:
    infos = socket.getaddrinfo(host, None, socket.AF_INET, socket.SOCK_STREAM)
    print(infos[0][4][0])
except Exception:
    print(host)
PY
}

wait_for_port() {
    local host="$1"
    local port="$2"
    local timeout="$3"
    "$PYTHON" - "$host" "$port" "$timeout" <<'PY'
import socket
import sys
import time

host = sys.argv[1]
port = int(sys.argv[2])
deadline = time.time() + int(sys.argv[3])
last = None
while time.time() < deadline:
    try:
        with socket.create_connection((host, port), timeout=5):
            print(f"OK: {host}:{port} is reachable")
            sys.exit(0)
    except Exception as exc:
        last = exc
        time.sleep(5)
print(f"ERROR: timed out waiting for {host}:{port}: {last}", file=sys.stderr)
sys.exit(1)
PY
}

wait_for_cluster_resources() {
    local address="$1"
    local required_npu="$2"
    local timeout="$3"
    "$PYTHON" - "$address" "$required_npu" "$timeout" <<'PY'
import sys
import time

import ray

address = sys.argv[1]
required_npu = float(sys.argv[2])
deadline = time.time() + int(sys.argv[3])
ray.init(address=address, ignore_reinit_error=True)
while time.time() < deadline:
    resources = ray.cluster_resources()
    npu = float(resources.get("NPU", 0))
    print(f"Ray cluster resources: {resources}")
    if npu >= required_npu:
        sys.exit(0)
    time.sleep(10)
print(f"ERROR: only {npu} NPU available, need {required_npu}", file=sys.stderr)
sys.exit(1)
PY
}

cleanup() {
    local rc=$?
    if [ "$ROLE_NAME" = "master" ]; then
        touch "$DONE_FILE" 2>/dev/null || true
    fi
    ray stop --force 2>/dev/null || true
    exit "$rc"
}

ROLE_NAME="$(detect_role)"
HEAD_HOST="$(derive_head_host)"
if [ "$ROLE_NAME" = "master" ]; then
    HEAD_IP="${HEAD_IP:-$(first_ip)}"
else
    HEAD_IP="${HEAD_IP:-$(resolve_host "$HEAD_HOST")}"
fi
RAY_ADDRESS="${RAY_ADDRESS:-$HEAD_IP:$RAY_PORT}"

trap cleanup EXIT

echo "=========================================="
echo "$(date '+%F %T') Code RL 30B cluster entry"
echo "  host:       $HOST"
echo "  role:       $ROLE_NAME"
echo "  cluster:    $CLUSTER_NAME"
echo "  head_host:  $HEAD_HOST"
echo "  head_ip:    $HEAD_IP"
echo "  ray:        $RAY_ADDRESS"
echo "  nnodes:     $NNODES"
echo "  npus/node:  $N_GPUS_PER_NODE"
echo "  cpus/node:  $N_CPUS_PER_NODE"
echo "  log:        $LOGFILE"
echo "=========================================="

"$PYTHON" - <<'PY'
import importlib
import verl

iu = importlib.import_module("verl.utils.import_utils")
print("verl:", verl.__file__)
print("load_extern_object:", hasattr(iu, "load_extern_object"))
if "third_party_megatron/verl" in (verl.__file__ or ""):
    raise SystemExit("wrong verl path: third_party_megatron/verl")
if not hasattr(iu, "load_extern_object"):
    raise SystemExit("wrong verl version: missing load_extern_object")
PY

if [ "$SKIP_RAY_RESTART" != "1" ]; then
    ray stop --force 2>/dev/null || true
    sleep 2
fi

if [ "$ROLE_NAME" = "master" ]; then
    rm -f "$DONE_FILE"
    echo "$(date '+%F %T') starting Ray head on $HEAD_IP:$RAY_PORT"
    ray start --head \
        --node-ip-address="$HEAD_IP" \
        --port="$RAY_PORT" \
        --dashboard-host=0.0.0.0 \
        --dashboard-port="$RAY_DASHBOARD_PORT" \
        --disable-usage-stats \
        --num-cpus="$N_CPUS_PER_NODE" \
        --resources="{\"NPU\": $N_GPUS_PER_NODE}"

    wait_for_cluster_resources "$RAY_ADDRESS" "$((NNODES * N_GPUS_PER_NODE))" "$RAY_START_TIMEOUT"
    ray status --address="$RAY_ADDRESS" || true

    export NNODES
    export N_GPUS_PER_NODE
    export RAY_ADDRESS
    export START_SANDBOX
    export SANDBOX_PORT
    export SANDBOX_URL="${SANDBOX_URL:-http://${HEAD_IP}:${SANDBOX_PORT}/run_code}"
    export CLUSTER_RUN=1
    export MODEL_SIZE="${MODEL_SIZE:-30b}"
    export EXP_NAME="${EXP_NAME:-code_rl_30b_megatron_$(date +%m%d_%H%M)}"

    echo "$(date '+%F %T') launching training: EXP_NAME=$EXP_NAME SANDBOX_URL=$SANDBOX_URL"
    bash "$WORKSPACE/scripts/submit_code_rl_megatron.sh"
else
    echo "$(date '+%F %T') waiting for Ray head $RAY_ADDRESS"
    wait_for_port "$HEAD_IP" "$RAY_PORT" "$RAY_START_TIMEOUT"
    echo "$(date '+%F %T') joining Ray cluster"
    ray start --address="$RAY_ADDRESS" --num-cpus="$N_CPUS_PER_NODE" --resources="{\"NPU\": $N_GPUS_PER_NODE}"
    ray status --address="$RAY_ADDRESS" || true

    echo "$(date '+%F %T') worker joined; waiting for master completion marker: $DONE_FILE"
    while [ ! -f "$DONE_FILE" ]; do
        sleep 30
        ray status --address="$RAY_ADDRESS" >/dev/null 2>&1 || true
    done
    echo "$(date '+%F %T') master completion marker found; worker exiting"
fi
