#!/usr/bin/env bash
set -uo pipefail; WS=/path/to/KTAscendRL; cd "$WS"; CB=/path/to/workspace/miniforge3
cleanup(){ [ -n "${SBX:-}" ] && kill "$SBX" 2>/dev/null; }; trap cleanup EXIT
( cd "$WS/SandboxFusion" && "$CB/envs/sandbox/bin/python" -m uvicorn sandbox.server.server:app --host 0.0.0.0 --port 8080 --log-level warning ) > logs/fncall_sandbox.log 2>&1 & SBX=$!
for i in $(seq 1 40); do curl -s http://127.0.0.1:8080/v1/ping 2>/dev/null|grep -q pong && break; sleep 2; done
"$CB/envs/verl-megatron/bin/python" "$WS/scripts/fncall_retest.py" 2>&1 | tee logs/fncall_retest.log
echo FNCALL_DIAG_DONE
