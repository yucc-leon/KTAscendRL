#!/usr/bin/env bash
set -uo pipefail
WS=/path/to/KTAscendRL; cd "$WS"
CB=/path/to/workspace/miniforge3; mkdir -p logs
cleanup(){ [ -n "${SBX:-}" ] && kill "$SBX" 2>/dev/null; }
trap cleanup EXIT INT TERM
echo "$(date '+%T') start sandbox..."
( cd "$WS/SandboxFusion" && "$CB/envs/sandbox/bin/python" -m uvicorn sandbox.server.server:app \
   --host 0.0.0.0 --port 8080 --log-level warning ) > logs/ref_ceiling_sandbox.log 2>&1 &
SBX=$!
for i in $(seq 1 40); do curl -s http://127.0.0.1:8080/v1/ping 2>/dev/null | grep -q pong && { echo "sandbox ready"; break; }; sleep 2; [ "$i" -eq 40 ] && { echo "ERR sandbox"; tail -30 logs/ref_ceiling_sandbox.log; exit 1; }; done
"$CB/envs/verl-megatron/bin/python" "$WS/scripts/ref_solution_ceiling.py" --n 30 2>&1 | tee logs/ref_ceiling.log
echo "REF_CEILING_DONE"
