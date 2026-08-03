#!/bin/bash
# Check whether a Python environment can run the official LiveCodeBench runner.
set -euo pipefail

if [ "$#" -gt 0 ]; then
    PYTHONS=("$@")
else
    PYTHONS=(
        "/path/to/workspace/miniforge3/envs/verl-rl-train/bin/python"
        "/path/to/workspace/miniforge3/envs/verl-megatron/bin/python"
    )
fi

STATUS=0
LCB_SRC="${LCB_SRC:-}"
LCB_HF_ENDPOINT="${LCB_HF_ENDPOINT:-https://huggingface.co}"
export HF_ENDPOINT="$LCB_HF_ENDPOINT"
if [ -n "$LCB_SRC" ]; then
    if [ ! -d "$LCB_SRC/lcb_runner/runner" ]; then
        echo "ERROR: LCB_SRC must point to a full LiveCodeBench checkout containing lcb_runner/runner: $LCB_SRC"
        exit 1
    fi
    export PYTHONPATH="$LCB_SRC${PYTHONPATH:+:$PYTHONPATH}"
fi

for PYTHON in "${PYTHONS[@]}"; do
    echo "=========================================="
    echo "LiveCodeBench env check: $PYTHON"
    echo "LCB_SRC: ${LCB_SRC:-<site-packages>}"
    if [ ! -x "$PYTHON" ]; then
        echo "ERROR: python not executable: $PYTHON"
        STATUS=1
        continue
    fi

    "$PYTHON" - <<'PY' || STATUS=1
import importlib.metadata as metadata
import importlib.util
import sys

print(f"executable: {sys.executable}")
for module in ("lcb_runner", "livecodebench"):
    spec = importlib.util.find_spec(module)
    print(f"{module}: {'OK ' + str(spec.origin) if spec else 'MISSING'}")
for dist in ("livecodebench", "lcb_runner", "nvidia-livecodebench"):
    try:
        print(f"dist {dist}: {metadata.version(dist)}")
    except metadata.PackageNotFoundError:
        print(f"dist {dist}: MISSING")
PY

    if ! "$PYTHON" -c "import lcb_runner" >/dev/null 2>&1; then
        echo "ERROR: lcb_runner is not importable."
        echo "Use a full LiveCodeBench source checkout and pass LCB_SRC=/path/to/LiveCodeBench."
        STATUS=1
        continue
    fi

    HELP_FILE="$(mktemp)"
    if (cd "${LCB_SRC:-.}" && "$PYTHON" -m lcb_runner.runner.main --help >"$HELP_FILE" 2>&1); then
        echo "runner help: OK"
    else
        echo "ERROR: python -m lcb_runner.runner.main --help failed"
        sed -n '1,120p' "$HELP_FILE"
        rm -f "$HELP_FILE"
        STATUS=1
        continue
    fi

    for flag in --local_model_path --evaluate --tensor_parallel_size --release_version --start_date --debug; do
        if grep -q -- "$flag" "$HELP_FILE"; then
            echo "flag $flag: OK"
        else
            echo "ERROR: expected flag missing: $flag"
            STATUS=1
        fi
    done

    for unsupported in --backend --base_url --url --out_dir --output_dir; do
        if grep -q -- "$unsupported" "$HELP_FILE"; then
            echo "WARNING: unexpected external-server/output flag present: $unsupported"
        else
            echo "unsupported flag absent as expected: $unsupported"
        fi
    done
    rm -f "$HELP_FILE"
done

exit "$STATUS"
