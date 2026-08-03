"""Optional runtime patches for KTAscendRL operational scripts.

Python imports `sitecustomize` automatically when this directory is present on
PYTHONPATH. Keep every patch behind an explicit environment flag.
"""

from __future__ import annotations

import os
import sys


def patch_vllm_ascend_moe_renorm() -> None:
    if os.environ.get("KTASCEND_PATCH_MOE_RENORM", "0") != "1":
        return

    try:
        from vllm_ascend.ops.fused_moe import experts_selector
    except Exception as exc:  # pragma: no cover - best-effort runtime patch
        print(f"[KTAscendRL] WARNING: failed to import vllm_ascend experts_selector: {exc}", file=sys.stderr)
        return

    original_check = experts_selector.check_npu_moe_gating_top_k

    def check_npu_moe_gating_top_k(*args, **kwargs):
        renormalize = kwargs.get("renormalize")
        if renormalize is None and len(args) >= 3:
            renormalize = args[2]
        if renormalize:
            return False
        return original_check(*args, **kwargs)

    experts_selector.check_npu_moe_gating_top_k = check_npu_moe_gating_top_k
    print(
        "[KTAscendRL] patched vllm_ascend MoE routing: renormalized top-k uses native path",
        file=sys.stderr,
    )


patch_vllm_ascend_moe_renorm()
