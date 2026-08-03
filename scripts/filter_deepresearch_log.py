#!/usr/bin/env python3
"""Compact DeepResearch/Search-R1 logs for cluster stdout while preserving raw logs elsewhere."""

from __future__ import annotations

import sys
import signal

from summarize_deepresearch_log import clean_line, fmt, parse_step_metrics


IMPORTANT_NEEDLES = (
    "local_global_step_folder",
    "Final validation metrics",
    "ERROR",
    "Traceback",
    "Fatal Python error",
    "SIGABRT",
    "resource_tracker",
    "command not found",
)
IGNORE_NEEDLES = (
    "Failed to import Triton kernels",
)


def compact_step(step: int, metrics: dict[str, float]) -> str:
    fields = [
        f"step={step}",
        f"score={fmt(metrics.get('critic/score/mean'))}",
        f"score_max={fmt(metrics.get('critic/score/max'))}",
    ]
    val_acc = metrics.get("val-core/searchR1_nq/acc/mean@1")
    if val_acc is not None:
        fields.append(f"val_acc={fmt(val_acc)}")
    fields.extend(
        [
            f"turns={fmt(metrics.get('num_turns/mean'))}",
            f"resp={fmt(metrics.get('response_length/mean'))}/{fmt(metrics.get('response_length/max'))}",
            f"abort={fmt(metrics.get('response/aborted_ratio'))}",
            f"kl={fmt(metrics.get('actor/kl_loss'))}",
            f"grad={fmt(metrics.get('actor/grad_norm'))}",
            f"step_s={fmt(metrics.get('timing_s/step'))}",
            f"gen_s={fmt(metrics.get('timing_s/gen'))}",
            f"tool_s={fmt(metrics.get('timing_s/agent_loop/tool_calls/mean'))}",
            f"mem={fmt(metrics.get('perf/max_memory_allocated_gb'))}/{fmt(metrics.get('perf/max_memory_reserved_gb'))}GB",
        ]
    )
    return " | ".join(fields)


def should_print(line: str) -> bool:
    return any(needle in line for needle in IMPORTANT_NEEDLES) and not any(
        needle in line for needle in IGNORE_NEEDLES
    )


def main() -> int:
    signal.signal(signal.SIGPIPE, signal.SIG_DFL)
    for raw_line in sys.stdin:
        line = clean_line(raw_line)
        parsed = parse_step_metrics(line)
        if parsed is not None:
            step, metrics = parsed
            print(compact_step(step, metrics), flush=True)
        elif should_print(line):
            print(line[:500], flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
