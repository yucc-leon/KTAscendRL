#!/usr/bin/env python3
"""Summarize DeepResearch/Search-R1 training logs into decision-oriented signals."""

from __future__ import annotations

import argparse
import re
import statistics
from collections import Counter
from pathlib import Path


ANSI_RE = re.compile(r"\x1b\[[0-?]*[ -/]*[@-~]")
RAY_PREFIX_RE = re.compile(r"^\([^)]* pid=\d+\)\s*")
STEP_RE = re.compile(r"\bstep:(\d+)\s+-\s+(.*)")
STATUS_RE = re.compile(r"Training command exited with status\s+(\d+)")
CKPT_RE = re.compile(r"local_global_step_folder:\s*(\S+)")
HTTP_RE = re.compile(r'"\w+\s+[^"]+\s+HTTP/\d(?:\.\d)?"\s+(\d{3})')

SCRIPT_DIR = Path(__file__).resolve().parent
WORKSPACE = SCRIPT_DIR.parent


def clean_line(line: str) -> str:
    line = ANSI_RE.sub("", line.rstrip("\n"))
    return RAY_PREFIX_RE.sub("", line)


def to_float(value: str) -> float | None:
    value = value.strip()
    try:
        return float(value)
    except ValueError:
        return None


def fmt(value: float | None) -> str:
    if value is None:
        return "n/a"
    if abs(value) >= 100:
        return f"{value:.1f}"
    if abs(value) >= 10:
        return f"{value:.2f}"
    if value == 0:
        return "0"
    return f"{value:.4g}"


def parse_step_metrics(line: str) -> tuple[int, dict[str, float]] | None:
    match = STEP_RE.search(line)
    if not match:
        return None
    step = int(match.group(1))
    metrics: dict[str, float] = {}
    for chunk in match.group(2).split(" - "):
        if ":" not in chunk:
            continue
        key, raw_value = chunk.split(":", 1)
        value = to_float(raw_value)
        if value is not None:
            metrics[key.strip()] = value
    return step, metrics


def summarize_values(values: list[float]) -> str:
    if not values:
        return "n/a"
    return (
        f"avg={fmt(statistics.fmean(values))}, "
        f"min={fmt(min(values))}, "
        f"p50={fmt(statistics.median(values))}, "
        f"max={fmt(max(values))}, "
        f"last={fmt(values[-1])}"
    )


def resolve_checkpoint(path_text: str | None) -> Path | None:
    if not path_text:
        return None
    path = Path(path_text)
    if path.is_absolute():
        return path
    candidates = [
        Path.cwd() / path,
        WORKSPACE / path,
        WORKSPACE / "verl" / path,
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return WORKSPACE / "verl" / path


def read_tracker(checkpoint: Path | None) -> str | None:
    if checkpoint is None:
        return None
    tracker = checkpoint.parent / "latest_checkpointed_iteration.txt"
    if tracker.exists():
        return tracker.read_text(encoding="utf-8", errors="replace").strip()
    return None


def count_lines(lines: list[str], needle: str) -> int:
    return sum(1 for line in lines if needle in line)


def first_tail_matches(lines: list[str], patterns: tuple[str, ...], limit: int) -> list[str]:
    matches = [line for line in lines if any(pattern in line for pattern in patterns)]
    return matches[-limit:]


def print_metric_series(name: str, steps: list[tuple[int, dict[str, float]]]) -> None:
    pairs = [(step, metrics[name]) for step, metrics in steps if name in metrics]
    if not pairs:
        return
    print(f"- {name}: " + ", ".join(f"step{step}={fmt(value)}" for step, value in pairs))


def summarize_retriever_log(path: Path) -> list[str]:
    lines = [clean_line(line) for line in path.read_text(encoding="utf-8", errors="replace").splitlines()]
    http_counts = Counter()
    for line in lines:
        match = HTTP_RE.search(line)
        if match:
            http_counts[match.group(1)] += 1
    output = [f"retriever_log: {path}"]
    if http_counts:
        statuses = ", ".join(f"{status}={count}" for status, count in sorted(http_counts.items()))
        output.append(f"retriever_http: {statuses}")
    output.append(f"retriever_errors: ERROR={count_lines(lines, 'ERROR')}, Traceback={count_lines(lines, 'Traceback')}")
    return output


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log", type=Path, help="DeepResearch training log to summarize")
    parser.add_argument("--retriever-log", type=Path, help="Optional local retriever log")
    parser.add_argument("--tail-errors", type=int, default=5, help="How many final error-like lines to show")
    args = parser.parse_args()

    if not args.log.exists():
        parser.error(f"log does not exist: {args.log}")

    lines = [clean_line(line) for line in args.log.read_text(encoding="utf-8", errors="replace").splitlines()]
    steps: list[tuple[int, dict[str, float]]] = []
    statuses: list[int] = []
    checkpoint_text: str | None = None
    for line in lines:
        parsed = parse_step_metrics(line)
        if parsed is not None:
            steps.append(parsed)
        status_match = STATUS_RE.search(line)
        if status_match:
            statuses.append(int(status_match.group(1)))
        ckpt_match = CKPT_RE.search(line)
        if ckpt_match:
            checkpoint_text = ckpt_match.group(1)

    checkpoint = resolve_checkpoint(checkpoint_text)
    tracker = read_tracker(checkpoint)

    print("DeepResearch Log Summary")
    print(f"log: {args.log}")
    if statuses:
        status = statuses[-1]
        suffix = "ok" if status == 0 else "nonzero wrapper exit"
        print(f"exit_status: {status} ({suffix})")
    else:
        print("exit_status: not found")

    if steps:
        step_ids = [step for step, _ in steps]
        print(f"steps: count={len(steps)}, first={step_ids[0]}, last={step_ids[-1]}")
    else:
        print("steps: none found")

    if checkpoint_text:
        exists = checkpoint.exists() if checkpoint is not None else False
        print(f"checkpoint: {checkpoint} (exists={exists}, tracker={tracker or 'n/a'})")

    if steps:
        score_values = [metrics["critic/score/mean"] for _, metrics in steps if "critic/score/mean" in metrics]
        if score_values:
            nonzero = sum(1 for value in score_values if value != 0)
            print(
                "reward: "
                f"critic/score/mean {summarize_values(score_values)}, "
                f"nonzero_steps={nonzero}/{len(score_values)}"
            )

        print("validation:")
        printed_val = False
        for metric in (
            "val-core/searchR1_nq/acc/mean@1",
            "val-aux/searchR1_nq/reward/mean@1",
        ):
            print_metric_series(metric, steps)
            printed_val = printed_val or any(metric in metrics for _, metrics in steps)
        if not printed_val:
            print("- no validation metrics found")

        print("generation:")
        for metric in (
            "response/aborted_ratio",
            "response_length/mean",
            "response_length/max",
            "response_length/clip_ratio",
            "num_turns/mean",
        ):
            values = [metrics[metric] for _, metrics in steps if metric in metrics]
            if values:
                print(f"- {metric}: {summarize_values(values)}")

        print("timing:")
        for metric in (
            "timing_s/step",
            "timing_s/gen",
            "timing_s/agent_loop/tool_calls/mean",
            "timing_s/save_checkpoint",
            "timing_s/testing",
        ):
            values = [metrics[metric] for _, metrics in steps if metric in metrics]
            if values:
                print(f"- {metric}: {summarize_values(values)}")

        print("memory:")
        for metric in (
            "perf/max_memory_allocated_gb",
            "perf/max_memory_reserved_gb",
            "perf/cpu_memory_used_gb",
        ):
            values = [metrics[metric] for _, metrics in steps if metric in metrics]
            if values:
                print(f"- {metric}: max={fmt(max(values))}, last={fmt(values[-1])}")

    anomaly_counts = {
        "SIGABRT": count_lines(lines, "SIGABRT"),
        "Fatal Python error": count_lines(lines, "Fatal Python error"),
        "Traceback": count_lines(lines, "Traceback"),
        "Failed to decode tool call": count_lines(lines, "Failed to decode tool call"),
        "resource_tracker": count_lines(lines, "resource_tracker"),
        "command not found": count_lines(lines, "command not found"),
    }
    print("anomalies:")
    for name, count in anomaly_counts.items():
        print(f"- {name}: {count}")

    error_tail = first_tail_matches(
        lines,
        (
            "ERROR",
            "Error",
            "Traceback",
            "Fatal Python error",
            "SIGABRT",
            "command not found",
            "Training command exited",
        ),
        args.tail_errors,
    )
    if error_tail:
        print("last_error_like_lines:")
        for line in error_tail:
            print(f"- {line[:500]}")

    if args.retriever_log:
        print("retriever:")
        if args.retriever_log.exists():
            for line in summarize_retriever_log(args.retriever_log):
                print(f"- {line}")
        else:
            print(f"- missing: {args.retriever_log}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
