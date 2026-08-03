#!/usr/bin/env python3
"""Run EvalScope LiveCodeBench against a local JSONL slice.

EvalScope 1.7.0's LiveCodeBench adapter treats an existing local path as a
local Hugging Face dataset, not as raw JSONL. This runner switches only that
loading path to EvalScope's LocalDataLoader, keeping the benchmark adapter and
metrics unchanged.
"""

from __future__ import annotations

import argparse
import json
from typing import Any

from evalscope.api.benchmark.adapters.default_data_adapter import DefaultDataAdapter
from evalscope.api.messages import ChatMessageAssistant
from evalscope.benchmarks.live_code_bench.live_code_bench_adapter import LiveCodeBenchAdapter
from evalscope.run import run_task

DEFAULT_PROMPT_TEMPLATE = "### Question:\n{question_content}\n\n{format_prompt} ### Answer: (use the provided format with backticks)\n\n"


def _load_lcb_from_jsonl(self: LiveCodeBenchAdapter, **_: Any):
    return DefaultDataAdapter.load_from_disk(self, use_local_loader=True)


def _truncate_first_code_block(text: str) -> str:
    start = text.find("```")
    if start < 0:
        return text
    newline = text.find("\n", start + 3)
    if newline < 0:
        return text
    end = text.find("```", newline + 1)
    if end < 0:
        return text
    return text[: end + 3].rstrip() + "\n"


def _message_role(message: Any) -> str | None:
    if isinstance(message, dict):
        return message.get("role")
    return getattr(message, "role", None)


def _append_text_to_message(message: Any, text: str) -> Any:
    if isinstance(message, dict):
        patched = dict(message)
        patched["content"] = f"{patched.get('content') or ''}{text}"
        return patched
    patched = message.model_copy(deep=True)
    patched.text = f"{patched.text or ''}{text}"
    return patched


def _with_assistant_prefill(sample: Any, assistant_prefill: str) -> Any:
    if not assistant_prefill or not isinstance(sample.input, list):
        return sample

    messages = list(sample.input)
    if messages and _message_role(messages[-1]) == "assistant":
        messages[-1] = _append_text_to_message(messages[-1], assistant_prefill)
    else:
        messages.append(ChatMessageAssistant(content=assistant_prefill))

    return sample.model_copy(update={"input": messages})


def _make_lcb_inference(assistant_prefill: str | None = None, truncate_first_code_block: bool = False):
    original = DefaultDataAdapter._on_inference

    def _on_inference(self: LiveCodeBenchAdapter, model, sample):
        if assistant_prefill:
            sample = _with_assistant_prefill(sample, assistant_prefill)
        model_output = original(self, model, sample)
        if truncate_first_code_block:
            model_output.completion = _truncate_first_code_block(model_output.completion)
        return model_output

    return _on_inference


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="Qwen3-4B-Instruct-2507")
    parser.add_argument("--api-url", default="http://127.0.0.1:30141/v1")
    parser.add_argument("--api-key", default="EMPTY")
    parser.add_argument("--local-path", default="data/evalscope_lcb_local")
    parser.add_argument("--subset", default="official_v6_20250201_20250531")
    parser.add_argument("--work-dir", required=True)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--max-tokens", type=int, default=32768)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--top-p", type=float, default=None)
    parser.add_argument("--top-k", type=int, default=None)
    parser.add_argument("--min-p", type=float, default=None)
    parser.add_argument("--presence-penalty", type=float, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--api-timeout", type=float, default=None)
    parser.add_argument("--stream", action="store_true")
    parser.add_argument("--stop-seq", action="append", default=None)
    parser.add_argument(
        "--truncate-first-code-block",
        action="store_true",
        help="Keep only the first complete markdown code block before EvalScope extracts/runs code.",
    )
    parser.add_argument("--review-timeout", type=int, default=30)
    parser.add_argument("--repeats", type=int, default=None, help="n samples per problem (averaged pass@1)")
    parser.add_argument("--eval-batch-size", type=int, default=1)
    parser.add_argument("--system-prompt", default=None)
    parser.add_argument("--prompt-template", default=None)
    parser.add_argument("--prompt-prefix", default=None)
    parser.add_argument("--assistant-prefill", default=None)
    parser.add_argument("--extra-body", default=None, help="JSON object passed through generation_config.extra_body")
    parser.add_argument("--debug", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    LiveCodeBenchAdapter.load_from_disk = _load_lcb_from_jsonl
    if args.assistant_prefill or args.truncate_first_code_block:
        LiveCodeBenchAdapter._on_inference = _make_lcb_inference(
            assistant_prefill=args.assistant_prefill,
            truncate_first_code_block=args.truncate_first_code_block,
        )

    dataset_cfg = {
        "local_path": args.local_path,
        "subset_list": [args.subset],
        "review_timeout": args.review_timeout,
        "extra_params": {"debug": args.debug},
    }
    if args.system_prompt:
        dataset_cfg["system_prompt"] = args.system_prompt
    if args.prompt_template:
        dataset_cfg["prompt_template"] = args.prompt_template
    elif args.prompt_prefix:
        dataset_cfg["prompt_template"] = f"{args.prompt_prefix}{DEFAULT_PROMPT_TEMPLATE}"

    generation_cfg = {
        "temperature": args.temperature,
        "max_tokens": args.max_tokens,
    }
    if args.top_p is not None:
        generation_cfg["top_p"] = args.top_p
    if args.top_k is not None:
        generation_cfg["top_k"] = args.top_k
    if args.presence_penalty is not None:
        generation_cfg["presence_penalty"] = args.presence_penalty
    if args.seed is not None:
        generation_cfg["seed"] = args.seed
    if args.api_timeout is not None:
        generation_cfg["timeout"] = args.api_timeout
    if args.stream:
        generation_cfg["stream"] = True
    if args.stop_seq:
        generation_cfg["stop_seqs"] = args.stop_seq
    if args.extra_body:
        generation_cfg["extra_body"] = json.loads(args.extra_body)
    if args.min_p is not None:
        generation_cfg.setdefault("extra_body", {})["min_p"] = args.min_p

    cfg = {
        "model": args.model,
        "api_url": args.api_url,
        "api_key": args.api_key,
        "eval_type": "server",
        "datasets": ["live_code_bench"],
        "dataset_hub": "local",
        "dataset_args": {"live_code_bench": dataset_cfg},
        "generation_config": generation_cfg,
        "limit": args.limit,
        "eval_batch_size": args.eval_batch_size,
        "work_dir": args.work_dir,
        "no_timestamp": True,
        "debug": args.debug,
    }
    if args.repeats:
        cfg["repeats"] = args.repeats
    run_task(cfg)


if __name__ == "__main__":
    main()
