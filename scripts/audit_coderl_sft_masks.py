#!/usr/bin/env python3
"""Audit CodeRL SFT tokenization and loss-mask alignment.

This is a preflight diagnostic for the Megatron SFT lane. It checks the actual
assistant targets selected by the dataset/loss shift and reports Qwen-style chat
template mismatches that can otherwise be hidden by ignore_input_ids_mismatch.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import torch
from transformers import AutoTokenizer


WORKSPACE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(WORKSPACE / "verl"))

from verl.utils.dataset.multiturn_sft_dataset import MultiTurnSFTDataset  # noqa: E402


def _short(text: str, limit: int = 500) -> str:
    text = text.replace("\r\n", "\n")
    if len(text) <= limit:
        return text
    return text[: limit // 2] + "\n...[truncated]...\n" + text[-limit // 2 :]


def _messages(row: dict[str, Any], key: str) -> list[dict[str, Any]]:
    messages = row[key]
    return [dict(item) for item in messages]


def _first_mismatch(a: torch.Tensor, b: torch.Tensor) -> int | None:
    n = min(len(a), len(b))
    for i in range(n):
        if int(a[i]) != int(b[i]):
            return i
    if len(a) != len(b):
        return n
    return None


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", default="/path/to/workspace/models/Qwen3-8B-Base")
    parser.add_argument("--data-dir", default="data/coderl_robust_sft_mix_n1k_v1")
    parser.add_argument("--split", default="train", choices=["train", "validation"])
    parser.add_argument("--messages-key", default="messages")
    parser.add_argument("--enable-thinking-key", default="enable_thinking")
    parser.add_argument("--disable-enable-thinking-key", action="store_true")
    parser.add_argument("--loss-mask-style", default="qwen_megatron", choices=["assistant_only", "qwen_megatron"])
    parser.add_argument("--mask-prompt", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--mask-chatml-role", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--append-eod", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--max-length", type=int, default=8192)
    parser.add_argument("--limit", type=int, default=32)
    parser.add_argument("--print-samples", type=int, default=3)
    parser.add_argument("--strict", action="store_true", help="Exit non-zero on any mismatch or empty loss mask.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    data_path = Path(args.data_dir) / f"{args.split}.parquet"
    if not data_path.exists():
        raise FileNotFoundError(data_path)

    enable_key = "__disabled_enable_thinking__" if args.disable_enable_thinking_key else args.enable_thinking_key
    tokenizer = AutoTokenizer.from_pretrained(args.model_path, trust_remote_code=True)
    config = {
        "max_length": args.max_length,
        "truncation": "right",
        "pad_mode": "no_padding",
        "messages_key": args.messages_key,
        "enable_thinking_key": enable_key,
        "ignore_input_ids_mismatch": True,
        "loss_mask_style": args.loss_mask_style,
        "mask_prompt": args.mask_prompt,
        "mask_chatml_role": args.mask_chatml_role,
        "append_eod": args.append_eod,
    }
    dataset = MultiTurnSFTDataset(
        parquet_files=str(data_path),
        tokenizer=tokenizer,
        config=config,
        max_samples=args.limit,
    )

    stats = {
        "rows": 0,
        "empty_loss_mask": 0,
        "target_mismatch": 0,
        "full_template_mismatch": 0,
        "full_template_inserts_empty_think": 0,
        "generation_prompt_mismatch": 0,
        "loss_tokens": 0,
    }
    examples: list[dict[str, Any]] = []

    for idx in range(len(dataset)):
        row = dataset.dataframe.iloc[idx].to_dict()
        item = dataset[idx]
        input_ids = item["input_ids"]
        loss_mask = item["loss_mask"].bool()
        label = torch.roll(input_ids, shifts=-1, dims=0)
        selected = torch.roll(loss_mask, shifts=-1, dims=0)
        target_text = tokenizer.decode(label[selected], skip_special_tokens=False)
        masked_text = tokenizer.decode(input_ids[loss_mask], skip_special_tokens=False)
        messages = _messages(row, args.messages_key)
        assistant_text = str(messages[-1].get("content") or "") if messages else ""

        stats["rows"] += 1
        stats["loss_tokens"] += int(loss_mask.sum())
        if int(loss_mask.sum()) == 0:
            stats["empty_loss_mask"] += 1
        if args.loss_mask_style == "assistant_only" and target_text != masked_text:
            stats["target_mismatch"] += 1

        template_kwargs = {}
        if not args.disable_enable_thinking_key and args.enable_thinking_key in row:
            value = row.get(args.enable_thinking_key)
            if value is not None:
                template_kwargs["enable_thinking"] = bool(value)

        whole = tokenizer.apply_chat_template(
            messages,
            add_generation_prompt=False,
            tokenize=True,
            return_dict=True,
            return_tensors="pt",
            **template_kwargs,
        )["input_ids"][0]
        mismatch = _first_mismatch(input_ids, whole)
        if mismatch is not None:
            stats["full_template_mismatch"] += 1
            window = tokenizer.decode(whole[max(0, mismatch - 16) : mismatch + 32], skip_special_tokens=False)
            if "<think>\n\n</think>" in window:
                stats["full_template_inserts_empty_think"] += 1

        first_loss_positions = torch.where(loss_mask)[0]
        generation_prompt = tokenizer.apply_chat_template(
            messages[:-1],
            add_generation_prompt=True,
            tokenize=True,
            return_dict=True,
            return_tensors="pt",
            **template_kwargs,
        )["input_ids"][0]
        if len(first_loss_positions) == 0:
            generation_mismatch = None
        else:
            train_prefix = input_ids[: int(first_loss_positions[0])]
            generation_mismatch = _first_mismatch(train_prefix, generation_prompt)
            if args.loss_mask_style == "assistant_only" and generation_mismatch is not None:
                stats["generation_prompt_mismatch"] += 1

        if len(examples) < args.print_samples:
            generation_prompt_text = tokenizer.apply_chat_template(
                messages[:-1],
                add_generation_prompt=True,
                tokenize=False,
                **template_kwargs,
            )
            examples.append(
                {
                    "idx": idx,
                    "lane": row.get("lane"),
                    "source": row.get("source"),
                    "loss_tokens": int(loss_mask.sum()),
                    "target_equals_masked": target_text == masked_text if args.loss_mask_style == "assistant_only" else None,
                    "full_template_mismatch_at": mismatch,
                    "generation_prompt_mismatch_at": generation_mismatch
                    if args.loss_mask_style == "assistant_only"
                    else None,
                    "assistant_head": _short(assistant_text, 360),
                    "loss_target_head": _short(target_text, 360),
                    "generation_prompt_tail": _short(generation_prompt_text[-500:], 500),
                }
            )

    print(json.dumps({"stats": stats, "examples": examples}, ensure_ascii=False, indent=2))

    strict_failed = bool(stats["empty_loss_mask"])
    if args.loss_mask_style == "assistant_only":
        strict_failed = strict_failed or bool(stats["target_mismatch"] or stats["generation_prompt_mismatch"])

    if args.strict and strict_failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
