#!/usr/bin/env python3
"""Patch exported Qwen3-MoE HF directories for serving/evaluation.

Some MindSpeed/Megatron -> HF exports keep only ``<|endoftext|>`` as EOS.
For Qwen3 chat models, serving should also stop on ``<|im_end|>``.  Without
that, vLLM generations can run until ``max_tokens`` and repeatedly copy the
prompt, which makes LCB/BrowseComp scores meaningless.
"""

from __future__ import annotations

import argparse
import json
import shutil
from datetime import datetime
from pathlib import Path
from typing import Any


DEFAULT_EOS_IDS = [151645, 151643]  # <|im_end|>, <|endoftext|>
DEFAULT_BOS_ID = 151643
DEFAULT_PAD_ID = 151643


def load_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def dump_json(path: Path, data: dict[str, Any]) -> None:
    with path.open("w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
        f.write("\n")


def backup(path: Path, suffix: str, dry_run: bool) -> None:
    if dry_run or not path.exists():
        return
    backup_path = path.with_name(f"{path.name}.bak.{suffix}")
    if not backup_path.exists():
        shutil.copy2(path, backup_path)


def patch_file(path: Path, updates: dict[str, Any], dry_run: bool, suffix: str) -> list[str]:
    if not path.exists():
        return []
    data = load_json(path)
    changed: list[str] = []
    for key, value in updates.items():
        if data.get(key) != value:
            changed.append(f"{path.name}:{key}: {data.get(key)!r} -> {value!r}")
            data[key] = value
    if changed:
        backup(path, suffix, dry_run)
        if not dry_run:
            dump_json(path, data)
    return changed


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model_dirs", nargs="+", help="Exported HuggingFace model directories to patch")
    parser.add_argument("--eos-token-ids", default="151645,151643")
    parser.add_argument("--bos-token-id", type=int, default=DEFAULT_BOS_ID)
    parser.add_argument("--pad-token-id", type=int, default=DEFAULT_PAD_ID)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    eos_ids = [int(x) for x in args.eos_token_ids.split(",") if x.strip()]
    if not eos_ids:
        raise SystemExit("ERROR: --eos-token-ids must not be empty")

    suffix = datetime.utcnow().strftime("%Y%m%d%H%M%S")
    config_updates = {
        "eos_token_id": eos_ids[0],
        "bos_token_id": args.bos_token_id,
        "pad_token_id": args.pad_token_id,
    }
    generation_updates = {
        "eos_token_id": eos_ids,
        "bos_token_id": args.bos_token_id,
        "pad_token_id": args.pad_token_id,
    }

    any_changed = False
    for model_dir_str in args.model_dirs:
        model_dir = Path(model_dir_str)
        if not model_dir.is_dir():
            raise SystemExit(f"ERROR: not a directory: {model_dir}")
        if not (model_dir / "config.json").exists():
            raise SystemExit(f"ERROR: missing config.json under: {model_dir}")

        print(f"==> {model_dir}")
        changes = []
        changes.extend(patch_file(model_dir / "config.json", config_updates, args.dry_run, suffix))
        changes.extend(patch_file(model_dir / "generation_config.json", generation_updates, args.dry_run, suffix))
        if changes:
            any_changed = True
            for change in changes:
                print(f"  {change}")
        else:
            print("  already patched")

    if args.dry_run:
        print("dry-run only; no files were modified")
    elif any_changed:
        print("patch complete")


if __name__ == "__main__":
    main()
