"""Code-R1-style prompt wrapper for the existing CodeRL parquet files.

This keeps the large local parquet files unchanged and injects the Code-R1
response protocol at dataset read time.
"""

from __future__ import annotations

import copy
import os

from verl.utils.dataset.rl_dataset import RLHFDataset


ANSWER_ONLY_SYSTEM_PROMPT = """You are a helpful programming assistant. Provide the final answer in <answer>...</answer>. The <answer> section must contain exactly one complete Python solution in one markdown code block. Do not include examples, test calls, sample usage, or text after </answer>."""

THINK_ANSWER_SYSTEM_PROMPT = """You are a helpful programming assistant. First write concise reasoning in <think>...</think>, then provide the final answer in <answer>...</answer>. The <think> section should be short and focus on the algorithm and edge cases. The <answer> section must contain exactly one complete Python solution in one markdown code block. Do not include examples, test calls, sample usage, or text after </answer>."""

LCB_CODE_SYSTEM_PROMPT = """You are a competitive programming assistant. Return exactly one complete Python solution in a single markdown code block. Do not include explanations, examples, test calls, sample usage, or text after the code block."""

ANSWER_ONLY_USER_SUFFIX = """\

Respond exactly in this format:
<answer>
```python
# complete solution
```
</answer>"""

THINK_ANSWER_USER_SUFFIX = """\

Respond exactly in this format:
<think>
Concise algorithm reasoning and edge-case checks.
</think>
<answer>
```python
# complete solution
```
</answer>"""

LCB_CODE_USER_SUFFIX = """\

Enclose your complete Python solution within delimiters as follows.
```python
# complete solution
```"""


def _prompt_mode() -> str:
    mode = os.environ.get("CODE_R1_PROMPT_MODE", os.environ.get("CODE_R1_PROTOCOL", "answer")).strip().lower()
    aliases = {
        "answer": "answer",
        "answer_only": "answer",
        "no_think": "answer",
        "think": "think_answer",
        "thinking": "think_answer",
        "think_answer": "think_answer",
        "think+answer": "think_answer",
        "lcb": "lcb_code",
        "lcb_code": "lcb_code",
        "code_fence": "lcb_code",
        "codefence": "lcb_code",
        "evalscope": "lcb_code",
    }
    if mode not in aliases:
        raise ValueError(f"Unsupported CODE_R1_PROMPT_MODE={mode!r}; expected answer, think_answer, or lcb_code")
    return aliases[mode]


def _default_system_prompt() -> str:
    mode = _prompt_mode()
    if mode == "think_answer":
        return THINK_ANSWER_SYSTEM_PROMPT
    if mode == "lcb_code":
        return LCB_CODE_SYSTEM_PROMPT
    return ANSWER_ONLY_SYSTEM_PROMPT


def _default_user_suffix() -> str:
    mode = _prompt_mode()
    if mode == "think_answer":
        return THINK_ANSWER_USER_SUFFIX
    if mode == "lcb_code":
        return LCB_CODE_USER_SUFFIX
    return ANSWER_ONLY_USER_SUFFIX


class CodeR1PromptDataset(RLHFDataset):
    """Inject Code-R1-style system/user instructions without rewriting data."""

    def _build_messages(self, example: dict):
        example = copy.deepcopy(example)
        messages = example[self.prompt_key]
        if not messages:
            return messages

        if messages[0].get("role") != "system":
            messages = [{"role": "system", "content": os.environ.get("CODE_R1_SYSTEM_PROMPT", _default_system_prompt())}] + messages

        suffix = os.environ.get("CODE_R1_USER_SUFFIX", _default_user_suffix())
        if suffix:
            for message in reversed(messages):
                if message.get("role") == "user" and isinstance(message.get("content"), str):
                    if (
                        "Respond exactly in this format:" not in message["content"]
                        and "Enclose your complete Python solution" not in message["content"]
                    ):
                        message["content"] = message["content"].rstrip() + "\n\n" + suffix.strip()
                    break

        example[self.prompt_key] = messages
        return super()._build_messages(example)
