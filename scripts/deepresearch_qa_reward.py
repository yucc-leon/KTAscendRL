"""Custom reward for Search-R1-style multi-hop QA training.

Drop-in replacement for verl's default search_r1_like_qa_em.compute_score that
keeps the same <answer>...</answer> extraction but returns a denser score:

    score = max(EM, F1_weight * token_F1)

Default EM is 1.0 (full credit when the answer matches exactly). F1_weight
defaults to 0.5 — partial credit for partially correct answers, but never
exceeding a clean EM. The intent is to lift critic/score/mean off zero in
early training so policy updates actually get a non-trivial gradient.

Wire it into the GRPO runner with hydra overrides:

    custom_reward_function.path=$WORKSPACE/scripts/deepresearch_qa_reward.py
    custom_reward_function.name=compute_score

Environment knobs (read at module import time):

    DR_REWARD_F1_WEIGHT       default 0.5
    DR_REWARD_FORMAT_BONUS    default 0.0  (extra score for emitting a valid
                                            <answer>...</answer> at all, on top
                                            of EM/F1; capped at 1.0)
    DR_REWARD_PRINT_PROB      default 1/64 chance to dump one example per call
"""

from __future__ import annotations

import os
import random
import re
import string
from collections import Counter
from typing import Iterable

F1_WEIGHT = float(os.environ.get("DR_REWARD_F1_WEIGHT", "0.5"))
FORMAT_BONUS = float(os.environ.get("DR_REWARD_FORMAT_BONUS", "0.0"))
PRINT_PROB_DENOM = max(1, int(os.environ.get("DR_REWARD_PRINT_PROB", "64")))


_PUNCT = set(string.punctuation)
_ARTICLE_RE = re.compile(r"\b(a|an|the)\b")
_ANSWER_RE = re.compile(r"<answer>(.*?)</answer>", re.DOTALL)


def _normalize(text: str) -> str:
    text = text.lower()
    text = "".join(ch for ch in text if ch not in _PUNCT)
    text = _ARTICLE_RE.sub(" ", text)
    return " ".join(text.split())


def _extract_answer(solution_str: str) -> str | None:
    matches = list(_ANSWER_RE.finditer(solution_str))
    if not matches:
        return None
    return matches[-1].group(1).strip()


def _em(prediction: str, golden_answers: Iterable[str]) -> float:
    np_pred = _normalize(prediction)
    for g in golden_answers:
        if _normalize(g) == np_pred:
            return 1.0
    return 0.0


def _f1(prediction: str, golden_answers: Iterable[str]) -> float:
    pred_toks = _normalize(prediction).split()
    if not pred_toks:
        return 0.0
    best = 0.0
    for g in golden_answers:
        gold_toks = _normalize(g).split()
        if not gold_toks:
            continue
        common = Counter(pred_toks) & Counter(gold_toks)
        num_same = sum(common.values())
        if num_same == 0:
            continue
        p = num_same / len(pred_toks)
        r = num_same / len(gold_toks)
        best = max(best, 2 * p * r / (p + r))
    return best


def _as_list(targets) -> list[str]:
    if isinstance(targets, str):
        return [targets]
    return list(targets)


def compute_score(data_source, solution_str, ground_truth, extra_info=None, **_unused):
    """Verl custom_reward_function entrypoint.

    Returns a float in [0, 1]. Verl's naive reward manager will accept a scalar
    directly; if a richer dict is needed elsewhere, this function can be
    extended without changing the wiring.
    """
    targets = _as_list(ground_truth.get("target", []))
    answer = _extract_answer(solution_str)

    if answer is None:
        score = 0.0
    else:
        em = _em(answer, targets)
        if em >= 1.0:
            score = 1.0
        else:
            f1 = _f1(answer, targets)
            score = max(em, F1_WEIGHT * f1)
            if FORMAT_BONUS > 0:
                score = min(1.0, score + FORMAT_BONUS)

    if random.randint(1, PRINT_PROB_DENOM) == 1:
        print("[DR-reward] --------------------------------", flush=True)
        print(f"[DR-reward] data_source={data_source}", flush=True)
        print(f"[DR-reward] gold={targets}", flush=True)
        print(f"[DR-reward] extracted={answer!r}", flush=True)
        print(f"[DR-reward] score={score:.4f}  (F1_WEIGHT={F1_WEIGHT})", flush=True)

    return score
