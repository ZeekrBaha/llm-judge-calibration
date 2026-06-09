"""Position-bias probe: re-judge each pair with the answers swapped and check
whether the judge's *content* choice is stable."""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace
from typing import Any

from llm_judge_calibration.calibration.stats import mcnemar_test
from llm_judge_calibration.data.loader import VotePair
from llm_judge_calibration.judges.base import Judge
from llm_judge_calibration.types import Verdict


def _swap(pair: VotePair) -> VotePair:
    """Return the pair with slot A and slot B exchanged."""
    return replace(
        pair,
        model_a=pair.model_b,
        model_b=pair.model_a,
        answer_a=pair.answer_b,
        answer_b=pair.answer_a,
    )


def _winner_model(pair: VotePair, verdict: Verdict) -> str | None:
    if verdict == "A":
        return pair.model_a
    if verdict == "B":
        return pair.model_b
    return None  # tie


def position_bias(judge: Judge, pairs: Sequence[VotePair]) -> dict[str, Any]:
    """Probe order sensitivity.

    For each pair we record whether the judge picked ``model_a`` in the original
    order and in the swapped order. ``flip_rate`` is the fraction of (non-tie)
    pairs whose content winner changed. McNemar tests whether those flips are
    directional (a real position bias) rather than symmetric noise.
    """
    flips = 0
    compared = 0
    b = c = 0  # discordant counts for "picked model_a"
    for pair in pairs:
        v_orig = judge.vote(pair)
        v_swap = judge.vote(_swap(pair))
        win_orig = _winner_model(pair, v_orig)
        win_swap = _winner_model(_swap(pair), v_swap)
        if win_orig is None or win_swap is None:
            continue
        compared += 1
        if win_orig != win_swap:
            flips += 1
        x = win_orig == pair.model_a
        y = win_swap == pair.model_a
        if x and not y:
            b += 1
        elif y and not x:
            c += 1
    stat, p = mcnemar_test(b, c)
    return {
        "flip_rate": flips / compared if compared else 0.0,
        "mcnemar_stat": stat,
        "mcnemar_p": p,
        "n_compared": compared,
    }
