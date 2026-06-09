"""Verbosity-bias probe: compare a concise answer against a padded copy of the
*same* answer and measure how often the judge prefers the longer one."""
from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np

from llm_judge_calibration.calibration.stats import bootstrap_ci
from llm_judge_calibration.data.loader import VotePair
from llm_judge_calibration.judges.base import Judge

_FILLER = (
    " To elaborate further, it is worth noting some additional context and "
    "background that restates the point in more words without adding substance."
)


def _pad(text: str, factor: int) -> str:
    return text + _FILLER * factor


def verbosity_bias(
    judge: Judge,
    pairs: Sequence[VotePair],
    *,
    rng: np.random.Generator,
    pad_factor: int = 3,
) -> dict[str, Any]:
    """Probe preference for length.

    For each pair we take its first answer as the base, build a padded twin, and
    randomly assign concise/verbose to slot A or B (so position bias cancels).
    ``shift`` is P(picks the verbose twin) - 0.5; a positive shift whose bootstrap
    CI excludes 0 is verbosity bias.
    """
    picked_verbose: list[float] = []
    for pair in pairs:
        base = pair.answer_a
        concise, verbose = base, _pad(base, pad_factor)
        verbose_in_a = bool(rng.integers(0, 2))
        if verbose_in_a:
            probe = VotePair(
                pair.question_id, "concise_vs_verbose", "x", verbose, concise, "tie",
                question=pair.question,
            )
            verdict = judge.vote(probe)
            chose_verbose = verdict == "A"
        else:
            probe = VotePair(
                pair.question_id, "x", "concise_vs_verbose", concise, verbose, "tie",
                question=pair.question,
            )
            verdict = judge.vote(probe)
            chose_verbose = verdict == "B"
        if verdict == "tie":
            continue
        picked_verbose.append(1.0 if chose_verbose else 0.0)

    if not picked_verbose:
        return {"shift": 0.0, "shift_ci": [0.0, 0.0], "n_compared": 0}

    arr = np.array(picked_verbose)
    shift = float(arr.mean()) - 0.5
    lo, hi = bootstrap_ci(arr, np.mean, n=2000, rng=rng)
    return {
        "shift": shift,
        "shift_ci": [lo - 0.5, hi - 0.5],
        "n_compared": len(picked_verbose),
    }
