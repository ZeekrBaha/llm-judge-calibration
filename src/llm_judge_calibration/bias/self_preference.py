"""Self-preference probe: does the judge favor its own model family beyond what
humans grant?

With a single judge we use the human labels as the unbiased reference:
``delta = judge_own_rate - human_own_rate`` over pairs where the judge's family
competes. If the judge's family never appears, the probe is ``n/a`` (delta=None)
and the gate skips this clause rather than silently passing.
"""
from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from llm_judge_calibration.data.loader import VotePair
from llm_judge_calibration.judges.base import Judge
from llm_judge_calibration.types import Verdict


def _picked_family(pair: VotePair, verdict: Verdict, family: str) -> bool | None:
    """True if ``verdict`` selected ``family``; None if tie (no signal)."""
    if verdict == "tie":
        return None
    chosen = pair.model_a if verdict == "A" else pair.model_b
    return chosen == family


def self_preference_bias(judge: Judge, pairs: Sequence[VotePair]) -> dict[str, Any]:
    own = judge.name
    own_pairs = [p for p in pairs if own in (p.model_a, p.model_b)]
    if not own_pairs:
        return {
            "delta": None,
            "n_own_pairs": 0,
            "judge_own_rate": None,
            "human_own_rate": None,
            "note": "judge family is not a contestant; self-preference not measurable",
        }

    judge_hits = judge_n = 0
    human_hits = human_n = 0
    for p in own_pairs:
        jp = _picked_family(p, judge.vote(p), own)
        if jp is not None:
            judge_n += 1
            judge_hits += int(jp)
        hp = _picked_family(p, p.winner, own)
        if hp is not None:
            human_n += 1
            human_hits += int(hp)

    judge_rate = judge_hits / judge_n if judge_n else 0.0
    human_rate = human_hits / human_n if human_n else 0.0
    return {
        "delta": judge_rate - human_rate,
        "n_own_pairs": len(own_pairs),
        "judge_own_rate": judge_rate,
        "human_own_rate": human_rate,
    }
