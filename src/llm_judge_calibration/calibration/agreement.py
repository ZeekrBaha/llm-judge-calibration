"""Judge-vs-human agreement metrics and Bradley-Terry model ranking."""
from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np

from llm_judge_calibration.calibration.stats import bootstrap_ci, krippendorff_alpha
from llm_judge_calibration.data.loader import VotePair
from llm_judge_calibration.judges.base import Judge
from llm_judge_calibration.types import Verdict


def accuracy(judge: Sequence[Verdict], human: Sequence[Verdict]) -> float:
    """Fraction of pairs where the judge's verdict exactly matches the human's."""
    if len(judge) != len(human):
        raise ValueError("verdict sequences must be the same length")
    if not judge:
        raise ValueError("need at least one pair")
    return sum(1 for j, h in zip(judge, human, strict=True) if j == h) / len(judge)


def bradley_terry(
    outcomes: Sequence[tuple[str, str]],
    *,
    max_iter: int = 200,
    tol: float = 1e-9,
) -> dict[str, float]:
    """Bradley-Terry strength scores from (winner, loser) pairs.

    Fit by the standard MM (minorization-maximization) iteration (Hunter 2004).
    Strengths are normalized to sum to 1, so they are comparable across runs.
    """
    models = sorted({m for w, lo in outcomes for m in (w, lo)})
    if not models:
        return {}
    idx = {m: i for i, m in enumerate(models)}
    k = len(models)

    wins = np.zeros((k, k))  # wins[i][j] = times i beat j
    for w, lo in outcomes:
        wins[idx[w]][idx[lo]] += 1

    total_wins = wins.sum(axis=1)
    games = wins + wins.T  # symmetric comparison counts

    p = np.ones(k)
    for _ in range(max_iter):
        prev = p.copy()
        for i in range(k):
            denom = 0.0
            for j in range(k):
                if i != j and games[i][j] > 0:
                    denom += games[i][j] / (p[i] + p[j])
            if denom > 0 and total_wins[i] > 0:
                p[i] = total_wins[i] / denom
            else:
                p[i] = 1e-12  # never-winner: drive toward zero strength
        p = p / p.sum()  # bound values, keep ordering, ensure comparability
        if np.max(np.abs(p - prev)) < tol:
            break

    return {m: float(p[idx[m]]) for m in models}


def _human_outcomes(pairs: Sequence[VotePair]) -> list[tuple[str, str]]:
    outcomes: list[tuple[str, str]] = []
    for p in pairs:
        if p.winner == "A":
            outcomes.append((p.model_a, p.model_b))
        elif p.winner == "B":
            outcomes.append((p.model_b, p.model_a))
        # ties contribute no ordering
    return outcomes


def agreement_report(
    pairs: Sequence[VotePair],
    judge: Judge,
    *,
    rng: np.random.Generator,
    n_boot: int = 2000,
) -> dict[str, Any]:
    """Run ``judge`` over ``pairs`` and summarize agreement with human labels."""
    if not pairs:
        raise ValueError("need at least one pair")

    judge_verdicts: list[Verdict] = [judge.vote(p) for p in pairs]
    human_verdicts: list[Verdict] = [p.winner for p in pairs]

    matches = np.array(
        [1.0 if j == h else 0.0 for j, h in zip(judge_verdicts, human_verdicts, strict=True)]
    )
    acc = float(matches.mean())
    ci_lo, ci_hi = bootstrap_ci(matches, np.mean, n=n_boot, rng=rng)

    return {
        "n_pairs": len(pairs),
        "judge_model": judge.name,
        "accuracy": acc,
        "accuracy_ci": [ci_lo, ci_hi],
        "krippendorff_alpha": krippendorff_alpha([judge_verdicts, human_verdicts]),
        "bradley_terry": bradley_terry(_human_outcomes(pairs)),
        "parse_failures": getattr(judge, "parse_failures", 0),
    }
