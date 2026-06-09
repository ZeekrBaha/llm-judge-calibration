"""Pure statistical primitives for judge calibration.

No I/O, no global state. Randomness only via an explicit ``rng`` argument so
results are reproducible. Each function is validated against a hand-computed
textbook value in ``tests/test_stats.py``.
"""
from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Sequence
from typing import Any

import numpy as np
from scipy.stats import chi2

Label = Any


def cohens_kappa(a: Sequence[Label], b: Sequence[Label]) -> float:
    """Cohen's kappa between two coders' aligned nominal labels.

    kappa = (po - pe) / (1 - pe), where po is observed agreement and pe is the
    agreement expected from the coders' marginal label frequencies.
    """
    if len(a) != len(b):
        raise ValueError("label sequences must be the same length")
    n = len(a)
    if n == 0:
        raise ValueError("need at least one observation")

    po = sum(1 for x, y in zip(a, b, strict=True) if x == y) / n
    count_a = Counter(a)
    count_b = Counter(b)
    pe = sum((count_a[k] / n) * (count_b[k] / n) for k in set(count_a) | set(count_b))
    if pe == 1.0:
        return 1.0
    return (po - pe) / (1.0 - pe)


def krippendorff_alpha(coders: Sequence[Sequence[Label | None]]) -> float:
    """Krippendorff's alpha (nominal metric) for >=2 coders with missing values.

    ``coders`` is a list of equal-length sequences; each column is a unit, each
    row a coder. ``None`` marks a missing rating. Units rated by fewer than two
    coders are excluded.

    Uses the coincidence-matrix form. For the nominal metric this reduces to::

        alpha = 1 - (n-1) * (n - sum_k o_kk) / (n^2 - sum_k n_k^2)

    where ``o_kk`` are the diagonal coincidences and ``n_k`` the per-value totals.
    """
    if len(coders) < 2:
        raise ValueError("need at least two coders")
    n_units = len(coders[0])
    if any(len(c) != n_units for c in coders):
        raise ValueError("all coders must rate the same number of units")

    # Coincidence matrix as nested dict: o[c][k] (fractional contributions).
    o: dict[Label, dict[Label, float]] = {}

    def _add(c: Label, k: Label, w: float) -> None:
        o.setdefault(c, {})
        o[c][k] = o[c].get(k, 0.0) + w

    for u in range(n_units):
        ratings = [coder[u] for coder in coders if coder[u] is not None]
        m = len(ratings)
        if m < 2:
            continue
        weight = 1.0 / (m - 1)
        for i in range(m):
            for j in range(m):
                if i != j:
                    _add(ratings[i], ratings[j], weight)

    values = list(o)
    n_k = {k: sum(o[k].values()) for k in values}
    n = sum(n_k.values())
    if n == 0:
        raise ValueError("no unit has >=2 ratings; alpha undefined")

    sum_diag = sum(o[k].get(k, 0.0) for k in values)
    sum_nk_sq = sum(v * v for v in n_k.values())
    denom = n * n - sum_nk_sq
    if denom == 0:
        # All ratings identical -> perfect reliability by convention.
        return 1.0
    return 1.0 - (n - 1.0) * (n - sum_diag) / denom


def mcnemar_test(b: int, c: int) -> tuple[float, float]:
    """Continuity-corrected McNemar test from the two discordant counts.

    ``b`` and ``c`` are the off-diagonal (disagreeing) cell counts of the paired
    2x2 table. Returns ``(statistic, p_value)`` against chi-square with df=1.
    With no discordant pairs the test is non-significant by convention.
    """
    if b < 0 or c < 0:
        raise ValueError("discordant counts must be non-negative")
    if b + c == 0:
        return 0.0, 1.0
    stat = (abs(b - c) - 1) ** 2 / (b + c)
    p = float(chi2.sf(stat, 1))
    return float(stat), p


def bootstrap_ci(
    values: Sequence[float] | np.ndarray,
    statistic: Callable[[np.ndarray], float],
    *,
    n: int = 2000,
    rng: np.random.Generator,
    confidence: float = 0.95,
) -> tuple[float, float]:
    """Percentile bootstrap CI for ``statistic`` over ``values``.

    Resamples ``values`` with replacement ``n`` times using the supplied seeded
    ``rng`` (so the result is reproducible), then returns the lower/upper
    percentile bounds for the given confidence level.
    """
    arr = np.asarray(values, dtype=float)
    if arr.size == 0:
        raise ValueError("need at least one value")
    idx = rng.integers(0, arr.size, size=(n, arr.size))
    stats = np.array([statistic(arr[row]) for row in idx])
    lo_pct = 100.0 * (1.0 - confidence) / 2.0
    hi_pct = 100.0 - lo_pct
    lo, hi = np.percentile(stats, [lo_pct, hi_pct])
    return float(lo), float(hi)
