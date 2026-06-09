"""Stats core validated against hand-computed textbook values.

A bug here invalidates every headline number, so these are the gate that runs
first. Each expected value is derived by hand in the comments, not copied from a
library.
"""
import numpy as np
import pytest

from llm_judge_calibration.calibration.stats import (
    bootstrap_ci,
    cohens_kappa,
    krippendorff_alpha,
    mcnemar_test,
)


# --------------------------------------------------------------------------- #
# Cohen's kappa
# --------------------------------------------------------------------------- #
# Classic 2x2: both-yes=20, both-no=15, r1-yes/r2-no=5, r1-no/r2-yes=10 (n=50).
#   po = (20+15)/50 = 0.70
#   pe = (25/50)(30/50) + (25/50)(20/50) = 0.30 + 0.20 = 0.50
#   kappa = (0.70-0.50)/(1-0.50) = 0.40
def test_cohens_kappa_textbook_2x2():
    a = ["Y"] * 20 + ["N"] * 15 + ["Y"] * 5 + ["N"] * 10
    b = ["Y"] * 20 + ["N"] * 15 + ["N"] * 5 + ["Y"] * 10
    assert cohens_kappa(a, b) == pytest.approx(0.40, abs=1e-9)


def test_cohens_kappa_perfect_agreement_is_one():
    a = ["A", "B", "C", "A", "B"]
    assert cohens_kappa(a, list(a)) == pytest.approx(1.0, abs=1e-12)


# --------------------------------------------------------------------------- #
# Krippendorff's alpha (nominal)
# --------------------------------------------------------------------------- #
# Two coders, three units: (1,1), (2,2), (3,4). Hand derivation (nominal):
#   coincidences on diagonal: o11=2, o22=2 ; off: o34=o43=1
#   n=6, sum o_cc = 4, sum n_c^2 = 2^2+2^2+1^2+1^2 = 10
#   alpha = 1 - (n-1)(n - sum o_cc)/(n^2 - sum n_c^2)
#         = 1 - 5*(6-4)/(36-10) = 1 - 10/26 = 8/13 = 0.615384...
def test_krippendorff_alpha_nominal_textbook():
    coder_a = [1, 2, 3]
    coder_b = [1, 2, 4]
    assert krippendorff_alpha([coder_a, coder_b]) == pytest.approx(8 / 13, abs=1e-9)


def test_krippendorff_alpha_perfect_agreement_is_one():
    coder_a = ["A", "B", "C", "A"]
    coder_b = ["A", "B", "C", "A"]
    assert krippendorff_alpha([coder_a, coder_b]) == pytest.approx(1.0, abs=1e-12)


def test_krippendorff_alpha_ignores_single_rating_units():
    # Unit 3 has only one rating (None for coder B) -> excluded, alpha unchanged
    # vs the two-unit perfect-agreement case (alpha = 1.0).
    coder_a = ["A", "B", "C"]
    coder_b = ["A", "B", None]
    assert krippendorff_alpha([coder_a, coder_b]) == pytest.approx(1.0, abs=1e-12)


# --------------------------------------------------------------------------- #
# McNemar test (continuity-corrected chi-square, df=1)
# --------------------------------------------------------------------------- #
# Discordant counts b=10, c=20:
#   stat = (|10-20|-1)^2 / (10+20) = 81/30 = 2.7
#   p = chi2.sf(2.7, 1) ~= 0.1003
def test_mcnemar_textbook():
    stat, p = mcnemar_test(10, 20)
    assert stat == pytest.approx(2.7, abs=1e-9)
    assert p == pytest.approx(0.1003, abs=1e-3)


def test_mcnemar_no_discordant_pairs_is_nonsignificant():
    stat, p = mcnemar_test(0, 0)
    assert stat == pytest.approx(0.0)
    assert p == pytest.approx(1.0)


# --------------------------------------------------------------------------- #
# Bootstrap CI
# --------------------------------------------------------------------------- #
def test_bootstrap_ci_constant_data_is_degenerate():
    rng = np.random.default_rng(0)
    lo, hi = bootstrap_ci([5.0, 5.0, 5.0, 5.0], np.mean, n=200, rng=rng)
    assert lo == pytest.approx(5.0)
    assert hi == pytest.approx(5.0)


def test_bootstrap_ci_is_reproducible_with_same_seed():
    data = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
    r1 = bootstrap_ci(data, np.mean, n=500, rng=np.random.default_rng(42))
    r2 = bootstrap_ci(data, np.mean, n=500, rng=np.random.default_rng(42))
    assert r1 == r2


def test_bootstrap_ci_brackets_point_estimate():
    data = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0]
    lo, hi = bootstrap_ci(data, np.mean, n=1000, rng=np.random.default_rng(1))
    assert lo <= float(np.mean(data)) <= hi
