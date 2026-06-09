"""Judge-vs-human agreement: accuracy, Krippendorff alpha, Bradley-Terry."""
import numpy as np
import pytest

from llm_judge_calibration.calibration.agreement import (
    accuracy,
    agreement_report,
    bradley_terry,
)
from llm_judge_calibration.data.loader import VotePair
from llm_judge_calibration.judges.base import FakeJudge


def _pair(qid, ma, mb, winner):
    return VotePair(qid, ma, mb, f"ans from {ma}", f"ans from {mb}", winner)


# --------------------------------------------------------------------------- #
# accuracy
# --------------------------------------------------------------------------- #
def test_accuracy_counts_exact_matches_including_ties():
    judge = ["A", "B", "tie", "A"]
    human = ["A", "A", "tie", "B"]
    assert accuracy(judge, human) == pytest.approx(2 / 4)


def test_accuracy_perfect():
    assert accuracy(["A", "tie"], ["A", "tie"]) == pytest.approx(1.0)


# --------------------------------------------------------------------------- #
# Bradley-Terry
# --------------------------------------------------------------------------- #
def test_bradley_terry_ranks_dominant_model_first():
    # 'strong' beats 'weak' every time
    outcomes = [("strong", "weak")] * 10
    bt = bradley_terry(outcomes)
    assert bt["strong"] > bt["weak"]


def test_bradley_terry_recovers_transitive_order():
    outcomes = (
        [("a", "b")] * 8 + [("b", "a")] * 2
        + [("b", "c")] * 8 + [("c", "b")] * 2
        + [("a", "c")] * 9 + [("c", "a")] * 1
    )
    bt = bradley_terry(outcomes)
    assert bt["a"] > bt["b"] > bt["c"]


# --------------------------------------------------------------------------- #
# agreement_report
# --------------------------------------------------------------------------- #
def test_agreement_report_perfect_judge():
    pairs = [
        _pair("q1", "m1", "m2", "A"),
        _pair("q2", "m2", "m3", "B"),
        _pair("q3", "m1", "m3", "tie"),
    ]
    # judge that always echoes the human winner
    winners = {p.question_id: p.winner for p in pairs}
    judge = FakeJudge(lambda p: winners[p.question_id], name="oracle")

    rep = agreement_report(pairs, judge, rng=np.random.default_rng(0))

    assert rep["n_pairs"] == 3
    assert rep["accuracy"] == pytest.approx(1.0)
    assert rep["krippendorff_alpha"] == pytest.approx(1.0)
    assert "accuracy_ci" in rep and len(rep["accuracy_ci"]) == 2
    assert "bradley_terry" in rep


def test_agreement_report_disagreeing_judge_scores_low():
    pairs = [_pair("q1", "m1", "m2", "A"), _pair("q2", "m1", "m2", "A")]
    judge = FakeJudge(lambda p: "B", name="contrarian")  # always wrong
    rep = agreement_report(pairs, judge, rng=np.random.default_rng(0))
    assert rep["accuracy"] == pytest.approx(0.0)
