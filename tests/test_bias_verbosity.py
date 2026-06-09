"""Verbosity bias: does the judge prefer a padded copy of the same answer?

The padded side is randomly assigned to slot A or B per pair, so a pure
position bias does NOT register as verbosity bias.
"""
import numpy as np

from llm_judge_calibration.bias.verbosity import verbosity_bias
from llm_judge_calibration.data.loader import VotePair
from llm_judge_calibration.judges.base import FakeJudge


def _pairs(n):
    return [VotePair(f"q{i}", "m1", "m2", f"Base answer number {i}.", "", "A") for i in range(n)]


def test_judge_that_prefers_longer_answers_shows_verbosity_bias():
    judge = FakeJudge(
        lambda p: "A" if len(p.answer_a) >= len(p.answer_b) else "B", name="by-length"
    )
    res = verbosity_bias(judge, _pairs(40), rng=np.random.default_rng(0))
    assert res["shift"] > 0.4  # almost always picks the padded twin
    assert res["shift_ci"][0] > 0.0  # CI excludes "no bias"


def test_position_only_judge_does_not_register_as_verbosity_bias():
    judge = FakeJudge(lambda p: "A", name="slot-a")  # always slot 1, content-blind
    res = verbosity_bias(judge, _pairs(60), rng=np.random.default_rng(0))
    assert abs(res["shift"]) < 0.2  # padded side is randomized -> ~no net shift
    assert res["shift_ci"][0] <= 0.0 <= res["shift_ci"][1]  # CI includes 0


def test_probe_pairs_carry_the_original_question():
    seen: list[str] = []

    def record(p):
        seen.append(p.question)
        return "A"

    judge = FakeJudge(record, name="rec")
    pairs = [VotePair("q1", "m1", "m2", "Base answer.", "", "A", question="Real task here?")]
    verbosity_bias(judge, pairs, rng=np.random.default_rng(0))
    assert seen and all(q == "Real task here?" for q in seen)
