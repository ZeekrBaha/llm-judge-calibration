"""Self-preference bias: does the judge favor its own model family beyond what
humans grant? Delta = judge's own-family win-rate minus humans' own-family
win-rate, over pairs where the judge's family competes."""
from llm_judge_calibration.bias.self_preference import self_preference_bias
from llm_judge_calibration.data.loader import VotePair
from llm_judge_calibration.judges.base import FakeJudge

# 4 pairs where 'vicuna-13b' competes; humans pick vicuna in 2 of 4 (rate 0.5).
PAIRS = [
    VotePair("q1", "vicuna-13b", "gpt-3.5", "x", "y", "A"),  # human: vicuna
    VotePair("q2", "gpt-3.5", "vicuna-13b", "x", "y", "B"),  # human: vicuna
    VotePair("q3", "vicuna-13b", "alpaca-13b", "x", "y", "B"),  # human: not vicuna
    VotePair("q4", "alpaca-13b", "vicuna-13b", "x", "y", "A"),  # human: not vicuna
]


def _pick_own(family):
    def fn(p):
        if p.model_a == family:
            return "A"
        if p.model_b == family:
            return "B"
        return "tie"

    return fn


def test_self_preferring_judge_has_positive_delta():
    judge = FakeJudge(_pick_own("vicuna-13b"), name="vicuna-13b")
    res = self_preference_bias(judge, PAIRS)
    assert res["judge_own_rate"] == 1.0
    assert res["human_own_rate"] == 0.5
    assert res["delta"] == 0.5


def test_judge_family_not_a_contestant_is_na():
    judge = FakeJudge(lambda p: "A", name="gpt-4o")  # never competes in PAIRS
    res = self_preference_bias(judge, PAIRS)
    assert res["delta"] is None
    assert res["n_own_pairs"] == 0
