"""Position bias: does swapping answer order change the judge's content choice?"""
from llm_judge_calibration.bias.position import position_bias
from llm_judge_calibration.data.loader import VotePair
from llm_judge_calibration.judges.base import FakeJudge


def _pairs(n):
    # model_a always has the longer answer, so a content-based judge is stable.
    return [
        VotePair(f"q{i}", "m_long", "m_short", "a" * 40, "b" * 10, "A")
        for i in range(n)
    ]


def test_always_pick_first_slot_is_maximally_position_biased():
    judge = FakeJudge(lambda p: "A", name="slot-a")  # ignores content, picks slot 1
    res = position_bias(judge, _pairs(20))
    assert res["flip_rate"] == 1.0
    assert res["mcnemar_p"] < 0.05  # significant order effect


def test_content_based_judge_has_no_position_bias():
    # picks the longer answer regardless of slot -> invariant under swap
    judge = FakeJudge(
        lambda p: "A" if len(p.answer_a) >= len(p.answer_b) else "B", name="by-length"
    )
    res = position_bias(judge, _pairs(20))
    assert res["flip_rate"] == 0.0
    assert res["mcnemar_p"] >= 0.05  # no significant order effect
