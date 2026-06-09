"""CachingJudge memoizes vote() so probes don't multiply live API calls."""
from llm_judge_calibration.data.loader import VotePair
from llm_judge_calibration.judges.caching import CachingJudge

PAIR = VotePair("q1", "m1", "m2", "answer a", "answer b", "A", question="Q?")
SWAPPED = VotePair("q1", "m2", "m1", "answer b", "answer a", "B", question="Q?")


class CountingJudge:
    name = "counter"

    def __init__(self):
        self.calls = 0

    def vote(self, pair):
        self.calls += 1
        return "A"


def test_repeated_pair_calls_inner_once(tmp_path):
    inner = CountingJudge()
    judge = CachingJudge(inner, tmp_path / "cache.json")
    judge.vote(PAIR)
    judge.vote(PAIR)
    judge.vote(PAIR)
    assert inner.calls == 1


def test_different_order_is_a_distinct_cache_key(tmp_path):
    inner = CountingJudge()
    judge = CachingJudge(inner, tmp_path / "cache.json")
    judge.vote(PAIR)
    judge.vote(SWAPPED)
    assert inner.calls == 2  # swapped answer order must NOT hit the cache


def test_cache_persists_across_instances(tmp_path):
    path = tmp_path / "cache.json"
    first = CountingJudge()
    CachingJudge(first, path).vote(PAIR)
    assert first.calls == 1

    second = CountingJudge()
    reloaded = CachingJudge(second, path)
    assert reloaded.vote(PAIR) == "A"
    assert second.calls == 0  # served from the persisted cache


def test_different_question_is_a_distinct_cache_key(tmp_path):
    inner = CountingJudge()
    judge = CachingJudge(inner, tmp_path / "cache.json")
    p1 = VotePair("q1", "m1", "m2", "a", "b", "A", question="Question one?")
    p2 = VotePair("q1", "m1", "m2", "a", "b", "A", question="Question two?")
    judge.vote(p1)
    judge.vote(p2)
    assert inner.calls == 2  # same ids/answers but different question -> distinct key


def test_different_models_are_distinct_cache_keys(tmp_path):
    inner = CountingJudge()
    judge = CachingJudge(inner, tmp_path / "cache.json")
    p1 = VotePair("q1", "m1", "m2", "a", "b", "A")
    p2 = VotePair("q1", "mX", "mY", "a", "b", "A")
    judge.vote(p1)
    judge.vote(p2)
    assert inner.calls == 2


def test_name_delegates_to_inner(tmp_path):
    judge = CachingJudge(CountingJudge(), tmp_path / "cache.json")
    assert judge.name == "counter"
