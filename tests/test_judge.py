"""Judge protocol: FakeJudge for tests, OpenAIJudge with an injected stub client."""
from llm_judge_calibration.data.loader import VotePair
from llm_judge_calibration.judges.base import FakeJudge
from llm_judge_calibration.judges.openai_judge import OpenAIJudge

PAIR = VotePair(
    question_id="q1",
    model_a="alpaca-13b",
    model_b="gpt-3.5",
    answer_a="Short answer.",
    answer_b="A longer, more detailed answer about the topic.",
    winner="B",
)


# --------------------------------------------------------------------------- #
# FakeJudge
# --------------------------------------------------------------------------- #
def test_fake_judge_returns_scripted_verdict():
    judge = FakeJudge(lambda pair: "A", name="fake")
    assert judge.vote(PAIR) == "A"


def test_fake_judge_exposes_name():
    judge = FakeJudge(lambda pair: "tie", name="fake-judge-1")
    assert judge.name == "fake-judge-1"


# --------------------------------------------------------------------------- #
# OpenAIJudge — stub client records calls and returns canned content
# --------------------------------------------------------------------------- #
class _StubMessage:
    def __init__(self, content: str) -> None:
        self.content = content


class _StubChoice:
    def __init__(self, content: str) -> None:
        self.message = _StubMessage(content)


class _StubResponse:
    def __init__(self, content: str) -> None:
        self.choices = [_StubChoice(content)]


class StubClient:
    """Mimics the openai client surface used by OpenAIJudge."""

    def __init__(self, content: str) -> None:
        self._content = content
        self.last_messages: list[dict] = []

        client = self

        class _Completions:
            def create(self, *, model, messages, **kwargs):
                client.last_messages = messages
                return _StubResponse(client._content)

        class _Chat:
            completions = _Completions()

        self.chat = _Chat()


def test_openai_judge_parses_bracket_verdicts():
    assert OpenAIJudge("m", client=StubClient("[[A]]")).vote(PAIR) == "A"
    assert OpenAIJudge("m", client=StubClient("[[B]]")).vote(PAIR) == "B"
    assert OpenAIJudge("m", client=StubClient("[[C]]")).vote(PAIR) == "tie"


def test_openai_judge_unparseable_falls_back_to_tie_and_counts():
    judge = OpenAIJudge("m", client=StubClient("I really cannot decide here."))
    assert judge.vote(PAIR) == "tie"
    assert judge.parse_failures == 1


def test_openai_judge_prompt_contains_both_answers():
    stub = StubClient("[[A]]")
    OpenAIJudge("m", client=stub).vote(PAIR)
    prompt_text = " ".join(m["content"] for m in stub.last_messages)
    assert PAIR.answer_a in prompt_text
    assert PAIR.answer_b in prompt_text


def test_openai_judge_name_is_model_id():
    assert OpenAIJudge("gpt-4o-mini", client=StubClient("[[A]]")).name == "gpt-4o-mini"


def test_openai_judge_prompt_contains_question_text():
    pair = VotePair(
        question_id="q9",
        model_a="m1",
        model_b="m2",
        answer_a="ans a",
        answer_b="ans b",
        winner="A",
        question="Explain photosynthesis in one sentence.",
    )
    stub = StubClient("[[A]]")
    OpenAIJudge("m", client=stub).vote(pair)
    prompt_text = " ".join(m["content"] for m in stub.last_messages)
    assert "Explain photosynthesis in one sentence." in prompt_text
