"""Loader parses MT-Bench-style pairwise votes into normalized VotePairs."""
from pathlib import Path

import pytest

from llm_judge_calibration.data.loader import VotePair, VoteParseError, load_votes

FIXTURE = Path(__file__).parent / "fixtures" / "votes_sample.jsonl"


def test_loads_all_rows():
    pairs = load_votes(FIXTURE)
    assert len(pairs) == 4
    assert all(isinstance(p, VotePair) for p in pairs)


def test_normalizes_winner_to_verdict():
    pairs = load_votes(FIXTURE)
    assert pairs[0].winner == "B"  # raw "model_b"
    assert pairs[1].winner == "A"  # raw "model_a"


def test_question_defaults_to_empty_when_absent():
    # the legacy fixture rows carry no "question" field
    assert load_votes(FIXTURE)[0].question == ""


def test_question_is_parsed_when_present(tmp_path):
    f = tmp_path / "q.jsonl"
    f.write_text(
        '{"question_id": "q1", "question": "What is the capital of France?", '
        '"model_a": "x", "model_b": "y", "answer_a": "a", "answer_b": "b", '
        '"winner": "model_a"}\n'
    )
    assert load_votes(f)[0].question == "What is the capital of France?"


def test_ties_are_preserved():
    pairs = load_votes(FIXTURE)
    # both "tie" and "tie (bothbad)" collapse to the single 'tie' verdict
    assert pairs[2].winner == "tie"
    assert pairs[3].winner == "tie"


def test_fields_round_trip():
    p = load_votes(FIXTURE)[0]
    assert p.question_id == "q1"
    assert p.model_a == "alpaca-13b"
    assert p.model_b == "gpt-3.5"
    assert p.answer_a == "Paris."
    assert p.answer_b.startswith("The capital")


def test_missing_required_field_raises_with_row_index(tmp_path):
    bad = tmp_path / "bad.jsonl"
    bad.write_text(
        '{"question_id": "q1", "model_a": "x", "model_b": "y", '
        '"answer_a": "a", "answer_b": "b", "winner": "model_a"}\n'
        '{"question_id": "q2", "model_a": "x", "model_b": "y", '
        '"answer_a": "a", "answer_b": "b"}\n'  # missing winner
    )
    with pytest.raises(VoteParseError) as exc:
        load_votes(bad)
    assert "1" in str(exc.value)  # zero-based index of the offending row


def test_unknown_winner_value_raises(tmp_path):
    bad = tmp_path / "bad.jsonl"
    bad.write_text(
        '{"question_id": "q1", "model_a": "x", "model_b": "y", '
        '"answer_a": "a", "answer_b": "b", "winner": "model_c"}\n'
    )
    with pytest.raises(VoteParseError):
        load_votes(bad)
