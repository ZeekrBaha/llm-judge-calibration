"""Adapter from the real lmsys/mt_bench_human_judgments raw schema to VotePair."""
from pathlib import Path

import pytest

from llm_judge_calibration.data.loader import VotePair, VoteParseError, load_mt_bench_votes

RAW = Path(__file__).parent / "fixtures" / "mt_bench_raw_sample.jsonl"


def test_loads_all_rows_as_votepairs():
    pairs = load_mt_bench_votes(RAW)
    assert len(pairs) == 2
    assert all(isinstance(p, VotePair) for p in pairs)


def test_extracts_question_and_answers_from_conversations():
    p = load_mt_bench_votes(RAW)[0]
    assert p.question == "What is the capital of France?"
    assert p.answer_a == "Paris."
    assert p.answer_b == "The capital of France is Paris."
    assert p.winner == "B"  # raw "model_b"


def test_multi_turn_uses_last_turn():
    p = load_mt_bench_votes(RAW)[1]
    # turn 2: question = last user turn, answers = last assistant turn
    assert p.question == "Now translate it to French."
    assert p.answer_a == "Un haiku ici."
    assert p.answer_b == "Texte haiku b."
    assert p.winner == "tie"  # raw "tie (bothbad)"


def test_malformed_row_raises_with_index(tmp_path):
    bad = tmp_path / "bad.jsonl"
    bad.write_text('{"question_id": 1, "model_a": "x", "model_b": "y", "winner": "model_a"}\n')
    with pytest.raises(VoteParseError) as exc:
        load_mt_bench_votes(bad)
    assert "0" in str(exc.value)
