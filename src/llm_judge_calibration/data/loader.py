"""Load MT-Bench-style pairwise human votes into normalized VotePairs."""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from llm_judge_calibration.types import Verdict

_REQUIRED = ("question_id", "model_a", "model_b", "answer_a", "answer_b", "winner")


class VoteParseError(ValueError):
    """Raised when a vote row is missing fields or has an unknown winner."""


@dataclass(frozen=True)
class VotePair:
    question_id: str
    model_a: str
    model_b: str
    answer_a: str
    answer_b: str
    winner: Verdict  # human label
    question: str = ""  # the user task; "" when the source omits it


def _normalize_winner(raw: str) -> Verdict:
    """Map MT-Bench winner strings to a Verdict.

    'model_a' -> 'A', 'model_b' -> 'B', any 'tie...' variant -> 'tie'.
    """
    if raw == "model_a":
        return "A"
    if raw == "model_b":
        return "B"
    if raw.startswith("tie"):
        return "tie"
    raise VoteParseError(f"unknown winner value: {raw!r}")


def _last_turn(conversation: list[dict[str, Any]], role: str) -> str:
    """Return the content of the last message with ``role`` in a conversation."""
    for msg in reversed(conversation):
        if msg.get("role") == role:
            return str(msg.get("content", ""))
    raise KeyError(role)


def load_mt_bench_votes(path: str | Path) -> list[VotePair]:
    """Adapt the raw ``lmsys/mt_bench_human_judgments`` schema to VotePairs.

    Each raw row carries ``conversation_a`` / ``conversation_b`` (lists of
    role/content turns) and a ``winner`` string. We grade the final turn: the
    question is the last user message and each answer is the last assistant
    message of its conversation. Multi-turn rows therefore compare the final
    assistant replies. Raises VoteParseError (with row index) on malformed rows.
    """
    pairs: list[VotePair] = []
    with Path(path).open(encoding="utf-8") as fh:
        for i, line in enumerate(fh):
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise VoteParseError(f"row {i}: invalid JSON ({exc})") from exc
            try:
                conv_a = row["conversation_a"]
                conv_b = row["conversation_b"]
                pairs.append(
                    VotePair(
                        question_id=str(row["question_id"]),
                        model_a=str(row["model_a"]),
                        model_b=str(row["model_b"]),
                        answer_a=_last_turn(conv_a, "assistant"),
                        answer_b=_last_turn(conv_b, "assistant"),
                        winner=_normalize_winner(str(row["winner"])),
                        question=_last_turn(conv_a, "user"),
                    )
                )
            except (KeyError, TypeError) as exc:
                raise VoteParseError(f"row {i}: malformed MT-Bench row ({exc})") from exc
    return pairs


def load_votes(path: str | Path) -> list[VotePair]:
    """Parse a JSONL file of pairwise votes. Raises VoteParseError (with the
    zero-based row index) on the first malformed row."""
    pairs: list[VotePair] = []
    with Path(path).open(encoding="utf-8") as fh:
        for i, line in enumerate(fh):
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise VoteParseError(f"row {i}: invalid JSON ({exc})") from exc
            missing = [k for k in _REQUIRED if k not in row]
            if missing:
                raise VoteParseError(f"row {i}: missing fields {missing}")
            pairs.append(
                VotePair(
                    question_id=str(row["question_id"]),
                    model_a=str(row["model_a"]),
                    model_b=str(row["model_b"]),
                    answer_a=str(row["answer_a"]),
                    answer_b=str(row["answer_b"]),
                    winner=_normalize_winner(str(row["winner"])),
                    question=str(row.get("question", "")),
                )
            )
    return pairs
