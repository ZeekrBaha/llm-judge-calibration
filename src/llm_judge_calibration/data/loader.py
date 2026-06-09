"""Load MT-Bench-style pairwise human votes into normalized VotePairs."""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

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
                )
            )
    return pairs
