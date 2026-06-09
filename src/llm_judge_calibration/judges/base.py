"""Judge protocol and a deterministic FakeJudge for tests."""
from __future__ import annotations

from collections.abc import Callable
from typing import Protocol, runtime_checkable

from llm_judge_calibration.data.loader import VotePair
from llm_judge_calibration.types import Verdict


@runtime_checkable
class Judge(Protocol):
    """Anything that can render a pairwise verdict for a VotePair."""

    name: str

    def vote(self, pair: VotePair) -> Verdict: ...


class FakeJudge:
    """A judge backed by a plain function. Used to drive deterministic tests."""

    def __init__(self, fn: Callable[[VotePair], Verdict], *, name: str = "fake") -> None:
        self._fn = fn
        self.name = name

    def vote(self, pair: VotePair) -> Verdict:
        return self._fn(pair)
