"""A judge wrapper that memoizes verdicts to disk.

Position and bias probes re-judge each pair in multiple forms (swapped order,
padded twins), which multiplies live API calls. CachingJudge keys each verdict on
(model, question_id, question, model_a, model_b, answer_a, answer_b) — answer order
and the question text included, so swapped pairs and same-id/different-question
pairs are distinct keys — making live runs cheaper and reproducible.
"""
from __future__ import annotations

import json
from pathlib import Path

from llm_judge_calibration.data.loader import VotePair
from llm_judge_calibration.judges.base import Judge
from llm_judge_calibration.types import Verdict


class CachingJudge:
    def __init__(self, inner: Judge, path: str | Path) -> None:
        self._inner = inner
        self.name = inner.name
        self._path = Path(path)
        self._cache: dict[str, Verdict] = {}
        if self._path.exists():
            self._cache = json.loads(self._path.read_text())

    def _key(self, pair: VotePair) -> str:
        return json.dumps(
            [
                self._inner.name,
                pair.question_id,
                pair.question,
                pair.model_a,
                pair.model_b,
                pair.answer_a,
                pair.answer_b,
            ],
            ensure_ascii=False,
        )

    def vote(self, pair: VotePair) -> Verdict:
        key = self._key(pair)
        if key in self._cache:
            return self._cache[key]
        verdict = self._inner.vote(pair)
        self._cache[key] = verdict
        self._path.parent.mkdir(parents=True, exist_ok=True)
        self._path.write_text(json.dumps(self._cache, ensure_ascii=False, indent=2))
        return verdict

    @property
    def parse_failures(self) -> int:
        return int(getattr(self._inner, "parse_failures", 0))
