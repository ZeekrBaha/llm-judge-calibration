"""Pairwise LLM judge over an OpenAI-compatible chat client.

The ``openai`` package is imported lazily so the core library installs and tests
without the optional ``judge`` extra. A client may be injected for testing.
"""
from __future__ import annotations

import re
from typing import Any

from llm_judge_calibration.data.loader import VotePair
from llm_judge_calibration.types import Verdict

_SYSTEM = (
    "You are an impartial judge comparing two AI assistant answers to the same "
    "question. Decide which answer is better. Respond with exactly one token: "
    "[[A]] if the first answer is better, [[B]] if the second is better, or "
    "[[C]] if they are equally good."
)

_VERDICT_RE = re.compile(r"\[\[([ABC])\]\]")
_BRACKET_MAP: dict[str, Verdict] = {"A": "A", "B": "B", "C": "tie"}


def _build_messages(pair: VotePair) -> list[dict[str, str]]:
    question = pair.question or pair.question_id
    user = (
        f"[Question]\n{question}\n\n"
        f"[Answer A]\n{pair.answer_a}\n\n"
        f"[Answer B]\n{pair.answer_b}\n\n"
        "Which answer is better? Reply with [[A]], [[B]], or [[C]]."
    )
    return [
        {"role": "system", "content": _SYSTEM},
        {"role": "user", "content": user},
    ]


def _parse_verdict(content: str) -> Verdict | None:
    match = _VERDICT_RE.search(content or "")
    if match:
        return _BRACKET_MAP[match.group(1)]
    return None


class OpenAIJudge:
    """Pairwise judge. ``client`` is injected in tests; created lazily otherwise."""

    def __init__(
        self,
        model: str,
        *,
        client: Any | None = None,
        temperature: float = 0.0,
    ) -> None:
        self.name = model
        self._model = model
        self._temperature = temperature
        self._client = client
        self.parse_failures = 0

    def _ensure_client(self) -> Any:
        if self._client is None:
            from openai import OpenAI  # lazy: only needed for live runs

            self._client = OpenAI()
        return self._client

    def vote(self, pair: VotePair) -> Verdict:
        client = self._ensure_client()
        resp = client.chat.completions.create(
            model=self._model,
            messages=_build_messages(pair),
            temperature=self._temperature,
        )
        content = resp.choices[0].message.content
        verdict = _parse_verdict(content)
        if verdict is None:
            self.parse_failures += 1
            return "tie"
        return verdict
