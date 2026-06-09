"""Shared leaf types. No internal imports so anything may depend on this."""
from typing import Literal, get_args

Verdict = Literal["A", "B", "tie"]

VERDICTS: tuple[Verdict, ...] = get_args(Verdict)
