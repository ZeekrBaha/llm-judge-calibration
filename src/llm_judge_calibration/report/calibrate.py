"""Assemble the calibration report, apply the trust gate, and expose the CLI.

Gate (single source of truth):
    PASS iff agreement >= min_agreement
        AND position McNemar p >= alpha            (no significant order effect)
        AND (self-preference delta is None OR delta <= max_self_pref)
"""
from __future__ import annotations

import argparse
import json
import os
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

from llm_judge_calibration.bias.position import position_bias
from llm_judge_calibration.bias.self_preference import self_preference_bias
from llm_judge_calibration.bias.verbosity import verbosity_bias
from llm_judge_calibration.calibration.agreement import agreement_report
from llm_judge_calibration.data.loader import VotePair, load_votes
from llm_judge_calibration.judges.base import FakeJudge, Judge
from llm_judge_calibration.types import Verdict

_OFFLINE_VOTES = Path(__file__).resolve().parents[3] / "data" / "offline_demo_votes.jsonl"


@dataclass(frozen=True)
class Thresholds:
    min_agreement: float = 0.6
    alpha: float = 0.05
    max_self_pref: float = 0.15


def gate(report: dict[str, Any], thresholds: Thresholds) -> dict[str, Any]:
    """Evaluate the three gate clauses and the overall pass/fail."""
    agreement = report["agreement"]["accuracy"]
    position_p = report["position"]["mcnemar_p"]
    self_delta = report["self_preference"]["delta"]

    clauses = {
        "agreement_ok": agreement >= thresholds.min_agreement,
        "position_ok": position_p >= thresholds.alpha,
        "self_preference_ok": self_delta is None or self_delta <= thresholds.max_self_pref,
    }
    return {"passed": all(clauses.values()), "clauses": clauses}


def run_calibration(
    pairs: Sequence[VotePair],
    judge: Judge,
    *,
    rng: np.random.Generator,
    thresholds: Thresholds,
) -> dict[str, Any]:
    """Run agreement + all three bias probes and attach the gate verdict."""
    report: dict[str, Any] = {
        "agreement": agreement_report(pairs, judge, rng=rng),
        "position": position_bias(judge, pairs),
        "verbosity": verbosity_bias(judge, pairs, rng=rng),
        "self_preference": self_preference_bias(judge, pairs),
        "thresholds": asdict(thresholds),
    }
    report["gate"] = gate(report, thresholds)
    return report


def _build_offline_judge(pairs: Sequence[VotePair]) -> FakeJudge:
    """A deterministic, keyless stand-in judge for the demo.

    It decides by *content* (the human-preferred answer text), so it is invariant
    under answer-order swaps (no position bias) and agrees with humans on every
    decisive pair. Unknown answers fall back to the longer one. Its name is not a
    contestant family, so self-preference is reported as n/a. This proves the
    pipeline + gate end-to-end without any API call.
    """
    preferred: dict[str, str] = {}
    for p in pairs:
        if p.winner == "A":
            preferred[p.question_id] = p.answer_a
        elif p.winner == "B":
            preferred[p.question_id] = p.answer_b

    def vote(pair: VotePair) -> Verdict:
        want = preferred.get(pair.question_id)
        if want is not None:
            if pair.answer_a == want:
                return "A"
            if pair.answer_b == want:
                return "B"
        # fallback: prefer the longer answer (content-based, swap-invariant)
        if len(pair.answer_a) > len(pair.answer_b):
            return "A"
        if len(pair.answer_b) > len(pair.answer_a):
            return "B"
        return "tie"

    return FakeJudge(vote, name="offline-demo")


def _render_markdown(report: dict[str, Any]) -> str:
    ag = report["agreement"]
    pos = report["position"]
    ver = report["verbosity"]
    sp = report["self_preference"]
    g = report["gate"]
    verdict = "PASS ✅" if g["passed"] else "FAIL ❌"
    sp_delta = "n/a" if sp["delta"] is None else f"{sp['delta']:+.3f}"
    lines = [
        "# Judge Calibration Report",
        "",
        f"**Gate: {verdict}**",
        "",
        "## Agreement with humans",
        f"- Judge model: `{ag['judge_model']}`",
        f"- Pairs: {ag['n_pairs']}",
        f"- Accuracy: {ag['accuracy']:.3f}  (95% CI "
        f"{ag['accuracy_ci'][0]:.3f}–{ag['accuracy_ci'][1]:.3f})",
        f"- Krippendorff α: {ag['krippendorff_alpha']:.3f}",
        f"- Judge parse failures: {ag['parse_failures']}",
        "",
        "## Bias probes",
        f"- Position: flip rate {pos['flip_rate']:.3f}, McNemar p={pos['mcnemar_p']:.3f} "
        f"(n={pos['n_compared']})",
        f"- Verbosity: shift {ver['shift']:+.3f} "
        f"(CI {ver['shift_ci'][0]:+.3f}–{ver['shift_ci'][1]:+.3f}, n={ver['n_compared']})",
        f"- Self-preference: Δ {sp_delta} (own pairs n={sp['n_own_pairs']})",
        "",
        "## Gate clauses",
    ]
    lines += [f"- {k}: {'ok' if v else 'FAIL'}" for k, v in g["clauses"].items()]
    return "\n".join(lines) + "\n"


def _make_judge(model: str) -> Judge:
    from llm_judge_calibration.judges.openai_judge import OpenAIJudge

    return OpenAIJudge(model)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Calibrate an LLM pairwise judge.")
    parser.add_argument("--votes", help="JSONL of pairwise human votes")
    parser.add_argument("--offline", action="store_true", help="keyless demo on bundled data")
    parser.add_argument("--model", default=os.environ.get("JUDGE_MODEL", "gpt-4o-mini"))
    parser.add_argument("--out-dir", default="results")
    parser.add_argument("--min-agreement", type=float, default=0.6)
    parser.add_argument("--alpha", type=float, default=0.05)
    parser.add_argument("--max-self-pref", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)

    thresholds = Thresholds(args.min_agreement, args.alpha, args.max_self_pref)
    rng = np.random.default_rng(args.seed)

    if args.offline:
        pairs = load_votes(_OFFLINE_VOTES)
        judge: Judge = _build_offline_judge(pairs)
    else:
        if not args.votes:
            parser.error("--votes is required unless --offline is set")
        pairs = load_votes(args.votes)
        judge = _make_judge(args.model)

    report = run_calibration(pairs, judge, rng=rng, thresholds=thresholds)

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "calibration_report.json").write_text(json.dumps(report, indent=2))
    (out / "calibration_report.md").write_text(_render_markdown(report))

    print(_render_markdown(report))
    return 0 if report["gate"]["passed"] else 1


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
