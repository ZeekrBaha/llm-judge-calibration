"""Assemble the calibration report, apply the trust gate, and expose the CLI.

Gate (single source of truth):
    PASS iff agreement >= min_agreement
        AND position McNemar p >= alpha            (no significant order effect)
        AND (self-preference delta is None OR delta <= max_self_pref)
        AND NOT (verbosity CI excludes 0 AND |shift| > max_verbosity_shift)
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
from llm_judge_calibration.data.loader import VotePair, load_mt_bench_votes, load_votes
from llm_judge_calibration.judges.base import FakeJudge, Judge
from llm_judge_calibration.types import Verdict

_OFFLINE_VOTES = Path(__file__).resolve().parents[3] / "data" / "offline_demo_votes.jsonl"

# The offline judge reads the human label and votes it back. It exists only to
# exercise the pipeline + gate without an API key; its numbers are meaningless.
_OFFLINE_JUDGE_KIND = "synthetic-oracle (label-leaking smoke; NOT a real calibration)"


@dataclass(frozen=True)
class Thresholds:
    min_agreement: float = 0.6
    alpha: float = 0.05
    max_self_pref: float = 0.15
    max_verbosity_shift: float = 0.15


def gate(report: dict[str, Any], thresholds: Thresholds) -> dict[str, Any]:
    """Evaluate the three gate clauses and the overall pass/fail."""
    agreement = report["agreement"]["accuracy"]
    position_p = report["position"]["mcnemar_p"]
    self_delta = report["self_preference"]["delta"]
    v_shift = report["verbosity"]["shift"]
    v_lo, v_hi = report["verbosity"]["shift_ci"]

    # Verbosity fails the gate only when the effect is BOTH significant (its
    # bootstrap CI excludes zero) AND large (|shift| over threshold).
    v_significant = v_lo > 0 or v_hi < 0
    v_too_large = abs(v_shift) > thresholds.max_verbosity_shift

    clauses = {
        "agreement_ok": agreement >= thresholds.min_agreement,
        "position_ok": position_p >= thresholds.alpha,
        "self_preference_ok": self_delta is None or self_delta <= thresholds.max_self_pref,
        "verbosity_ok": not (v_significant and v_too_large),
    }
    return {"passed": all(clauses.values()), "clauses": clauses}


def run_calibration(
    pairs: Sequence[VotePair],
    judge: Judge,
    *,
    rng: np.random.Generator,
    thresholds: Thresholds,
    judge_kind: str = "llm",
) -> dict[str, Any]:
    """Run agreement + all three bias probes and attach the gate verdict.

    ``judge_kind`` records what produced the verdicts (e.g. ``llm:gpt-4o-mini`` or
    the synthetic offline oracle) so a report can never be mistaken for a real
    model calibration.
    """
    report: dict[str, Any] = {
        "judge_kind": judge_kind,
        "agreement": agreement_report(pairs, judge, rng=rng),
        "position": position_bias(judge, pairs),
        "verbosity": verbosity_bias(judge, pairs, rng=rng),
        "self_preference": self_preference_bias(judge, pairs),
        "thresholds": asdict(thresholds),
    }
    report["gate"] = gate(report, thresholds)
    return report


def _build_offline_judge(pairs: Sequence[VotePair]) -> FakeJudge:
    """A deterministic, keyless ORACLE stand-in for smoke-testing only.

    WARNING: this judge LEAKS THE LABELS — it reads each pair's human-preferred
    answer text and votes it straight back. Its agreement, α, and bias numbers are
    therefore meaningless as a calibration; it exists solely to prove the
    pipeline + gate run end-to-end without an API call. Because it decides by
    answer *content* it is also swap-invariant (no position bias) and its name is
    not a contestant family (self-preference n/a). For a real result, run the live
    path against actual MT-Bench votes.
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
    kind = report.get("judge_kind", "llm")
    lines = [
        "# Judge Calibration Report",
        "",
        f"**Gate: {verdict}**",
        "",
        f"Verdict source: `{kind}`",
    ]
    if "synthetic" in kind.lower():
        lines += [
            "",
            "> ⚠️ **WARNING: this is NOT a real calibration.** The offline run uses a "
            "synthetic oracle judge that reads the human labels and votes them back, "
            "purely to smoke-test the pipeline and gate. The numbers below are "
            "meaningless as a measure of any real judge. Run the live path against "
            "actual MT-Bench votes for a real result.",
        ]
    lines += [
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
    parser.add_argument(
        "--format",
        choices=("normalized", "mt-bench"),
        default="normalized",
        help="raw schema of --votes: pre-normalized JSONL, or MT-Bench human judgments",
    )
    parser.add_argument("--offline", action="store_true", help="keyless smoke demo (synthetic)")
    parser.add_argument("--model", default=os.environ.get("JUDGE_MODEL", "gpt-4o-mini"))
    parser.add_argument("--cache", help="path to a verdict cache (recommended for live runs)")
    parser.add_argument("--out-dir", default="results")
    parser.add_argument("--min-agreement", type=float, default=0.6)
    parser.add_argument("--alpha", type=float, default=0.05)
    parser.add_argument("--max-self-pref", type=float, default=0.15)
    parser.add_argument("--max-verbosity-shift", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)

    thresholds = Thresholds(
        args.min_agreement, args.alpha, args.max_self_pref, args.max_verbosity_shift
    )
    rng = np.random.default_rng(args.seed)

    if args.offline:
        pairs = load_votes(_OFFLINE_VOTES)
        judge: Judge = _build_offline_judge(pairs)
        judge_kind = _OFFLINE_JUDGE_KIND
    else:
        if not args.votes:
            parser.error("--votes is required unless --offline is set")
        pairs = load_mt_bench_votes(args.votes) if args.format == "mt-bench" else load_votes(
            args.votes
        )
        judge = _make_judge(args.model)
        if args.cache:
            from llm_judge_calibration.judges.caching import CachingJudge

            judge = CachingJudge(judge, args.cache)
        judge_kind = f"llm:{args.model}"

    report = run_calibration(pairs, judge, rng=rng, thresholds=thresholds, judge_kind=judge_kind)

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "calibration_report.json").write_text(json.dumps(report, indent=2))
    (out / "calibration_report.md").write_text(_render_markdown(report))

    print(_render_markdown(report))
    return 0 if report["gate"]["passed"] else 1


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
