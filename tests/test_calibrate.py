"""Report assembly + gate logic + keyless offline CLI run."""
import json

import numpy as np

from llm_judge_calibration.data.loader import VotePair
from llm_judge_calibration.judges.base import FakeJudge
from llm_judge_calibration.report.calibrate import (
    Thresholds,
    gate,
    main,
    run_calibration,
)

THRESH = Thresholds(min_agreement=0.6, alpha=0.05, max_self_pref=0.15)


def _report(accuracy, position_p, self_delta, verbosity_shift=0.0, verbosity_ci=(-0.3, 0.3)):
    return {
        "agreement": {"accuracy": accuracy},
        "position": {"mcnemar_p": position_p},
        "self_preference": {"delta": self_delta},
        "verbosity": {"shift": verbosity_shift, "shift_ci": list(verbosity_ci)},
    }


# --------------------------------------------------------------------------- #
# gate
# --------------------------------------------------------------------------- #
def test_gate_passes_clean_report():
    assert gate(_report(0.8, 0.4, 0.05), THRESH)["passed"] is True


def test_gate_fails_low_agreement():
    assert gate(_report(0.4, 0.4, 0.05), THRESH)["passed"] is False


def test_gate_fails_significant_position_bias():
    assert gate(_report(0.8, 0.001, 0.05), THRESH)["passed"] is False


def test_gate_fails_high_self_preference():
    assert gate(_report(0.8, 0.4, 0.9), THRESH)["passed"] is False


def test_gate_skips_self_preference_when_not_measurable():
    # delta None (judge family absent) must not fail the gate
    assert gate(_report(0.8, 0.4, None), THRESH)["passed"] is True


def test_gate_fails_significant_large_verbosity_bias():
    rep = _report(0.8, 0.4, 0.05, verbosity_shift=0.5, verbosity_ci=(0.3, 0.7))
    assert gate(rep, THRESH)["passed"] is False


def test_gate_allows_large_verbosity_when_ci_includes_zero():
    rep = _report(0.8, 0.4, 0.05, verbosity_shift=0.5, verbosity_ci=(-0.1, 0.7))
    assert gate(rep, THRESH)["passed"] is True


def test_gate_allows_significant_but_small_verbosity():
    rep = _report(0.8, 0.4, 0.05, verbosity_shift=0.05, verbosity_ci=(0.01, 0.09))
    assert gate(rep, THRESH)["passed"] is True


# --------------------------------------------------------------------------- #
# run_calibration
# --------------------------------------------------------------------------- #
def test_run_calibration_has_all_blocks():
    pairs = [
        VotePair("q1", "m1", "m2", "a" * 30, "b" * 5, "A"),
        VotePair("q2", "m2", "m3", "a" * 5, "b" * 30, "B"),
    ]
    winners = {p.question_id: p.winner for p in pairs}
    judge = FakeJudge(lambda p: winners.get(p.question_id, "tie"), name="probe")
    rep = run_calibration(pairs, judge, rng=np.random.default_rng(0), thresholds=THRESH)
    for key in ("agreement", "position", "verbosity", "self_preference", "gate"):
        assert key in rep


# --------------------------------------------------------------------------- #
# CLI offline
# --------------------------------------------------------------------------- #
def test_run_calibration_records_judge_kind():
    pairs = [VotePair("q1", "m1", "m2", "aaaa", "b", "A")]
    judge = FakeJudge(lambda p: "A", name="probe")
    rep = run_calibration(
        pairs, judge, rng=np.random.default_rng(0), thresholds=THRESH, judge_kind="llm:test"
    )
    assert rep["judge_kind"] == "llm:test"


def test_main_offline_exits_zero_and_writes_report(tmp_path):
    out = tmp_path / "out"
    code = main(["--offline", "--out-dir", str(out)])
    assert code == 0
    assert (out / "calibration_report.json").exists()
    assert (out / "calibration_report.md").exists()
    data = json.loads((out / "calibration_report.json").read_text())
    assert data["gate"]["passed"] is True


def test_offline_report_is_labeled_synthetic_and_label_leaking(tmp_path):
    out = tmp_path / "out"
    main(["--offline", "--out-dir", str(out)])
    data = json.loads((out / "calibration_report.json").read_text())
    assert "synthetic" in data["judge_kind"].lower()
    md = (out / "calibration_report.md").read_text()
    # the markdown must bluntly disclose that offline is a leaking smoke test
    assert "WARNING" in md
    assert "not a real calibration" in md.lower()
