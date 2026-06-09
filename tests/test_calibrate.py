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


def _report(accuracy, position_p, self_delta):
    return {
        "agreement": {"accuracy": accuracy},
        "position": {"mcnemar_p": position_p},
        "self_preference": {"delta": self_delta},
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
def test_main_offline_exits_zero_and_writes_report(tmp_path):
    out = tmp_path / "out"
    code = main(["--offline", "--out-dir", str(out)])
    assert code == 0
    assert (out / "calibration_report.json").exists()
    assert (out / "calibration_report.md").exists()
    data = json.loads((out / "calibration_report.json").read_text())
    assert data["gate"]["passed"] is True
