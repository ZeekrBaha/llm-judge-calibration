# Requirements

## Functional

### FR1 — Data loading
- FR1.1 Load MT-Bench pairwise human votes into the normalized schema
  `{question_id, model_a, model_b, answer_a, answer_b, winner∈{A,B,tie}}`.
- FR1.2 A committed fixture (`tests/fixtures/votes_sample.jsonl`) supports offline
  tests; malformed rows raise a clear, typed error (no silent drops).

### FR2 — Judge
- FR2.1 `Judge` Protocol: `vote(pair) -> Verdict('A'|'B'|'tie')`.
- FR2.2 `OpenAIJudge` issues a pairwise prompt and parses the verdict; unparseable
  responses map to `tie` and are counted, never crash.
- FR2.3 `FakeJudge` returns scripted verdicts for deterministic tests.

### FR3 — Agreement (judge vs human)
- FR3.1 Accuracy of judge winner vs human winner (ties handled explicitly).
- FR3.2 Krippendorff's α (nominal) between judge and human labels.
- FR3.3 Bradley-Terry strength ranking of models from pairwise outcomes.
- FR3.4 Bootstrap 95% CI on the agreement metric.

### FR4 — Bias probes (each returns an effect + a significance result)
- FR4.1 **Position**: judge each pair in both orders (A-first, B-first); report
  flip rate and McNemar p-value on order-induced flips.
- FR4.2 **Verbosity**: build length-controlled twins (same answer, neutrally
  padded); report the shift in preference toward the longer twin + bootstrap CI.
- FR4.3 **Self-preference** (human-reference Δ, single judge): over pairs where the
  judge's own model family competes, report
  `delta = judge_own_family_win_rate − human_own_family_win_rate`. Positive Δ means
  the judge favors its own family beyond what humans grant. When the judge's family
  is not a contestant, report `n/a` (delta=None) and skip the gate clause.
  - *Future extension (not implemented):* a true round-robin — N judges each scoring
    all N families incl. their own, measuring own-model inflation vs the cross-model
    mean. Requires ≥2 judges; out of scope for the single-judge calibration here.

### FR5 — Report + gate
- FR5.1 `calibrate` CLI writes `results/calibration_report.json` and `.md`.
- FR5.2 Gate PASS iff: agreement ≥ `--min-agreement` AND position McNemar p ≥
  `--alpha` (no significant order effect) AND self-preference Δ ≤ `--max-self-pref`.
- FR5.3 Exit code 0 on PASS, 1 on FAIL.
- FR5.4 `--offline` runs the whole pipeline from fixtures with no network/keys.

## Non-functional
- NFR1 TDD: no production code without a failing test first.
- NFR2 `ruff` + `mypy --strict` clean.
- NFR3 Offline test suite < 10s, no network.
- NFR4 Determinism: fixed seeds for bootstrap; cached live verdicts.

## Non-goals
- No web UI / dashboard.
- No training or fine-tuning of judges.
- No proprietary datasets.
- Not a general eval framework — scope is judge calibration only.

## Traceability (requirement → task → validation)
| Req | Task | Validates with |
|---|---|---|
| FR1 | T4 | `tests/test_loader.py` |
| FR2 | T5 | `tests/test_judge.py` |
| FR3 | T3,T6 | `tests/test_stats.py`, `tests/test_agreement.py` |
| FR4 | T7 | `tests/test_bias_*.py` |
| FR5 | T8 | `tests/test_calibrate.py` |
