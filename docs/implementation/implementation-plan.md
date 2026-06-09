# Implementation Plan (TDD order)

Each task: RED (failing test) → GREEN (minimal code) → REFACTOR. Run the relevant
test at each transition. End-of-task: that module's tests + ruff + mypy green.

## T3 — stats core  (build FIRST; no network)
Files: `calibration/stats.py`, `tests/test_stats.py`
- RED: assert `krippendorff_alpha`, `mcnemar_test`, `bootstrap_ci`, `cohens_kappa`
  against **textbook worked examples** (known inputs → known outputs).
- GREEN: implement with numpy/scipy.
- Acceptance: textbook values match to 3 dp; perfect agreement → α=1.0;
  independent → α≈0.

## T4 — data loader
Files: `data/loader.py`, `tests/test_loader.py`, `tests/fixtures/votes_sample.jsonl`
- RED: load fixture → list[VotePair]; malformed row → `VoteParseError`.
- GREEN: parse + normalize winner to Verdict.
- Acceptance: fixture round-trips; ties preserved; bad row names its index.

## T5 — judge layer
Files: `judges/base.py`, `judges/openai_judge.py`, `tests/test_judge.py`
- RED: `FakeJudge` returns scripted verdicts; `OpenAIJudge` parses a canned
  response (client injected/mocked); garbage response → `tie` + parse_failures++.
- GREEN: Protocol + both impls; lazy `openai` import.
- Acceptance: no network in tests; tie fallback counted.

## T6 — agreement
Files: `calibration/agreement.py`, `tests/test_agreement.py`
- RED: canned judge verdicts + human winners → known accuracy, α, BT ranking, CI.
- GREEN: implement; reuse stats.
- Acceptance: BT ranks a dominant model first; accuracy excludes/handles ties per spec.

## T7 — bias probes
Files: `bias/position.py`, `bias/verbosity.py`, `bias/self_preference.py`,
`tests/test_bias_position.py`, `tests/test_bias_verbosity.py`, `tests/test_bias_self_pref.py`
- RED per probe with a `FakeJudge` engineered to exhibit / not exhibit the bias:
  - position: a judge that always picks "A" → max flip rate, significant McNemar.
  - verbosity: a judge that prefers the padded twin → positive shift, CI excludes 0.
  - self-preference: a judge that inflates its own family → Δ>0; single-family → n/a.
- GREEN: implement each probe returning `{effect, stat, p_or_ci}`.

## T8 — report + gate
Files: `report/calibrate.py`, `tests/test_calibrate.py`
- RED: integration on fixtures — engineered-clean inputs → exit 0; engineered-biased
  → exit 1; `--offline` needs no key; report JSON has all blocks + thresholds.
- GREEN: orchestrate, render JSON+MD, gate, exit codes, argparse.
- Acceptance: both PASS and FAIL paths covered; `calibrate --offline` exits 0.

## T9 — finalize
- README pitch with the measured numbers + one-command run.
- `validation-report.md` with commands + counts.
- Full suite + ruff + mypy green; `calibrate --offline` exit 0. GitHub Actions CI.

## Rollback
Each task is one commit; revert is per-commit. Stats core has no external deps so
it can never break the build for network reasons.
