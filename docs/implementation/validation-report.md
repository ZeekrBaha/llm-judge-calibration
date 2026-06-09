# Validation Report

Date: 2026-06-09. Stack: Python 3.12 + uv 0.10.10. All commands from repo root.

## Commands run

| Gate | Command | Result |
|---|---|---|
| Unit + integration | `uv run pytest -q` | **41 passed** in ~0.5s, no network |
| Lint | `uv run ruff check .` | **clean** |
| Types | `uv run mypy src` | **clean** (strict, 16 source files) |
| Offline gate demo | `uv run calibrate --offline` | **exit 0**, gate PASS, report written |

## Test inventory (41)
- `test_stats.py` (10) — Cohen κ, Krippendorff α, McNemar, bootstrap CI vs
  hand-computed textbook values (κ=0.40, α=8/13, McNemar p≈0.100).
- `test_loader.py` (6) — MT-Bench normalization, tie handling, malformed-row errors.
- `test_judge.py` (6) — FakeJudge, OpenAIJudge parsing, tie fallback, prompt content.
- `test_agreement.py` (6) — accuracy, Bradley-Terry transitivity, report structure.
- `test_bias_position.py` (2) — biased vs content-based judge; McNemar significance.
- `test_bias_verbosity.py` (2) — length-preferring vs position-only judge; CI excludes 0.
- `test_bias_self_pref.py` (2) — self-preferring Δ>0; absent-family → n/a.
- `test_calibrate.py` (7) — gate clauses, report blocks, keyless offline CLI exit 0.

## TDD evidence
Every module was driven RED → GREEN: the failing import/assertion was observed
before implementation (see per-task commits). Stats core built first as the
correctness gate for all downstream numbers.

## Offline gate result (bundled data, keyless)
```
Gate: PASS ✅
Accuracy 0.800 (CI 0.500–1.000) · Krippendorff α 0.664
Position flip 0.000, McNemar p=1.000 · Verbosity shift +0.000 (CI -0.300–+0.300)
Self-preference Δ n/a (own family not a contestant)
```

## Skipped / out of scope
- **Live judge agreement number** — environment-dependent (needs API key); CI
  validates the pipeline + offline gate, not a specific live score. The live path
  is exercised manually via `--votes ... --model ...`.
- No UI → no visual/accessibility gate (per validation-plan).

## Open risks
- `Risk` MT-Bench raw download format may differ from the normalized loader input;
  a thin adapter may be needed when wiring the full public set (loader contract is
  fixture-tested, so the blast radius is one function).
- `Risk` Bradley-Terry on a fully dominant model is normalized to keep ordering;
  absolute strengths are not calibrated probabilities (ranking only, as documented).
