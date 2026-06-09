# Validation Plan

Defined before coding. Commands run from repo root.

## Gates (all must pass before "done")
| Gate | Command | Pass condition |
|---|---|---|
| Unit + integration | `uv run pytest -q` | all green, no network |
| Lint | `uv run ruff check .` | clean |
| Types | `uv run mypy src` | clean (strict) |
| Offline smoke demo | `uv run calibrate --offline` | exit 0, synthetic banner, report written |
| Failure path | engineered-biased fixture | `calibrate` exits 1 (covered by test) |

Gate clauses (all in `report.calibrate.gate`): agreement ≥ min, position McNemar
p ≥ alpha, self-preference Δ ≤ max (or n/a), and verbosity not (significant AND
large). All four are unit-tested for both PASS and FAIL.

## Statistical correctness (the critical gate)
- Krippendorff α, McNemar, bootstrap CI each validated against a **textbook
  worked example** in `tests/test_stats.py`. A stats bug invalidates every headline
  number, so these tests gate everything downstream.

## Determinism
- Bootstrap uses a seeded RNG passed in; same seed → same CI.
- Live judge verdicts cached to `results/*.json`; re-runs reproduce without API.

## Anti-slop / honesty (plan §6)
- [ ] Public data only (MT-Bench). No proprietary set.
- [ ] All reported numbers are **measured**, labeled as results not claims.
- [ ] Self-preference reported as `n/a` when only one judge family is present —
      never silently dropped from the gate.
- [ ] `parse_failures` surfaced in the report (no hidden tie inflation).
- [ ] One-command run produces a pass/fail gate.

## Validation report
After implementation, `validation-report.md` records: exact commands, test counts,
ruff/mypy results, the offline gate exit code, and any skipped checks + open risks.

## Out of scope for validation
- No UI → no visual/accessibility gate.
- Live-model agreement number is environment-dependent; CI validates the
  pipeline + offline gate, not a specific live score.
