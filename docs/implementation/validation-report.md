# Validation Report

Date: 2026-06-09. Stack: Python 3.12 + uv 0.10.10. All commands from repo root.

## Commands run

| Gate | Command | Result |
|---|---|---|
| Unit + integration | `uv run pytest -q` | **60 passed** in ~0.5s, no network |
| Lint | `uv run ruff check .` | **clean** |
| Types | `uv run mypy src` | **clean** (strict, 17 source files) |
| Offline smoke demo | `uv run calibrate --offline` | **exit 0**, gate PASS, report written |

## Test inventory (60)
- `test_stats.py` (10) — Cohen κ, Krippendorff α, McNemar, bootstrap CI vs
  hand-computed textbook values (κ=0.40, α=8/13, McNemar p≈0.100).
- `test_loader.py` (8) — normalization, tie handling, malformed-row errors, question field.
- `test_mt_bench_adapter.py` (4) — raw MT-Bench schema → VotePair, multi-turn, errors.
- `test_judge.py` (7) — FakeJudge, OpenAIJudge parsing, tie fallback, prompt content+question.
- `test_caching_judge.py` (6) — memoize once, order/question/model-sensitive keys, persistence, name.
- `test_agreement.py` (6) — accuracy, Bradley-Terry transitivity, report structure.
- `test_bias_position.py` (2) — biased vs content-based judge; McNemar significance.
- `test_bias_verbosity.py` (3) — length-preferring vs position-only judge; CI excludes 0; probe keeps question.
- `test_bias_self_pref.py` (2) — self-preferring Δ>0; absent-family → n/a.
- `test_calibrate.py` (12) — 4-clause gate (incl. verbosity), report blocks, judge_kind,
  synthetic-smoke honesty banner, keyless offline CLI exit 0.

## TDD evidence
Every module was driven RED → GREEN: the failing import/assertion was observed
before implementation (see per-task commits). Stats core built first as the
correctness gate for all downstream numbers.

## Offline SMOKE result (synthetic oracle, keyless — NOT a calibration)
The offline judge reads the labels and votes them back; these numbers only prove
the pipeline + gate run. The report carries a WARNING banner saying so.
```
Gate: PASS ✅   Verdict source: synthetic-oracle (label-leaking smoke)
Accuracy 0.800 (CI 0.500–1.000) · Krippendorff α 0.664      ← meaningless (oracle)
Position flip 0.000, McNemar p=1.000 · Verbosity shift +0.000 (CI -0.300–+0.300)
Self-preference Δ n/a (own family not a contestant)
```

## Live smoke (manual, not in CI)
A real calibration needs the live path. Run it once and record the result here:

```bash
cp .env.example .env   # set OPENAI_API_KEY
uv run --extra judge calibrate \
    --votes data/mt_bench_human_judgments.jsonl --format mt-bench \
    --model gpt-4o-mini --cache results/verdicts.json --out-dir results
```

Recorded run (2026-06-09, real API call against `lmsys/mt_bench_human_judgments`):

| Field | Value |
|---|---|
| Judge model | gpt-4o-mini (default OpenAI) |
| Dataset / rows | mt_bench_human_judgments / **200** pairs (deterministic stride subset) |
| Accuracy vs humans | **0.620** (95% CI 0.555–0.685) |
| Krippendorff α | **0.348** |
| Position | flip rate 0.144, **McNemar p=0.005** (n=194) → significant |
| Verbosity shift (CI) | **−0.413** (−0.453 to −0.367, n=150) → significant **brevity** bias |
| Self-preference Δ | n/a (gpt-4o-mini is not an MT-Bench contestant family) |
| Judge parse failures | 0 |
| Calls / cost | ~800 calls (agreement 200 + position 400 + verbosity ~200); ≈ **$0.05**; cached to `results/verdicts.json` so re-runs are free |
| Wall time | ~7 min (sequential) |
| **Gate** | **FAIL ❌** (position_ok FAIL, verbosity_ok FAIL) — exit 1 |

**Finding:** as a pairwise judge, gpt-4o-mini agrees with humans only 62% of the
time (α=0.35), is **order-sensitive** (re-judging with answers swapped flips the
content winner 14% of the time, significant), and shows a strong **brevity bias**
(in a length-controlled twin test it picks the *shorter* answer ~70% of the time).
The gate therefore refuses to trust it — which is the entire point of the project.
Full report: [`docs/sample-live-gpt-4o-mini.md`](../sample-live-gpt-4o-mini.md).

## Skipped / out of scope
- **Live judge agreement number** — environment-dependent (needs API key); CI
  validates the pipeline + synthetic-smoke gate, not a specific live score. The live
  path is exercised manually (template above).
- No UI → no visual/accessibility gate (per validation-plan).

## Open risks
- `Risk` MT-Bench raw download format may differ from the normalized loader input;
  a thin adapter may be needed when wiring the full public set (loader contract is
  fixture-tested, so the blast radius is one function).
- `Risk` Bradley-Terry on a fully dominant model is normalized to keep ordering;
  absolute strengths are not calibrated probabilities (ranking only, as documented).
