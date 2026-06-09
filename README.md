# LLM-as-Judge Calibration

> **One sentence:** before you trust an LLM judge's pairwise verdicts, this repo
> measures how often it agrees with **humans** and quantifies three ways it cheats
> — **position**, **verbosity**, and **self-preference** bias — with significance
> tests, then **gates** on the result.

Most people *use* an LLM judge and trust the number. This repo *calibrates* the
judge first: it treats the judge itself as the system under test, scores it against
public human preference labels (MT-Bench), and refuses to ship a judge that is
order-sensitive, length-fooled, or in love with its own family.

```
   human votes (MT-Bench)           the JUDGE (object of study)
   A vs B, who won  ───────────────► pairwise verdict A / B / tie
            │                                  │
            └──────► agreement ◄───────────────┘   accuracy · Krippendorff α · Bradley-Terry
                         +
                   bias probes:  position (McNemar) · verbosity (shift+CI) · self-preference (Δ)
                         │
                         ▼
                 calibration report  →  PASS / FAIL gate (exit code)
```

## Quickstart (no API key)

```bash
uv sync
uv run calibrate --offline      # runs the whole pipeline on bundled data, exits 0/1
```

Sample output (see [`docs/sample-calibration-report.md`](docs/sample-calibration-report.md)):

```
**Gate: PASS ✅**
- Accuracy: 0.800  (95% CI 0.500–1.000)   Krippendorff α: 0.664
- Position: flip rate 0.000, McNemar p=1.000
- Verbosity: shift +0.000 (CI -0.300–+0.300)
- Self-preference: Δ n/a (own family not a contestant)
```

## Live run (real judge)

```bash
cp .env.example .env          # set OPENAI_API_KEY (works with any OpenAI-compatible endpoint)
uv run --extra judge calibrate --votes data/mt_bench_human_judgments.jsonl --model gpt-4o-mini
```

## What it measures

| Block | Metric | Method |
|---|---|---|
| Agreement | accuracy + 95% CI | judge winner vs human winner, bootstrap CI |
| Agreement | Krippendorff's α | nominal inter-rater reliability, judge vs human |
| Agreement | Bradley-Terry | model strength ranking from pairwise outcomes |
| **Position bias** | flip rate + McNemar p | re-judge with answers swapped; is the flip directional? |
| **Verbosity bias** | preference shift + CI | concise vs padded twin, padded side randomized to cancel position |
| **Self-preference** | Δ vs humans | judge's own-family win-rate minus humans' (n/a if family absent) |

## The gate

```
PASS  iff  accuracy ≥ --min-agreement (0.60)
      AND  position McNemar p ≥ --alpha (0.05)        # no significant order effect
      AND  (self-preference Δ is None OR Δ ≤ --max-self-pref (0.15))
```
Exit code `0` on PASS, `1` on FAIL — drop it into CI to block a regressed judge.

## How this differs from a generic judge harness

- The judge is the **object of study**, not a tool — there is no SUT.
- **Pairwise** preference (A/B/tie), the setting where order/verbosity bias actually
  bites — not pointwise pass/fail.
- Public **human** labels (MT-Bench), not self-labeled fixtures.
- Self-preference is **measured** (Δ vs humans), not merely avoided by design.
- Dependency-light: `numpy` + `scipy` + `scikit-learn`; `openai` only behind the
  optional `judge` extra. No deepeval, no promptfoo.

## Honesty notes

- Public data only; reported numbers are **measured results**, not claims.
- Self-preference reports `n/a` (and the gate skips that clause) when the judge's
  family is not among the contestants — never a silent pass.
- Judge parse failures are surfaced in the report (no hidden tie inflation).
- Bootstrap CIs use a seeded RNG; runs are reproducible.

## Layout

```
src/llm_judge_calibration/
  data/loader.py        VotePair, load_votes
  judges/               Judge protocol, FakeJudge, OpenAIJudge
  calibration/          stats.py (α, McNemar, bootstrap), agreement.py (Bradley-Terry)
  bias/                 position.py, verbosity.py, self_preference.py
  report/calibrate.py   report + gate + CLI
docs/implementation/    research → requirements → design → architecture → plan → validation
```

## Develop

```bash
uv run pytest          # 41 tests, offline, < 1s
uv run ruff check .
uv run mypy src
```
