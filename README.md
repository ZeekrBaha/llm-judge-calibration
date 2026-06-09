# LLM-as-Judge Calibration

> **One sentence:** before you trust an LLM judge's pairwise verdicts, this repo
> measures how often it agrees with **humans** and quantifies three ways it cheats
> — **position**, **verbosity**, and **self-preference** bias — with significance
> tests, then **gates** on the result.

Most people *use* an LLM judge and trust the number. This repo *calibrates* the
judge first: it treats the judge itself as the system under test, scores it against
public human preference labels (MT-Bench), and refuses to ship a judge that is
order-sensitive, length-fooled, or in love with its own family.

> **Read this before the numbers.** A *real* calibration result requires the live
> path against actual MT-Bench human votes (see [Live run](#live-run-real-judge)).
> The bundled `--offline` command is a **synthetic smoke test**: it uses an oracle
> judge that reads the labels and votes them back, only to prove the pipeline and
> gate run without an API key. Its numbers are meaningless as a calibration and the
> report says so in a banner. There is **no human MT-Bench data committed** to this
> repo — you place it yourself (see [Data](#data)).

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

## Quickstart — synthetic smoke test (no API key)

This proves the pipeline + gate run end-to-end. **It is not a calibration result**
— the offline judge leaks the labels on purpose. See the banner in the output.

```bash
uv sync
uv run calibrate --offline      # synthetic oracle on bundled demo data, exits 0/1
```

Sample output (see [`docs/sample-calibration-report.md`](docs/sample-calibration-report.md)):

```
**Gate: PASS ✅**
Verdict source: synthetic-oracle (label-leaking smoke; NOT a real calibration)
⚠️ WARNING: this is NOT a real calibration. ...
- Accuracy: 0.800   Krippendorff α: 0.664        # meaningless: oracle reads the labels
- Position: flip 0.000  Verbosity: shift +0.000  Self-preference: Δ n/a
```

## Live run (real judge) — the only path that produces a real result

```bash
cp .env.example .env          # set OPENAI_API_KEY (any OpenAI-compatible endpoint)
uv run --extra judge calibrate \
    --votes data/mt_bench_human_judgments.jsonl --format mt-bench \
    --model gpt-4o-mini --cache results/verdicts.json
```

`--format mt-bench` parses the raw public schema; `--cache` memoizes verdicts so the
position/verbosity probes don't re-pay for the same comparison (and runs are
reproducible). A documented example run (size, parse failures, cost) lives in
[`docs/implementation/validation-report.md`](docs/implementation/validation-report.md).

### Real result — gpt-4o-mini as a judge (200 MT-Bench votes)

Full report: [`docs/sample-live-gpt-4o-mini.md`](docs/sample-live-gpt-4o-mini.md).

```
**Gate: FAIL ❌**   Verdict source: llm:gpt-4o-mini   (200 pairs, ~$0.05)
- Accuracy 0.620 (CI 0.555–0.685)   Krippendorff α 0.348
- Position: flip 0.144, McNemar p=0.005      → FAIL (order-sensitive)
- Verbosity: shift −0.413 (CI −0.453–−0.367) → FAIL (brevity bias: prefers shorter)
- Self-preference: Δ n/a (not an MT-Bench contestant)
```

gpt-4o-mini agrees with humans only **62%** of the time, **flips its content
choice 14%** of the time when you swap answer order, and in a length-controlled
test **prefers the shorter answer ~70%** of the time. The gate refuses to trust it
— exactly the point: most people would have used this judge and reported its
numbers as ground truth.

## Data

No human votes are committed. To run the live path, place MT-Bench human judgments
at `data/mt_bench_human_judgments.jsonl`:

```bash
# from the public dataset lmsys/mt_bench_human_judgments (HF), export rows as JSONL.
# Each raw row has: question_id, model_a, model_b, winner, conversation_a/b (turns).
python -c "from datasets import load_dataset; \
ds=load_dataset('lmsys/mt_bench_human_judgments', split='human'); \
ds.to_json('data/mt_bench_human_judgments.jsonl')"
```

The adapter (`load_mt_bench_votes`) grades the final turn: question = last user
message, each answer = last assistant message of its conversation.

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
      AND  position McNemar p ≥ --alpha (0.05)             # no significant order effect
      AND  (self-preference Δ is None OR Δ ≤ --max-self-pref (0.15))
      AND  NOT (verbosity CI excludes 0 AND |shift| > --max-verbosity-shift (0.15))
```
All three bias modes are gated. Verbosity fails only when the effect is both
significant (bootstrap CI excludes zero) and large. Exit code `0` on PASS, `1` on
FAIL — drop it into CI to block a regressed judge.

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
uv run pytest          # 60 tests, offline, < 1s
uv run ruff check .
uv run mypy src
```
