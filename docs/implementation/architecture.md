# Architecture

## Layout
```
src/llm_judge_calibration/
  data/loader.py            VotePair, load_votes()
  judges/base.py            Verdict, Judge(Protocol), FakeJudge
  judges/openai_judge.py    OpenAIJudge (optional 'judge' extra)
  calibration/stats.py      krippendorff_alpha, bootstrap_ci, mcnemar_test, cohens_kappa
  calibration/agreement.py  accuracy, bradley_terry, agreement_report()
  bias/position.py          position_bias()
  bias/verbosity.py         verbosity_bias()
  bias/self_preference.py   self_preference_bias()
  report/calibrate.py       main() CLI → JSON + MD + exit code
tests/                      mirror of the above, test-first
tests/fixtures/             votes_sample.jsonl, canned verdicts
results/                    run outputs (gitignored)
docs/                       this package
```

## Dependency direction
`report` → {`agreement`, `bias`, `judges`, `data`} → `calibration/stats` (leaf).
`stats` depends on numpy/scipy only. Nothing depends on `report`. `openai` is
imported lazily inside `openai_judge.py` so the core installs/tests without it.

## Data contract
```python
@dataclass(frozen=True)
class VotePair:
    question_id: str
    model_a: str
    model_b: str
    answer_a: str
    answer_b: str
    winner: Verdict      # 'A' | 'B' | 'tie'  (human label)
```

## Stats interfaces (pure)
- `krippendorff_alpha(coders: list[list[Verdict|None]]) -> float`
- `bootstrap_ci(values, statistic, *, n=2000, rng) -> tuple[lo, hi]`
- `mcnemar_test(b: int, c: int) -> tuple[statistic, p_value]`  # discordant counts
- `cohens_kappa(a, b) -> float`

## Gate logic (single source of truth in report.calibrate)
```
PASS = (agreement >= min_agreement)
   and (position.mcnemar_p >= alpha)          # no significant order effect
   and (self_pref.delta is None or self_pref.delta <= max_self_pref)
```

## CI (planned)
GitHub Actions: `uv sync` → `uv run pytest` (offline) → `ruff check` →
`mypy --strict` → `uv run calibrate --offline` (must exit 0 on the fixture).

## Build / run
- Test: `uv run pytest`
- Lint/type: `uv run ruff check . && uv run mypy src`
- Demo (keyless): `uv run calibrate --offline`
- Live: `uv run --extra judge calibrate --model gpt-4o-mini`
