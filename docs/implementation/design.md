# Design

## Pipeline (data flow)
```
MT-Bench human votes ──► loader ──► [VotePair, ...]
                                        │
                  ┌─────────────────────┼───────────────────────┐
                  ▼                     ▼                        ▼
            Judge.vote()          bias probes              (human winners)
            (per pair)        position/verbosity/self-pref       │
                  │                     │                        │
                  └──────► agreement (accuracy, α, BT, CI) ◄─────┘
                                        │
                                        ▼
                            report.calibrate → JSON + MD + gate exit code
```

## Modules
- `data/loader.py` — parse + normalize MT-Bench → `VotePair` dataclass. Typed
  errors on malformed input.
- `judges/base.py` — `Verdict = Literal['A','B','tie']`; `Judge` Protocol; `FakeJudge`.
- `judges/openai_judge.py` — pairwise prompt, response→Verdict parse, tie fallback.
- `calibration/stats.py` — pure: `krippendorff_alpha`, `bootstrap_ci`,
  `mcnemar_test`, `cohens_kappa` (kept for completeness). No I/O, no randomness
  except a seeded RNG argument.
- `calibration/agreement.py` — `accuracy`, `bradley_terry`, assembles the
  agreement block from judge verdicts + human winners.
- `bias/position.py`, `bias/verbosity.py`, `bias/self_preference.py` — each takes a
  judge + pairs, returns `{effect, stat, p_or_ci}`.
- `report/calibrate.py` — CLI orchestration, report rendering, gate logic, exit code.

## Key decisions
- `Verdict` is a 3-way literal; ties are first-class everywhere (MT-Bench has ties;
  collapsing them silently biases accuracy).
- Judge behind a Protocol + DI → all orchestration is testable with `FakeJudge`,
  zero network in CI.
- Stats are pure functions validated against textbook values — the single most
  important correctness gate, built first.
- Position bias uses **McNemar** (the correct paired-nominal test for "same items,
  did order flip the verdict"), not a raw flip count.
- Self-preference (single judge) uses human labels as the unbiased reference:
  `delta = judge_own_family_win_rate − human_own_family_win_rate` over pairs where
  the judge's family competes. If the family is not a contestant, the probe reports
  `n/a` and the gate skips that clause (documented, not silent). A true round-robin
  (N judges, own-model inflation vs cross-model mean) is a future extension, not
  implemented here.

## Error handling
- Loader: malformed row → `VoteParseError` with row index.
- Judge: unparseable model output → `tie` + increment `parse_failures` (surfaced
  in report), never an exception that aborts a run.
- CLI: missing key in non-offline mode → actionable message, exit 2.

## Observability
- Report includes `n_pairs`, `parse_failures`, `judge_model`, per-metric CIs, and
  the exact gate thresholds + each clause's pass/fail.

## Security / privacy
- Public data only. API key via env, `.env` gitignored. No PII. Live verdicts
  cached to `results/` (gitignored) so re-runs are free and deterministic.
