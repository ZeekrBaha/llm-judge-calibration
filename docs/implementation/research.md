# Research — LLM-as-Judge Calibration

## User goal
Prove that an LLM pairwise judge can (or cannot) be trusted, by measuring its
agreement with **human** preference labels and quantifying three known failure
modes — position, verbosity, and self-preference bias — with significance tests,
not vibes. Output: a one-command calibration report with a PASS/FAIL gate.

## Audience
Hiring managers / senior engineers reviewing an AI-evaluation portfolio. The
README is the pitch; the gate is the proof.

## Success criteria
- `Evidence` Judge-vs-human agreement reported as accuracy + Krippendorff's α +
  bootstrap 95% CI on a held public dataset.
- `Evidence` Each of the 3 biases produces a number with a significance test
  (McNemar for paired flips; bootstrap CI for effect deltas).
- `Evidence` One command runs the whole thing and exits non-zero on gate failure.
- `Evidence` Offline determinism: the demo runs with **no API key** via committed
  fixtures.

## Constraints
- `Constraint` Stack = **Python 3.12 + uv + pytest**, TDD mandatory (per repo
  family convention and machine-global rules). This overrides the skill's default
  Next.js stack — this is a CLI/library, no UI.
- `Constraint` Dependency-light by design: `numpy`, `scipy`, `scikit-learn`,
  plus `openai` only behind the optional `judge` extra. **No deepeval, no
  promptfoo** — this repo must share zero implementation code with the sibling
  harnesses (`eval-hotel-bot-eval-deepeval`, `eval-RAG-Expert-Finder-Eval-Harness`).
- `Constraint` Public data only (plan §6 honesty checklist). No proprietary sets.
- `Constraint` Secrets via env vars only; `.env` gitignored.

## Data source
- `Evidence` **MT-Bench human judgments** — public pairwise human preference votes
  over model answer pairs (the canonical LLM-judge-vs-human dataset; the MT-Bench
  paper itself reports ~80% judge/human agreement and documents position +
  verbosity + self-enhancement bias). Fits a pairwise judge directly.
- `Assumption` We subsample a deterministic slice for the committed fixture so
  tests run offline and fast; the full set is fetched on demand for live runs.
- `Assumption` Vote schema normalized to
  `{question_id, model_a, model_b, answer_a, answer_b, winner∈{A,B,tie}}`.

## Models / judge
- `Assumption` Default judge model `gpt-4o-mini` via OpenAI-compatible client,
  swappable by env (`JUDGE_MODEL`, `OPENAI_BASE_URL`) so DeepSeek / local vLLM
  also work. Judge is injected behind a `Judge` Protocol so a `FakeJudge` drives
  deterministic tests.

## Why this is a distinct project (not a reuse of siblings)
| Axis | Sibling repos | This repo |
|---|---|---|
| Object | hotel bot / RAG SUT graded by a judge | the judge itself, no SUT |
| Verdict shape | pointwise pass/fail | **pairwise preference (A/B/tie)** |
| Data | self-labeled fixtures | **public MT-Bench human votes** |
| Stats | Cohen's κ + Wilson | **Krippendorff α + Bradley-Terry + McNemar + bootstrap** |
| Self-preference | avoided by design, never measured | **measured** via round-robin inflation Δ |
| Stack | deepeval / promptfoo | pure numpy/scipy/sklearn |

## Risks / unknowns
- `Risk` MT-Bench raw format drift → isolate parsing in one loader with a fixture
  contract test.
- `Risk` Live judge cost/nondeterminism → cache live verdicts to JSON; all logic
  testable offline with fakes.
- `Risk` Krippendorff α / Bradley-Terry correctness → unit-test against textbook
  worked examples before trusting any real number.
- `Unknown` Exact agreement number for our chosen judge — that's the experiment;
  README states it as a measured result, not a claim.
