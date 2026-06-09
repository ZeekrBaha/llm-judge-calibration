# Judge Calibration Report

**Gate: FAIL ❌**

Verdict source: `llm:gpt-4o-mini`

## Agreement with humans
- Judge model: `gpt-4o-mini`
- Pairs: 200
- Accuracy: 0.620  (95% CI 0.555–0.685)
- Krippendorff α: 0.348
- Judge parse failures: 0

## Bias probes
- Position: flip rate 0.144, McNemar p=0.005 (n=194)
- Verbosity: shift -0.413 (CI -0.453–-0.367, n=150)
- Self-preference: Δ n/a (own pairs n=0)

## Gate clauses
- agreement_ok: ok
- position_ok: FAIL
- self_preference_ok: ok
- verbosity_ok: FAIL
