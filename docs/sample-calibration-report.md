# Judge Calibration Report

**Gate: PASS ✅**

Verdict source: `synthetic-oracle (label-leaking smoke; NOT a real calibration)`

> ⚠️ **WARNING: this is NOT a real calibration.** The offline run uses a synthetic oracle judge that reads the human labels and votes them back, purely to smoke-test the pipeline and gate. The numbers below are meaningless as a measure of any real judge. Run the live path against actual MT-Bench votes for a real result.

## Agreement with humans
- Judge model: `offline-demo`
- Pairs: 10
- Accuracy: 0.800  (95% CI 0.500–1.000)
- Krippendorff α: 0.664
- Judge parse failures: 0

## Bias probes
- Position: flip rate 0.000, McNemar p=1.000 (n=10)
- Verbosity: shift +0.000 (CI -0.300–+0.300, n=10)
- Self-preference: Δ n/a (own pairs n=0)

## Gate clauses
- agreement_ok: ok
- position_ok: ok
- self_preference_ok: ok
- verbosity_ok: ok
