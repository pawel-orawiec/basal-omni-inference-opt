# ADR 0004 — Calibration after W4A16 quantization

**Status:** Accepted, 2026-12-01, by the owner, from Gate B3 evidence.

## Context

Gate B3 measured whether W4A16 (GPTQ, Marlin, served by vLLM 0.31.0) damages basal's calibrated probabilities and whether a refit on `cal_fit` restores them. The evidence is in [`artifacts/b3/README.md`](../../artifacts/b3/README.md). The method is upstream's own fitter, the one that produced the stock file, applied to 500 `cal_fit` decisions per row. Scoring is on 800 frozen `val_eval` decisions.

## Findings

1. **Quantization does not degrade calibration on this benchmark.**
   - Under the stock `CALIBRATION.json`, W4A16 rows have a lower ECE than BF16: 0.041 / 0.046 uniform against 0.056.
   - Their 5% certified threshold holds on `val_eval`: 4.6% error at 54% coverage, pooled over types. Per type, yes/no exceeds 5% on every row, BF16 included (item 4).
   - Accuracy changes by −0.25 pp / +0.38 pp, and every ECE difference's 95% interval spans zero.
2. **W4A16 adds zero-mean noise to the option scores and barely rescales them.** Refitted temperatures match BF16's for choice and are 7% lower for yes/no. No scalar correction is needed to undo quantization.
3. **A refit on 500 decisions is limited by the amount of labelled data, not by quantization.**
   - It lowers NLL and Brier, and lowers ECE for choice and yes/no; for score, ECE does not fall on most rows.
   - It raises pooled ECE (0.066–0.073 against 0.041–0.056 stock).
   - It certifies only choice at 5% (26–29% coverage, 0 errors on `val_eval`), the same for BF16 and W4A16.
   - Certifying 1% needs at least 299 accepted FIT decisions of one type with zero errors.
4. **Yes/no is poorly calibrated on this benchmark for every row and scheme** (ECE ≥ 0.12). A single temperature does not fix it.

## Decision

This choice was made after both schemes had been scored on `val_eval`; both are reported in full, and neither was fitted or tuned on it.

- **Serve W4A16 rows with the stock `CALIBRATION.json`.** There is no post-quantization recalibration step in the default recipe.
- **Keep `artifacts/b3/calibration/CALIBRATION.<row>.json` as evidence and as a validated tool path**, not as serving defaults. They halve auto-accept coverage at 5% and raise pooled ECE at this data size.
- **The labelled calibration set is not grown now.** Upstream's guidance is about 1,000 decisions of a type for 1%; that would be a new dataset version. It is revisited only if auto-accept at 1% becomes a requirement.
- **Richer methods are a follow-up, not a gate fix.** A yes/no temperature + bias study (fitted on `cal_fit` only) is deferred until after Gate B4.

## Consequences

- The W4A16 memory option (ADR-0005 keeps BF16 as the default server) needs no separate calibration file on this evidence.
- Gate B4 (Jetson) compares its INT4 rows with these same B3 tables, under both schemes, and fits its own `CALIBRATION.jetson_int4.json` on `cal_fit` with the same tool. Serving on the Jetson follows the same rule unless the B4 evidence differs.
