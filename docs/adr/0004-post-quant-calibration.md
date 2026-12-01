# ADR 0004 — Calibration after W4A16 quantization

**Status:** Proposed, 2026-12-01, from Gate B3 evidence. Awaiting the owner's decision.

## Context

Gate B3 measured whether W4A16 (GPTQ, Marlin, served by vLLM 0.31.0) damages basal's calibrated probabilities and whether a refit on `cal_fit` restores them. The evidence is in [`artifacts/b3/README.md`](../../artifacts/b3/README.md). The method is upstream's own fitter, the one that produced the stock file, applied to 500 `cal_fit` decisions per row. Scoring is on 800 frozen `val_eval` decisions.

## Findings

1. **Quantization does not degrade calibration on this benchmark.**
   - Under the stock `CALIBRATION.json`, W4A16 rows have a lower ECE than BF16: 0.041 / 0.046 uniform against 0.056.
   - Their 5% certified threshold holds on `val_eval`: 4.6% error at 54% coverage.
   - Accuracy changes by −0.25 pp / +0.38 pp, and every ECE difference's 95% interval spans zero.
2. **W4A16 adds zero-mean noise to the option scores and barely rescales them.** Refitted temperatures match BF16's for choice and are 7% lower for yes/no. No scalar correction is needed to undo quantization.
3. **A refit on 500 decisions is limited by the amount of labelled data, not by quantization.**
   - It lowers NLL and Brier and lowers ECE within each type.
   - It raises pooled ECE (0.066–0.073 against 0.041–0.056 stock).
   - It certifies only choice at 5% (26–29% coverage, 0 errors on `val_eval`), the same for BF16 and W4A16.
   - Certifying 1% needs at least 299 accepted FIT decisions of one type with zero errors.
4. **Yes/no is poorly calibrated on this benchmark for every row and scheme** (ECE ≥ 0.12). A single temperature does not fix it.

## Proposed decision

- **Serve W4A16 rows with the stock `CALIBRATION.json`.** There is no post-quantization recalibration step in the default recipe.
- **Keep `artifacts/b3/calibration/CALIBRATION.<row>.json` as evidence and as a validated tool path**, not as serving defaults. They halve auto-accept coverage at 5% and raise pooled ECE at this data size.
- **Refitting becomes worthwhile with more labelled data.** Upstream's guidance is about 1,000 decisions of a type for 1%. That would be a new dataset version.
- **Richer methods are a follow-up, not a gate fix.** Temperature + bias for yes/no is the first candidate.

## Consequences

- The W4A16 memory option (ADR-0005 keeps BF16 as the default server) needs no separate calibration file on this evidence.
- Gate B4 (Jetson) compares its INT4 rows with these same B3 tables, under both schemes.
