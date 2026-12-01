# B3 — Quantization vs. probability calibration, and recalibration

Gate B3 of the [roadmap](../roadmap.md), executing [IMPLEMENTATION_PLAN Gate B3](../IMPLEMENTATION_PLAN.md#gate-b3--quantization-vs-probability-calibration-ece--brier--certified-thresholds--recalibration-study). Server rows only; the Jetson row is appended after B4.

## Rows

| Row | Engine | Weights | Option scores | Source |
| --- | --- | --- | --- | --- |
| E0 | eager | BF16 | logits | B0 v2 golden archives (both splits) |
| E0d | eager, ADR-0005 default (E0v+compile+ple-offload) | BF16 | logits | B2 archives (both splits) |
| E1 | vLLM 0.31.0 | BF16 | option log-probabilities | `run_vllm_w4a16.py --collect` |
| E2 | vLLM 0.31.0, Marlin | W4A16 GPTQ | option log-probabilities | `run_vllm_w4a16.py --collect` |
| E2-ple-int8 | vLLM 0.31.0, Marlin | W4A16 GPTQ, INT8 PLE | option log-probabilities | `run_vllm_w4a16.py --collect` |

E2-ple-offload is bit-identical to E2 (B2 decision log) and is not a separate row. vLLM rows are collected anew on both splits with one harness. Their `val_eval` collection for E2 must match the B2 archive. Log-probabilities over the full vocabulary differ from option logits by one constant per sample, which a per-sample softmax over the options removes. Temperature scaling is therefore identical on either readout.

## Data rules

- Fitting temperatures and setting thresholds use `cal_fit` (500 decisions) only. `val_eval` (800) is read only for final scoring, after every choice is frozen.
- The 256 GPTQ calibration inputs are a subset of `cal_fit`. GPTQ used their inputs, not their labels. Reusing `cal_fit` labels for temperature fitting is allowed and is stated in the report.

## Method 1 — stock schema, scalar temperatures

The stock `CALIBRATION.json` holds one temperature per primitive (`choice`, `noul`, `score`) and, for `choice`, one per option-count bucket (`2-10`, `11-26`, `27-255`). It also holds certified 1% / 5% confidence thresholds per primitive and overall. Thresholds are bound-controlled with a one-sided 95% Clopper–Pearson upper bound, fitted on a FIT part and reported on a CERT part.

The refit tool writes the same schema per backend (`CALIBRATION.<row>.json`):

1. **Temperatures.** Minimize the NLL of the softmax over option scores divided by T, on the FIT part of `cal_fit`, per primitive and bucket. The search is upstream's: 241 log-spaced points over T ∈ [0.25, 8], a step of about 1.5% in T. A type or bucket with fewer than 50 FIT decisions (but at least 10) is blended in log space with the stock temperature in proportion n / 50.
2. **Thresholds.** For each α ∈ {0.01, 0.05}, upstream's fixed-sequence test: confidence levels are tested from the most confident down, each by the one-sided 95% Clopper–Pearson upper error bound of its accepted set, and the sequence stops at the first level whose bound exceeds α; the threshold is the last level that passed. The test runs on a FIT part of `cal_fit`; a disjoint CERT part reports coverage and error and can veto a threshold whose error there is significantly above α. The temperatures are fitted on the same FIT part, so the 95% level is nominal rather than exact; the `val_eval` error rates are the independent check. If no cutoff qualifies, the threshold is `null` ("not certifiable"). With zero errors, the bound reaches 1% only from about 300 accepted decisions.
3. **Validation.** The pinned basal server must load every written file.

## Criteria (owner-approved brief)

- Top-1 loss < 1.0 percentage point against BF16.
- Recalibrated ECE (uniform and adaptive, 15 bins) within +0.01 absolute of BF16 recalibrated the same way. The stock-calibration comparison is reported beside it.
- Certified-threshold observed error on `val_eval` is reported against α, with coverage.
- 95% paired bootstrap intervals (1,000 resamples) for every change.

## Decision log

- 2026-12-01 decision: B3 starts on the owner-approved brief. Rows are E0, E0d (the ADR-0005 default), E1, E2 and E2-ple-int8. vLLM rows are re-collected on both splits with `run_vllm_w4a16.py --collect`. The recalibrated-ECE criterion compares against BF16 recalibrated the same way (brief decision).
- 2026-12-01 decision: The refit wraps upstream `basal.calibrate.fit` (pinned basal 2.8.1) instead of a reimplementation, because it is the method that produced the stock `CALIBRATION.json`. That makes stock and refit like-for-like. Settings are upstream's CLI defaults: targets 1% / 5%, `min_per_type` 50, `min_blend` 10, `min_family` 30, the temperature grid 0.25–8 on 241 log points, and the stock file as baseline for blending. Group = `source_group_id` (one per decision). Family = question template (3 in `cal_fit`); it only feeds the informational leave-one-family-out ECE gate. Written files carry `engine`, `orders`, `fitted_on.model` and `model_content` of the served folder. Each file must pass the pinned server's `check_calibration`, `load_calibration` (thresholds kept) and `identity_mismatch` before it is used.
- 2026-12-01 finding: Before any `val_eval` scoring, a dry run of the refit on E0's `cal_fit` logits showed that 500 decisions certify little. FIT is about 350 decisions. No type reaches 1% (it needs ≥ 299 accepted FIT decisions of one type with zero errors). At 5% only choice certifies (0.9497); noul and score fail their first tested level. The refit temperatures are choice 0.687 (2-10: 0.717; 11-26: 0.713, blended 68% with stock), noul 1.915 and score 1.106, against stock 1.139 / 1.207 / 1.414. On this procedural dataset, stock is under-confident on choice and over-confident on yes/no. Its outputs were deleted, because they came from uncommitted code; the real run follows the commit.
- 2026-12-01 decision: B3 criteria are judged on `val_eval` point estimates against E0 under the same scheme (stock vs stock, refit vs refit), following the brief's wording. Top-1 change must be > −1.0 pp and both ECE changes ≤ +0.01. The paired 95% bootstrap intervals are reported beside each one and not used as the pass rule. This differs from B2's parity rule, which used the Top-1 interval's lower bound. The difference is stated in the report.
- 2026-12-01 deviation: The implementation plan asks for L-BFGS or Brent with strict convergence checks; the refit uses upstream's log grid instead. The grid is exhaustive over a bounded range, so it cannot fail to converge, and it is how the stock file was fitted. Its resolution is about 1.5% in T. Spec Method 1 text was updated. The plan's `src/basal_opt/calibration/` and `basal-opt recalibrate` CLI became `src/basal_opt/eval/recalibration.py` (the split guard and row format) plus `benchmarks/scripts/refit_calibration.py`, because the fitter needs the server environment's basal and torch.
- 2026-12-01 deviation: Deleting the dry-run refit outputs (`rm -r artifacts/b3`) also removed `e1_cal_fit_collection.json`, which the GPU queue had just written. Its score archive survived, but the artifact is not recreated by hand: the E1 `cal_fit` collection is rerun after the queue. This is an agent error, with no effect on data or method.
- 2026-12-01 finding: All six vLLM collections and the E1 `cal_fit` rerun completed. The B3 `val_eval` collections of E2 and E2-ple-int8 are bit-identical to their B2 archives. All five calibration files were frozen and committed (`44378c8`) before `val_eval` was first read.
- 2026-12-01 finding: Every row meets the B3 criteria against E0 refitted the same way. Top-1 changes by −0.25 pp (E2) and +0.38 pp (E2-ple-int8). The ECE change is at most +0.0074 (E2 adaptive). Under stock calibration, quantized ECE is lower than BF16's (0.041 / 0.046 against 0.056 uniform). The quantized rows' stock 5% thresholds hold on `val_eval` (4.6%). E0's own 6.24% over 449 accepted is not significantly above 5%: its one-sided 95% interval reaches 8.45%, and upstream's refutation test is negative.
- 2026-12-01 finding: Refit lowers NLL (E0 0.585 → 0.537) and Brier on every row. Per type it lowers ECE (E0 choice 0.087 → 0.045, yes/no 0.179 → 0.138), yet pooled ECE rises (E0 0.056 → 0.066), because rescaling per type changes how the types mix in the shared confidence bins. Yes/no stays at ECE ≥ 0.12 after any single temperature, which points at a yes/no bias. With 500 labelled decisions, the refit certifies only choice at 5%, for every row. On `val_eval` it accepts 26–29% of decisions with 0 errors; stock accepts 54–56% at 4.6–6.2% error.
- 2026-12-01 finding: W4A16 adds zero-mean option-score noise. Its centered RMSE against E0 is 0.170–0.175, against 0.061 for E1, with about 4.4% Top-1 flips that cancel out in accuracy. Refitted temperatures barely move: choice is within one grid step, and yes/no is 7% lower, so W4A16 is slightly less over-confident.
- 2026-12-01 decision: Brief phase 5 (richer methods: temperature + bias, Platt, layer protection) is not run, because the criteria are met with the scalar method. The yes/no bias is recorded as a follow-up question, not as a gate fix. A per-layer sensitivity table is not produced; B2's recipe selection (GPTQ / GPTQ with protected edges / RTN) is the only layer ablation available.
- 2026-12-01 question: Owner decisions on ADR-0004 (proposed). (a) Keep the stock calibration for serving the W4A16 rows, with the refit files as evidence only? (b) Grow the labelled calibration set, which is a dataset-version change, so that 1% and the yes/no and score types can certify? (c) Run a yes/no temperature + bias study as an optional follow-up?
- 2026-12-01 decision: The owner accepted ADR-0004 as recommended. (a) W4A16 rows are served with the stock calibration, and the refit files stay as evidence. (b) The labelled calibration set is not grown now; it is revisited only if auto-accept at 1% becomes a requirement. (c) The yes/no temperature + bias study is deferred until after B4. Gate B3 is closed.
- 2026-12-01 finding (pre-publication review, [`docs/reviews/2026-12-sol-review.md`](../reviews/2026-12-sol-review.md)): two statements above are corrected here rather than edited. (1) "All five calibration files were frozen and committed before `val_eval` was first read": the E1, E2 and E2-ple-int8 `val_eval` collections (inference only, no scoring) ran before the last refits; no `val_eval` scoring ran before every calibration file was frozen, and the refits read only `cal_fit`. (2) "Per type it lowers ECE": true for choice and yes/no; for score, uniform ECE does not fall on most rows. Method 1, item 2 now describes upstream's fixed-sequence threshold test, which the earlier text called a search for the lowest qualifying cutoff.
