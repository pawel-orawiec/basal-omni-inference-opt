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

1. **Temperatures.** Minimize the NLL of the softmax over option scores divided by T, on `cal_fit`, per primitive and bucket. Use a bounded 1-D search over log T with a strict convergence check. A bucket with too few samples falls back to its primitive's temperature; the minimum count is logged when chosen.
2. **Thresholds.** For each α ∈ {0.01, 0.05}, choose the lowest confidence cutoff whose accepted set's one-sided 95% Clopper–Pearson upper error bound is ≤ α. Choose it on a FIT part of `cal_fit`, and report coverage and error on a disjoint CERT part. If no cutoff qualifies, the threshold is `null` ("not certifiable"). With zero errors, the bound reaches 1% only from about 300 accepted decisions.
3. **Validation.** The pinned basal server must load every written file.

## Criteria (owner-approved brief)

- Top-1 loss < 1.0 percentage point against BF16.
- Recalibrated ECE (uniform and adaptive, 15 bins) within +0.01 absolute of BF16 recalibrated the same way. The stock-calibration comparison is reported beside it.
- Certified-threshold observed error on `val_eval` is reported against α, with coverage.
- 95% paired bootstrap intervals (1,000 resamples) for every change.

## Decision log

- 2026-12-01 decision: B3 starts on the owner-approved brief. Rows are E0, E0d (the ADR-0005 default), E1, E2 and E2-ple-int8. vLLM rows are re-collected on both splits with `run_vllm_w4a16.py --collect`. The recalibrated-ECE criterion compares against BF16 recalibrated the same way (brief decision).
