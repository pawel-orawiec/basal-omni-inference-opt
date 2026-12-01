# Gate B3 evidence — quantization vs. probability calibration

Plain summary of the generated files in this folder. The JSON files are the evidence; this page is not. Spec and decision log: [`docs/specs/b3-recalibration.md`](../../docs/specs/b3-recalibration.md). Platform: `rtx3090_server`. Option scores come from one request at a time (C = 1, B = 1).

## Verdict

- **Criteria met on every row.** Quantization changes neither accuracy nor calibration beyond the B3 limits.
  - Top-1 changes by −0.25 pp (E2) and +0.38 pp (E2-ple-int8) against E0 BF16. The limit is a loss under 1 pp.
  - Refitted ECE is within +0.0074 of BF16 refitted the same way. The limit is +0.01.
- **Quantization did not degrade stock calibration either.** Under the stock `CALIBRATION.json`, both W4A16 rows have a lower ECE than E0 (uniform 0.041 / 0.046 against 0.056). Their 5% certified threshold also holds on `val_eval`: 4.6% error, pooled over types. Per type it does not hold for yes/no, on any row including E0 (per-type tables below).
- **The 5% violation under stock calibration is BF16's own, not quantization's.** E0 has 6.24% error over 449 accepted decisions at the stock 5% threshold. That is not statistically above 5%: the one-sided 95% interval reaches 8.45%, and the lower bound does not exceed 5%. The stock thresholds were certified on upstream's data, not on this benchmark.
- **The refit with upstream's own fitter mainly shows how little 500 labelled decisions can certify.**
  - Only `choice` at 5% certifies, for every row. 1% needs at least 299 accepted FIT decisions of one type with zero errors, and FIT holds about 350 decisions in total.
  - On `val_eval` the refitted 5% thresholds accept 26–29% of decisions with 0 errors. Stock accepts 54–56%, at 4.6–6.2% error.
- **Refit lowers NLL and Brier on every row but raises pooled ECE.**
  - Per type it lowers ECE for `choice` (0.087 → 0.045 on E0) and `yes/no` (0.179 → 0.138).
  - Pooled ECE rises (0.056 → 0.066 on E0) because the per-type rescaling changes how the types' confidences mix in the shared bins.
  - `yes/no` stays poorly calibrated after any single temperature (ECE ≥ 0.12 on every row). That points at a yes/no bias a temperature cannot remove.
- **Top-1 caveat.** The criteria are judged on point estimates, as the brief words them. For E2, the paired 95% Top-1 interval reaches −1.62 pp, so B2's stricter rule (interval lower bound ≥ −1 pp) would not pass it on 800 decisions.

## `val_eval` quality (800 decisions)

Stock calibration (the snapshot's `CALIBRATION.json` for every row):

| Row | Top-1 | ECE uniform | ECE adaptive | Brier | NLL | 5% accepted | 5% error |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| E0 eager BF16 | 76.12% | 0.0557 | 0.0487 | 0.3132 | 0.5845 | 449 (56.1%) | 6.24% |
| E0d default (ADR-0005) | 76.12% | 0.0508 | 0.0384 | 0.3140 | 0.5858 | 446 (55.8%) | 5.83% |
| E1 vLLM BF16 | 76.38% | 0.0522 | 0.0489 | 0.3137 | 0.5859 | 450 (56.2%) | 5.56% |
| E2 vLLM W4A16 | 75.88% | 0.0406 | 0.0404 | 0.3152 | 0.5899 | 433 (54.1%) | 4.62% |
| E2-ple-int8 | 76.50% | 0.0460 | 0.0440 | 0.3154 | 0.5907 | 434 (54.2%) | 4.61% |
| Jetson W4A16 (B4) | 76.00% | 0.0393 | 0.0419 | 0.3127 | 0.5857 | 434 (54.2%) | 4.38% |

Refit calibration (each row's own `CALIBRATION.<row>.json`, fitted on `cal_fit` only):

| Row | Top-1 | ECE uniform | ECE adaptive | Brier | NLL | 5% accepted | 5% error |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| E0 eager BF16 | 76.12% | 0.0663 | 0.0692 | 0.3005 | 0.5373 | 213 (26.6%) | 0.00% |
| E0d default (ADR-0005) | 76.12% | 0.0733 | 0.0736 | 0.3011 | 0.5389 | 214 (26.8%) | 0.00% |
| E1 vLLM BF16 | 76.38% | 0.0689 | 0.0676 | 0.3017 | 0.5402 | 211 (26.4%) | 0.00% |
| E2 vLLM W4A16 | 75.88% | 0.0675 | 0.0765 | 0.3061 | 0.5490 | 228 (28.5%) | 0.00% |
| E2-ple-int8 | 76.50% | 0.0681 | 0.0708 | 0.3055 | 0.5493 | 220 (27.5%) | 0.00% |
| Jetson W4A16 (B4) | 76.00% | 0.0732 | 0.0714 | 0.3022 | 0.5423 | 222 (27.8%) | 0.00% |

The Jetson W4A16 row was added in Gate B4. Its option scores come from the physical Jetson Orin NX in 40W mode (TensorRT-Edge-LLM 0.10.0, the same GPTQ weights as E2, FP16 activations; `jetson_edge_verified`). It is scored with these same tools; its refit uses its own 500 `cal_fit` scores. Evidence: [`artifacts/b4/README.md`](../b4/README.md).

No row certifies anything at 1% under refit. Under stock, the 1% thresholds accept 115–119 decisions with 0 errors on every row.

## Paired differences against E0 (1,000 resamples, seed 42)

Each row is compared with E0 under the same scheme. Values are observed differences, with the 95% interval in brackets.

| Row | Scheme | ΔTop-1 (pp) | ΔECE uniform | ΔECE adaptive | ΔNLL |
| --- | --- | --- | --- | --- | --- |
| E0d | stock | +0.00 [−0.63, +0.75] | −0.0049 [−0.0174, +0.0110] | −0.0103 [−0.0217, +0.0103] | +0.0014 [−0.0011, +0.0040] |
| E1 | stock | +0.25 [−0.37, +0.88] | −0.0034 [−0.0179, +0.0152] | +0.0001 [−0.0166, +0.0201] | +0.0014 [−0.0013, +0.0041] |
| E2 | stock | −0.25 [−1.62, +1.00] | −0.0151 [−0.0298, +0.0171] | −0.0083 [−0.0268, +0.0168] | +0.0055 [−0.0024, +0.0134] |
| E2-ple-int8 | stock | +0.38 [−0.75, +1.62] | −0.0097 [−0.0244, +0.0186] | −0.0047 [−0.0231, +0.0212] | +0.0062 [−0.0019, +0.0140] |
| E0d | refit | +0.00 [−0.63, +0.75] | +0.0070 [−0.0096, +0.0146] | +0.0044 [−0.0088, +0.0142] | +0.0016 [−0.0012, +0.0046] |
| E1 | refit | +0.25 [−0.37, +0.88] | +0.0026 [−0.0112, +0.0113] | −0.0015 [−0.0094, +0.0180] | +0.0029 [−0.0000, +0.0061] |
| E2 | refit | −0.25 [−1.62, +1.00] | +0.0012 [−0.0161, +0.0160] | +0.0074 [−0.0137, +0.0195] | +0.0117 [+0.0031, +0.0208] |
| E2-ple-int8 | refit | +0.38 [−0.75, +1.62] | +0.0018 [−0.0177, +0.0163] | +0.0017 [−0.0202, +0.0155] | +0.0120 [+0.0031, +0.0207] |
| Jetson W4A16 (B4) | stock | −0.12 [−1.25, +1.00] | −0.0164 [−0.0309, +0.0125] | −0.0069 [−0.0272, +0.0169] | +0.0013 [−0.0062, +0.0092] |
| Jetson W4A16 (B4) | refit | −0.12 [−1.25, +1.00] | +0.0069 [−0.0106, +0.0223] | +0.0022 [−0.0132, +0.0194] | +0.0050 [−0.0030, +0.0132] |

The one interval that excludes zero is W4A16's NLL under refit: about +0.012, a small but real loss in probability quality. Every ECE interval spans zero.

## Per-type ECE (uniform, `val_eval`)

| Row | choice stock → refit | yes/no stock → refit | score stock → refit |
| --- | --- | --- | --- |
| E0 | 0.087 → 0.045 | 0.179 → 0.138 | 0.101 → 0.117 |
| E0d | 0.089 → 0.050 | 0.173 → 0.132 | 0.077 → 0.098 |
| E1 | 0.078 → 0.049 | 0.178 → 0.129 | 0.095 → 0.107 |
| E2 | 0.074 → 0.046 | 0.156 → 0.127 | 0.092 → 0.086 |
| E2-ple-int8 | 0.083 → 0.051 | 0.160 → 0.123 | 0.076 → 0.084 |

## How quantization moves the scores

The option scores were compared with E0 at temperature 1, after per-decision centering (`score_drift_vs_e0`; plot: `plots/score_drift.svg`):

| Row | Mean KL | p99 KL | Top-1 flips | Centered RMSE |
| --- | ---: | ---: | ---: | ---: |
| E0d | 0.00098 | 0.0140 | 1.00% | 0.045 |
| E1 | 0.00086 | 0.0088 | 0.88% | 0.061 |
| E2 | 0.00895 | 0.1314 | 4.50% | 0.170 |
| E2-ple-int8 | 0.00921 | 0.1190 | 4.25% | 0.175 |

W4A16 adds symmetric, roughly zero-mean noise to the option scores. Its centered RMSE is 2.8× the BF16 engine-to-engine spread (E1 against E0), and its mean KL is about 10×. It does not rescale the scores much: the refitted choice temperature is 0.687–0.697 against 0.687 for E0, within about one step of the fitter's 1.5% grid. The yes/no temperature is 7% lower (1.78–1.81 against 1.92), so W4A16 is slightly less over-confident on yes/no than BF16, which matches its lower stock ECE. Flipped decisions cancel out in accuracy.

## Files

- `calibration/CALIBRATION.<row>.json`: drop-in calibration files in the stock schema (format 2, one order; `engine` is `eager` or `vllm`). Each was loaded through the pinned server's `check_calibration`, `load_calibration` and `identity_mismatch` checks, with thresholds kept and its own served folder matched.
- `<row>_refit.json`: fit provenance and upstream's fit report: per-type T and its source, FIT/CERT counts, CERT ECE, informational leave-one-family-out ECE, and `val_eval_read: false`.
- `<row>_val_eval.json`: both schemes. Each holds overall, per-type and per-bucket quality, bootstrap intervals, paired differences against E0 and the B3 criteria (refit only). The file also records score drift against E0 and, for E2 rows, the reproduction check against the B2 archive.
- `<row>_<split>_collection.json`: provenance of the vLLM rows' option log-probabilities (archives under `build/b3/`, git-ignored, SHA-256 recorded).
- `plots/`: `reliability.svg` (E0 refit, E2 stock, E2 refit), `reliability_all.svg`, `risk_coverage.svg`, `score_drift.svg`.

Checks done along the way:

- The B3 E2 and E2-ple-int8 `val_eval` collections are bit-identical to their B2 archives.
- The eager rows reuse their B0 and B2 archives.

Not produced:

- A per-layer sensitivity table. The only layer ablation available is B2's recipe selection (`artifacts/b2/w4a16_calibration.json`: GPTQ, GPTQ with protected edges, RTN).
- Richer calibration methods (phase 5 of the brief, ADR-0004). Not needed for the criteria; a yes/no temperature + bias study is deferred until after B4 (ADR-0004, accepted).

## Reproduce

```bash
M=/path/to/verified/snapshot; Q=/path/to/quant/w4a16-gptq; B=artifacts/b2/w4a16_build_gptq.json
for s in cal_fit val_eval; do
  /path/to/vllm/python benchmarks/scripts/run_vllm_w4a16.py --model $M --row e1 --collect $s
  /path/to/vllm/python benchmarks/scripts/run_vllm_w4a16.py --model $M --checkpoint $Q --build $B --row e2 --collect $s
  /path/to/vllm/python benchmarks/scripts/run_vllm_w4a16.py --model $M --checkpoint $Q --build $B \
    --row e2-ple-int8 --ple int8 --collect $s
done
for r in e0 e0d e1 e2 e2-ple-int8; do
  /path/to/server/python benchmarks/scripts/refit_calibration.py --row $r --model $M
done
/path/to/server/python benchmarks/scripts/score_b3.py --model $M
/path/to/server/python benchmarks/scripts/plot_b3.py --model $M
```
