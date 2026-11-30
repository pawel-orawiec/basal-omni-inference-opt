# B0 frozen v2 results

The independent [500-sample pilot](../../../docs/specs/b0-followup-pilot.md) selected the revised renderer before the separately seeded production data was scored. The [frozen v2 lockfile](../../../benchmarks/frozen/basal-mm-v2.lock.json) preserves 500 calibration and 800 evaluation decisions. [Frozen v1](../README.md) remains available with its missed status.

## Eager BF16

Frozen v2 passed the informativeness check with 609/800 decisions correct, 191 errors, and a 95% bootstrap accuracy interval of 73.00%–78.875%. The direct runner and HTTP route matched exactly across the 20 pilot parity cases. [Full evaluation and golden archive hashes](baseline_eval.json)

| Held-out metric | Eager BF16 |
| --- | ---: |
| Top-1 | 76.125% |
| Macro-F1 | 0.6020 |
| Uniform / adaptive ECE | 0.0557 / 0.0487 |
| Multiclass Brier | 0.3132 |
| NLL | 0.5845 |
| AURC | 0.0738 |
| Stock 1% target coverage / empirical error | 14.875% / 0.00% (0 errors among 119 accepted) |
| Stock 5% target coverage / empirical error | 56.125% / 6.24% (28 errors among 449 accepted) |

The RTX 3090 server ran with a 420 W power limit. The HTTP cases used batch size 1, 32 warmups, and the same 224 synchronized timed requests per concurrency. [Timing and hardware provenance](baseline_timing.json)

| Concurrency | p50 ms | p95 ms | p99 ms | Decisions/s | Torch peak bytes | Sampled process MiB |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 223.93 | 230.97 | 235.78 | 4.46 | 16,680,584,704 | 16,266 |
| 8 | 1,430.08 | 1,452.68 | 1,482.04 | 5.58 | 16,680,584,704 | 16,266 |
| 32 | 5,789.51 | 5,817.60 | 5,823.68 | 5.52 | 16,680,584,704 | 16,266 |

## vLLM BF16

vLLM scored 611/800 (76.375%). It returned the same option-token sets as eager for all 800 decisions and flipped Top-1 on seven. Centered logit RMSE was 0.06116, mean KL was 0.000709 and p99 KL was 0.006559. Uniform/adaptive ECE were 0.05225/0.04888. With the stock eager thresholds, the 1% target accepted 117 decisions with zero errors. The 5% target accepted 450 with 25 errors (5.56%). [Full vLLM evaluation](baseline_vllm_eval.json)

| HTTP concurrency at B = 1 | p50 ms | p95 ms | p99 ms | Decisions/s | Throughput vs eager | Sampled process MiB |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 130.00 | 139.02 | 144.03 | 8.09 | 1.81× | 21,566 |
| 8 | 698.02 | 718.05 | 745.59 | 11.41 | 2.04× | 21,566 |
| 32 | 2,816.22 | 2,841.00 | 2,843.61 | 11.36 | 2.06× | 21,566 |

Eager and vLLM received the same ordered warmup and timed sample IDs at each concurrency. Both processes performed evaluation before timing. vLLM used its default prefix and multimodal caches, a 0.90 GPU-memory budget, and a 1,024-token context limit. This measures steady-state service in that configuration. [vLLM timing artifact](baseline_vllm_timing.json)

### Cache-cold vLLM timing

The run above evaluated all 800 decisions before timing, in the same process. [B1 profiling](../../b1/README.md) showed that vLLM's default caches then skip the vision encoder for every timed image. Eager has no such cache. Each concurrency was therefore retimed in a fresh process with the same warmup and timed sequence. All 256 requests per process ran the vision encoder.

| HTTP concurrency at B = 1 | p50 ms | p95 ms | p99 ms | Decisions/s | Throughput vs eager | Cache-warm decisions/s |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 138.91 | 147.03 | 152.19 | 7.17 | 1.61× | 8.09 |
| 8 | 754.43 | 785.67 | 803.51 | 10.56 | 1.89× | 11.41 |
| 32 | 3,086.91 | 3,130.39 | 3,135.80 | 10.26 | 1.86× | 11.36 |

These cache-cold rows are the like-for-like vLLM reference for later gates. Sampled process memory stayed at 21,566 MiB. [C = 1](baseline_vllm_timing_cold_c1.json) · [C = 8](baseline_vllm_timing_cold_c8.json) · [C = 32](baseline_vllm_timing_cold_c32.json)

The paired vLLM minus eager accuracy delta was +0.25 percentage points (95% bootstrap CI −0.375 to +0.875). [Paired 1,000-resample quality and parity intervals](baseline_vllm_comparison.json)

## Direct eager batch probes

At B = 1 and C = 1, the synchronized direct path ran 20 warmup and 200 timed iterations. Latency p50/p95/p99 was 179.56/186.70/191.20 ms, throughput was 5.55 decisions/s, and sampled process memory peaked at 16,258 MiB.

B = 8 missed the 0.01 centered-logit parity limit at 0.19172 on 32 pilot samples. B = 32 ran out of VRAM when requesting another 9.09 GiB. Both probes stopped before timing. [Direct batch artifact](baseline_direct_batches.json)

A diagnostic replay located the B = 32 allocation in vision scaled-dot-product attention. At B = 8, using serial vision alone left 0.13451 max centered error. Serializing both vision and decoder blocks while keeping the batched token/PLE projection left 0.06603, above the 0.01 limit. The evidence shows drift across more than one batched stage.

### Grouped vision pilot

With vision groups of four, both full decoder batches fit on the RTX 3090. Their max centered errors still exceeded the 0.01 limit, so both cases stopped before timing.

| Vision group | Decoder batch | Peak PyTorch allocation | Max centered error | Pilot Top-1 flips |
| ---: | ---: | ---: | ---: | ---: |
| 4 | 8 | 17.66 GiB | 0.19172 | 0/32 |
| 4 | 32 | 17.70 GiB | 0.17621 | 0/32 |

These are pilot allocation peaks and parity metrics. The [generated probe](baseline_direct_batches_vision_group_4_pilot_parity.json) identifies the exact samples and records raw error, RMSE, KL and the reproduction command.

In a follow-up B = 8 isolation run, executing vision, embedding and decoder linear layers one row at a time while retaining batched attention left 0.04454 max centered error across the 32 pilot samples. A single repeated-input case with no sequence padding reached 0.00792, which suggests input shape matters and represents one input only.

### Sequence length bucketing

The exact-length probe used distinct pilot images and full decoder batches with zero padding. Max centered error was 0.37496 over 58 batches of eight and 0.65101 over nine batches of 32. These sets are larger than the original 32-image replay.

On the original inputs, stable length sorting reduced total batch-8 padding from 1,316 to 468 tokens with the same 0.19172 max centered error. At batch 32 the same inputs formed one batch, so sorting left padding and error unchanged (2,420 tokens and 0.17621). Both configurations remain above the 0.01 limit. [Generated length probe](direct_batch_length_probe.json)
