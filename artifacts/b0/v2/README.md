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
