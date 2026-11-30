# B0 reference results

**Frozen `basal-mm-v1` eligibility missed.** The eager BF16 reference scored 63.50% on the 800 held-out decisions (508 correct, 292 errors), below the 70% floor. The bootstrap resamples complete decisions, and the Top-1 95% interval was 60.13%–66.50%. The independent 100-item pilot scored 71%. The v1 split and all acceptance thresholds remain frozen.

The pinned direct and HTTP paths matched exactly on 20 separate pilot decisions: processor tensor bytes, option-code token IDs, centered logits and calibrated probabilities. [Evaluation JSON](baseline_eval.json) gives the full metrics and the hashes of both local golden-logit archives.

| Held-out metric | Eager BF16 |
| --- | ---: |
| Top-1 | 63.50% |
| Macro-F1 | 0.4366 |
| Uniform / adaptive ECE | 0.0570 / 0.0655 |
| Multiclass Brier | 0.4635 |
| NLL | 0.9521 |
| AURC | 0.1579 |
| Stock 1% target coverage / empirical error | 0.00% / undefined |
| Stock 5% target coverage / empirical error | 30.75% / 7.72% (19 errors among 246 accepted) |

## Eager timing on RTX 3090

BF16 with one option order and default image detail, driver 580.178.04 and PyTorch 2.11.0+cu128. HTTP batches contain one decision. Each concurrency uses the same sequence with 32 warmups followed by 224 timed requests. The server synchronizes on both sides of backend execution. The direct B = 1 case uses 20 warmups and 200 timed iterations with a synchronized boundary after each iteration.

| Path | Concurrency | Batch size | p50 ms | p95 ms | p99 ms | Decisions/s | Torch peak bytes | Sampled process MiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| HTTP eager | 1 | 1 | 224.01 | 234.67 | 243.84 | 4.45 | 16,680,584,704 | 16,266 |
| HTTP eager | 8 | 1 | 1,433.51 | 1,473.87 | 1,482.96 | 5.57 | 16,680,584,704 | 16,266 |
| HTTP eager | 32 | 1 | 5,820.22 | 5,838.11 | 5,844.15 | 5.50 | 16,680,584,704 | 16,266 |
| Direct eager | 1 | 1 | 180.53 | 187.49 | 191.88 | 5.52 | 16,671,409,664 | 16,258 |

B = 8 reached 0.13085 max centered logit error in the 32-sample parity probe against a 0.01 limit. B = 32 exhausted VRAM during the batched forward. The harness stopped before timing either configuration. [HTTP evidence](baseline_timing.json) · [Direct batch evidence](baseline_direct_batches.json) · [Model tensor inventory](model_inventory.json)

A separately generated [500-sample follow-up pilot](../../docs/specs/b0-followup-pilot.md) tests whether a new benchmark revision can clear the same eligibility band without reusing v1 production data.

## vLLM BF16

On the same frozen workload, vLLM scored 63.875% versus eager's 63.50%. The paired accuracy delta was +0.375 percentage points (95% bootstrap CI −0.625 to +1.375). The option-code sets matched on all 800 decisions, with 30 Top-1 flips, mean KL 0.001239, p99 KL 0.012277, and 0.06575 centered logit RMSE. [Evaluation](baseline_vllm_eval.json) · [Paired comparison](baseline_vllm_comparison.json)

| HTTP concurrency at B = 1 | p50 ms | p95 ms | p99 ms | Decisions/s | Sampled process MiB |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 139.94 | 147.98 | 154.05 | 7.13 | 21,566 |
| 8 | 701.00 | 723.78 | 743.65 | 11.36 | 21,566 |
| 32 | 2,842.78 | 2,871.40 | 2,879.36 | 11.27 | 21,566 |

The 32-warmup and 224-request sequences were identical to eager for each concurrency. Worker-local PyTorch accounting and sampled process memory are recorded in [vLLM timing evidence](baseline_vllm_timing.json).
