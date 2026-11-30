# B2 server optimization on the RTX 3090

All rows use the pinned BF16 checkpoint and the frozen v2 benchmark on `rtx3090_server`, with one image and one decision per request. Timings use 32 warmups and 224 synchronized timed requests per concurrency, in the B0 request sequence. Quality covers all 800 `val_eval` decisions. The plan and its predictions are in [ADR-0002](../../docs/adr/0002-server-optimization-plan.md); the rows and the parity rule are in the [B2 spec](../../docs/specs/b2-server-optimization.md).

## E0v: vision attention on the memory-efficient BF16 kernel

E0v changes one thing in the pinned eager server: inside the vision tower, scaled-dot-product attention is restricted to the memory-efficient kernel in BF16, instead of the FP32 math fallback. The decoder keeps the upstream kernel restriction. Evaluation and timing code are the same as E0.

### Quality and parity

| `val_eval` metric | E0 eager BF16 | E0v | E0v − E0 (paired 95% CI) |
| --- | ---: | ---: | ---: |
| Top-1 | 76.125% | 76.000% | −0.125 pp (−0.750 to +0.375) |
| Macro-F1 | 0.6020 | 0.6012 | −0.0008 (−0.0072 to +0.0064) |
| Uniform / adaptive ECE | 0.0557 / 0.0487 | 0.0572 / 0.0515 | +0.0015 / +0.0028 (CIs include zero) |
| Multiclass Brier | 0.3132 | 0.3152 | +0.0020 (+0.0008 to +0.0035) |
| NLL | 0.5845 | 0.5869 | +0.0024 (+0.0007 to +0.0044) |
| Stock 1% target coverage / empirical error | 14.875% / 0.00% | 15.000% / 0.00% | +0.125 pp / 0 |
| Stock 5% target coverage / empirical error | 56.125% / 6.24% | 56.125% / 6.01% | 0 / −0.22 pp |

Against the B0 golden logits, centered-logit RMSE was 0.0402, mean KL 4.17e-4 and p99 KL 4.94e-3, with 5 of 800 Top-1 flips. The approved B2 parity rule passed on every check. The B0 0.01 max centered limit, now a diagnostic, reads 0.558. Brier and NLL rose slightly, and their intervals exclude zero. The direct and HTTP paths matched exactly on the 20 pilot parity cases. [Evaluation](e0v_eval.json) · [Comparison and rule](e0v_comparison.json)

### HTTP timing

| Concurrency | E0 p50 / p95 / p99 ms | E0v p50 / p95 / p99 ms | E0 decisions/s | E0v decisions/s | E0v vs E0 | E1 cache-cold decisions/s |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 223.93 / 230.97 / 235.78 | 147.95 / 155.06 / 160.83 | 4.46 | 6.73 | 1.51× | 7.17 |
| 8 | 1,430.08 / 1,452.68 / 1,482.04 | 826.03 / 840.87 / 877.17 | 5.58 | 9.66 | 1.73× | 10.56 |
| 32 | 5,789.51 / 5,817.60 / 5,823.68 | 3,363.79 / 3,393.23 / 3,398.58 | 5.52 | 9.48 | 1.72× | 10.26 |

Peak PyTorch allocation fell from 16,680,584,704 to 15,996,885,504 bytes (−684 MB, −4.1%). Sampled process memory fell from 16,266 to 15,616 MiB. Eager E0v reaches 91–94% of cache-cold vLLM BF16 throughput. vLLM reserves memory up to its 0.90 budget, so its 21,566 MiB process figure is not a like-for-like memory comparison. [Timing](e0v_timing.json)

ADR-0002 predicted an HTTP C = 1 p50 of about 150 ms and up to about 0.67 GB less peak allocation. Both are confirmed. The direct-path probe measured 104 ms for the same change, so about 44 ms per request still sits in HTTP request handling outside the backend.

## Reproduce

```bash
/path/to/server/python benchmarks/scripts/run_bf16.py --dataset v2 \
  --model /path/to/verified/snapshot --vision-attention efficient_bf16
/path/to/server/python benchmarks/scripts/compare_b2.py artifacts/b2/e0v_eval.json \
  artifacts/b2/e0v_comparison.json --model /path/to/verified/snapshot
```
