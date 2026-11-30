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

## Direct batches of 8 and 32 on E0v

B0 left direct batching open. B = 8 missed the old 0.01 parity limit, and B = 32 ran out of memory in the FP32 vision attention. On E0v, all 800 `val_eval` decisions ran through the B0 batched direct forward in frozen order, in consecutive batches. Each batch size was judged by the B2 rule against the B0 B = 1 golden logits, and both passed.

| Batch | Centered RMSE | Mean / p99 KL | Top-1 flips | Top-1 | Adaptive ECE | Top-1 change CI lower bound | Diagnostic max centered |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 8 | 0.0392 | 4.51e-4 / 4.67e-3 | 5/800 | 76.375% | 0.0451 | −0.25 pp | 0.379 |
| 32 | 0.0397 | 4.65e-4 / 6.39e-3 | 7/800 | 76.500% | 0.0467 | −0.25 pp | 0.357 |

Against E0v at B = 1, batching alone gives centered RMSE 0.0420 (B = 8) and 0.0423 (B = 32), with 8 and 6 flips. That is the same size as the attention kernel change. The two rounding perturbations do not add up: both batch sizes sit at the same distance from E0. [B = 8 comparison](e0v_b8_comparison.json) · [B = 32 comparison](e0v_b32_comparison.json) · [Batching-only diagnostics](e0v_b8_vs_e0v_b1.json), [B = 32](e0v_b32_vs_e0v_b1.json)

Timing used 20 warmup and 200 timed synchronized batches over the B0 shuffled request sequence, in the direct (non-HTTP) path at C = 1.

| Batch | p50 / p95 / p99 ms per batch | Decisions/s | vs E0v B = 1 | vs E0 direct B = 1 (5.55/s) | Peak PyTorch allocation | Sampled process MiB |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 104.49 / 111.74 / 116.51 | 9.48 | 1.00× | 1.71× | 15,988,617,728 | 15,608 |
| 8 | 727.99 / 767.32 / 783.93 | 11.16 | 1.18× | 2.01× | 16,569,086,976 | 17,018 |
| 32 | 2,884.45 / 2,953.89 / 2,963.13 | 11.09 | 1.17× | 2.00× | 18,548,900,352 | 21,766 |

Batching adds about 18% throughput over B = 1. It saturates by B = 8, which fits a decoder whose large GEMMs already run at the tensor ceiling at B = 1. These are direct-path numbers. The HTTP server still handles one request at a time, so they are not E0 server throughput. [Batch timing](e0v_direct_batches.json)

## Fused Triton image prep

The kernel (`src/basal_opt/kernels/gemma4_image_prep.py`) reproduces the pinned processor: antialiased bicubic resize to the aspect-preserving 16-pixel grid, rescale by 1/255, patch layout, padding to 2,520 patches, and position IDs. PyTorch resizes `uint8` images in two passes with int16 fixed-point weights and rounds to `uint8` between them. The port uses the same weights and the same intermediate, so it is exact. It has two kernels: a horizontal pass, then a vertical pass fused with rescale, patch layout, padding, cast and position IDs.

### Parity

On all 800 `val_eval` images, in batches of 8, the kernel's output equals the processor's bit for bit:

- the float32 output against the processor's float32 `pixel_values`;
- the BF16 output against the server's BF16 cast of them, which is what the model receives.

The maximum absolute error is 0.0 for both, against a limit of 1e-3. Shapes, position IDs and soft-token counts are identical. BF16 against float32 differs by up to 1.95e-3. That is BF16 spacing in the served input, not kernel error. [Parity and timing](image_prep.json)

Served end to end on top of E0v (row E0v+prep), the 800 `val_eval` option logits are bit-identical to E0v: RMSE 0, KL 0, no flips. So the row passes the B2 rule against the B0 golden logits with exactly E0v's numbers. [Against B0](e0v_prep_comparison.json) · [Against E0v](e0v_prep_vs_e0v.json)

### Batch prep timing

Both paths start from the same encoded bytes in memory. They decode serially with the server's decoder, then produce the BF16 model input on the GPU. The reference path runs the processor and the server's `.to(cuda, bfloat16)` upload and cast. The fused path makes one pinned `uint8` upload, then runs the two kernels. Timing used 20 warmup and 200 timed synchronized batches over the B0 shuffled sequence, with 8 CPU threads for PyTorch.

| Batch | Path | Decode p50 ms | Full p50 / p95 / p99 ms | Full speedup (p50 / throughput) | Prep-only p50 ms | Prep-only speedup |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 8 | reference | 15.82 | 62.76 / 78.69 / 91.68 | | 50.16 | |
| 8 | fused | 15.82 | 20.23 / 32.70 / 42.04 | **3.10× / 3.02×** | 2.87 | 17.5× |
| 32 | reference | 70.12 | 289.05 / 321.64 / 351.57 | | 180.52 | |
| 32 | fused | 70.12 | 106.37 / 127.72 / 156.08 | 2.72× / 2.73× | 14.07 | 12.8× |

The B = 8 target of ≥ 3.0× on the full path (decode, prep and upload) is met. B = 32 is reported at 2.72×. CPU decode is identical in both paths and is now most of the fused time.

### GPU memory traffic

The served reference launches no GPU kernels. For a CPU float32 tensor, `.to("cuda", bfloat16)` converts on the CPU and uploads BF16, so its only VRAM traffic is that upload. The figures below are for one batch of the first 8 `val_eval` images. Kernel DRAM bytes come from `ncu` with caches flushed before each kernel, and copy bytes from `nsys`. Traffic counts kernel DRAM reads and writes, plus host-to-device bytes, plus twice the device-to-device bytes.

| Path | Kernels | Kernel time µs | Kernel DRAM MB | Host-to-device MB | Device-to-device MB | Traffic MB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| served reference | 0 | 0 | 0 | 31.29 | 0 | 31.29 |
| fused Triton | 2 | 263 | 55.6 | 8.38 | 0 | 63.96 |
| unfused PyTorch GPU ops (diagnostic) | 130 | 1,973 | 911.5 | 8.08 | 57.8 | 1,034.8 |

- **Gate criterion missed.** Against the served reference, "lower DRAM traffic in `ncu`" is missed: 63.96 MB against 31.29 MB. Any GPU-side prep must upload and read the `uint8` input and write the 31 MB BF16 output, so it cannot move fewer VRAM bytes than a path that works on the CPU.
- **PCIe traffic.** The fused path cuts the upload 3.73×.
- **Unfused diagnostic.** It moves 16.2× less traffic than the same contract run as unfused GPU ops, which is the saving fusion is meant to show.

Whether the criterion should compare against the unfused GPU path is an open owner decision. [Traffic](image_prep_ncu.json)

### End to end over HTTP (E0v+prep)

| Concurrency | E0v p50 / p95 / p99 ms | E0v+prep p50 / p95 / p99 ms | p50 change | E0v decisions/s | E0v+prep decisions/s | vs E0 | vs E1 cache-cold |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 147.95 / 155.06 / 160.83 | 143.94 / 150.94 / 155.10 | −4.01 ms (−2.7%) | 6.73 | 6.92 | 1.55× | 97% |
| 8 | 826.03 / 840.87 / 877.17 | 796.08 / 813.86 / 847.40 | −29.95 ms (−3.6%) | 9.66 | 10.01 | 1.79× | 95% |
| 32 | 3,363.79 / 3,393.23 / 3,398.58 | 3,252.68 / 3,284.28 / 3,286.85 | −111.11 ms (−3.3%) | 9.48 | 9.80 | 1.78× | 96% |

ADR-0002 predicted at most about 4% (≤ 6.5 ms) end to end. The measured gain is 2.7–3.6%, which confirms the prediction. Peak PyTorch allocation is 16,001,208,320 bytes, 4.3 MB above E0v, for the staging and intermediate buffers. Sampled process memory is unchanged at 15,616 MiB. [Timing](e0v_prep_timing.json)

## Reproduce

```bash
/path/to/server/python benchmarks/scripts/run_bf16.py --dataset v2 \
  --model /path/to/verified/snapshot --vision-attention efficient_bf16
/path/to/server/python benchmarks/scripts/compare_b2.py artifacts/b2/e0v_eval.json \
  artifacts/b2/e0v_comparison.json --model /path/to/verified/snapshot
/path/to/server/python benchmarks/scripts/run_b2_batches.py --model /path/to/verified/snapshot
for b in 8 32; do
  /path/to/server/python benchmarks/scripts/compare_b2.py "artifacts/b2/e0v_b${b}_eval.json" \
    "artifacts/b2/e0v_b${b}_vs_e0v_b1.json" --model /path/to/verified/snapshot \
    --reference artifacts/b2/e0v_eval.json
done
/path/to/server/python benchmarks/scripts/run_b2_image_prep.py --model /path/to/verified/snapshot
profiling/rtx3090_ncu_image_prep.sh /path/to/server/python /path/to/verified/snapshot
/path/to/server/python profiling/parsers/image_prep_ncu.py build/b2 artifacts/b2/image_prep_ncu.json
/path/to/server/python benchmarks/scripts/run_bf16.py --dataset v2 \
  --model /path/to/verified/snapshot --vision-attention efficient_bf16 --image-prep triton
/path/to/server/python benchmarks/scripts/compare_b2.py artifacts/b2/e0v_prep_eval.json \
  artifacts/b2/e0v_prep_comparison.json --model /path/to/verified/snapshot
/path/to/server/python benchmarks/scripts/compare_b2.py artifacts/b2/e0v_prep_eval.json \
  artifacts/b2/e0v_prep_vs_e0v.json --model /path/to/verified/snapshot \
  --reference artifacts/b2/e0v_eval.json
BASAL_MODEL=/path/to/verified/snapshot /path/to/server/python -m pytest -m gpu \
  tests/test_triton_prep_parity.py
```
