# ADR 0002 — Server optimization plan for Gate B2

**Status:** Accepted by the owner on 2026-11-30, from B1 evidence. The predictions below are for Gate B2 to confirm or refute. They are not B2 results.

Everything here is from the pinned BF16 checkpoint on the RTX 3090 (`rtx3090_server`) with the frozen v2 benchmark: one image and one decision per request, a prompt of about 400 tokens, and 2,520 vision patch tokens per image. Sources: the [B1 evidence summary](../../artifacts/b1/README.md), the [B0 v2 baselines](../../artifacts/b0/v2/README.md) and the [B1 decision log](../specs/b1-http-profiling.md).

## Where eager request time goes

E0 (pinned eager BF16 over HTTP) has a p50 of 223.93 ms at C = 1. The direct in-process path has a p50 of 179.56 ms. The table divides the profiled host stage medians by the E0 HTTP p50. These are profiled ranges compared with a separate synchronized run, so the shares are approximate and do not sum exactly.

| Stage | Host median (ms) | Share of E0 HTTP p50 | Share of GPU kernel time |
| --- | ---: | ---: | ---: |
| S1–S3 image decode, processing and upload | 6.53 | 2.9% | 0.1% |
| S4 vision encoder | 117.87 | 52.6% | 68.8% |
| S5 image projection, token and PLE embedding | 0.77 | 0.3% | 0.5% |
| S6 decoder prefill | 68.44 | 30.6% | 30.5% |
| S7 option readout and temperature scaling | 0.23 | 0.1% | < 0.01% |
| HTTP path outside the backend (HTTP p50 − direct p50) | ≈ 44 | ≈ 20% | — |

The eager server runs one request at a time: C = 32 gives 5.52 decisions/s against 4.46 at C = 1, and every request costs the same 167 ms of GPU time. The [full-request kernel counters](../../artifacts/b1/eager-request-c1-ncu.json) show that 73.5% of vision kernel time is memory-bound. They also show that the large decoder GEMMs run at 95–101% of the 71 TFLOPS BF16 tensor peak with FP32 accumulation.

## Decision 1 — Run the vision attention on the memory-efficient BF16 kernel

The pinned eager backend disables the flash, memory-efficient and cuDNN SDPA kernels for every Gemma 4 model to work around an upstream PyTorch issue with expanded KV heads. The vision tower has 12 query and 12 KV heads, so it never produces that layout. It still falls back to the math kernel. That kernel upcasts BF16 to FP32 and writes a 12 × 2520 × 2520 FP32 score matrix in each of 16 layers. This chain (FP32 `sgemm`, mask add, `where`, `isneginf`, softmax, casts) is about 70% of vision kernel time. It moves about 57 GB of the vision stage's 73 GB of DRAM traffic per image.

B2 re-enables the memory-efficient kernel in BF16 for the vision tower only. The decoder keeps the upstream workaround. The [B1 probe](../../artifacts/b1/vision_sdpa_probe.json) measured this at B = 1 on 64 `cal_fit` inputs:

- Vision stage p50 falls from 116.50 to 41.85 ms (2.78×).
- Direct request p50 falls from 179.23 to 104.42 ms (1.72×).
- Extra vision allocation falls from 729 MB to 62 MB.

vLLM already runs this kernel (`fmha_cutlassF_bf16`) and spends 39.9 ms of vision GPU time per image.

Option logits move by up to 0.218 (centered max), with mean KL 4.0e-4. The [layer probe](../../artifacts/b1/vision_layer_sdpa_probe.json) puts the math kernel's and the memory-efficient kernel's errors against a float64 reference at the scale of BF16 rounding, on one layer. The drift is consistent with BF16 rounding amplified through the model rather than a kernel error. The change is therefore judged by Rule 2 parity and full Rule 3 `val_eval` quality, as for any other engine change. It is not judged against the 0.01 batch-parity limit; that limit is an open owner question in the [B0 spec](../specs/b0-baseline-and-eval.md).

This change is engine configuration, not quantization. B2 reports it as its own row (`E0v`: eager BF16 with memory-efficient vision attention) and applies it to every eager variant. That way the W4A16 gain is never mixed with it.

**Prediction:** E0v direct p50 ≈ 104 ms and HTTP C = 1 p50 ≈ 150 ms. Peak allocation falls by up to about 0.67 GB if the B0 peak lies in vision. The vision share of eager GPU time falls from 69% to about 43%.

## Decision 2 — No option-sliced `lm_head` work

The pinned eager readout already multiplies the final hidden state by the option-code rows only. The full 262,144-entry vocabulary head is never computed. Readout is below 0.01% of GPU time, so B2 drops the `lm_head` slicing item. The tied embedding (1.34 GB) stays in memory either way, because it is also the token embedding.

## Decision 3 — B2b keeps the required fused image-prep kernel, with a small end-to-end prediction

Hypothesis H1 (CPU preprocessing is a bottleneck) is refuted at this image size. S1–S3 take 6.53 ms, about 2.9% of E0 HTTP p50. Even after Decision 1 they would be about 4% of a 150 ms request. The fused Triton image-prep kernel remains required by the roadmap. Its gate targets are kernel-level (`max_abs_error ≤ 1e-3`, ≥ 3.0× batch prep speedup at B = 8, and lower DRAM traffic in `ncu`) and stay unchanged.

**Prediction:** the end-to-end request gain is at most about 4% (≤ 6.5 ms), less any PNG decode that stays on the CPU.

## Decision 4 — The optional second Triton kernel targets the vision non-GEMM chain, not vision attention

The roadmap allows a second kernel only if the data predicts at least a 1.25× stage speedup. With Decision 1 in place, the [vision kernel breakdown](../../artifacts/b1/vision_kernel_breakdown.json) splits 40.25 ms of vision kernel time per image as follows:

| Kernel group under memory-efficient BF16 attention | ms per image | Share |
| --- | ---: | ---: |
| Fused attention (`fmha_cutlassF_bf16`) | 7.29 | 18.1% |
| BF16 GEMMs (plus 0.09 ms of FP32 GEMM) | 12.16 | 30.2% |
| FP32 norms, activation clamps, residual and other elementwise kernels | 16.31 | 40.5% |
| Copies and BF16 casts | 4.49 | 11.2% |

- **Vision attention: rejected.** The attention matmuls are 312 GFLOP per image. At 7.29 ms the stock kernel already runs at about 43 TFLOPS, 60% of the BF16 peak. A custom kernel at 100% of peak would take 4.4 ms, which makes the vision stage at most 1.08× faster.
- **Fused vision RMSNorm, clamp, residual and cast: candidate.** These 20.8 ms are hundreds of small launches per image over 2,520 × 768 activations (3.9 MB in BF16). An estimated DRAM floor for the fused chain is 2–5 ms. Fusing it would make the vision stage about 1.6–1.8× faster (40 → 22–25 ms) and save about 16 ms per request after Decision 1.

B2 first measures `torch.compile` of the vision tower as the stock reference for this fusion. A hand-written Triton kernel is kept only if it predicts at least a further 1.25× on the vision stage over that reference, or if the serving path cannot use `torch.compile`. In either case it must pass the same Rule 2 parity and Nsight verification as the required kernel.

## Decision 5 — W4A16 is predicted to cut VRAM, not prefill latency

At about 400 prompt tokens per request, the large decoder projections are compute-bound: utilization 0.95–1.01 of the BF16 tensor peak. Marlin W4A16 dequantizes to FP16 tensor math with the same FLOPs. It saves weight bandwidth, and the prefill does not lack bandwidth. A further 32% of decoder kernel time is small latency-bound kernels that quantization does not touch. vLLM's compiled and graph-captured decoder already reduces decoder-side GPU time from 52.0 to 36.9 ms per request.

**Predictions for B2a:**

- W4A16 changes decoder prefill latency by roughly 0.85–1.1× at any concurrency.
- The ≥ 2.0× speedup target against E0 can only come from Decision 1 and the engine. B2 attributes each source separately.
- Decoder linear weights take 7.89 GB in BF16 and about 2.1 GB as INT4 with group 128. That saves about 5.8 GB of the 16.68 GB E0 peak allocation, about 35%, which is exactly at the gate threshold.
- Decision 1 adds up to about 0.67 GB of transient margin. The PLE table (5.64 GB, `--ple-offload` in eager) is the largest remaining block, so the PLE ablation decides whether the VRAM target is met with margin.

The optional W8A8 row (`E3`) is better justified by this data than W4A16 is for speed. INT8 tensor math runs at twice the BF16 rate on SM 8.6, and the decoder GEMMs that are compute-bound are about half of decoder kernel time.

## Decision 6 — Engine timings must be cache-cold

Under default caches, vLLM ran the vision encoder 64 times for 64 first-seen images and zero times when the same requests were replayed. The B0 vLLM timing ran after evaluating all 800 `val_eval` decisions in the same process, so it measured cached image work against an eager engine that has none.

B2 times every engine in a fresh process, with images it has not served before. `run_vllm_bf16.py --cold C` implements this with the unchanged B0 request sequence, and asserts one vision encoder call per request. Any cache-warm figure is labelled as such. E1 for B2 comparisons is the cache-cold timing below.

| HTTP concurrency at B = 1 | E0 eager p50 ms | E0 decisions/s | E1 cache-cold p50 / p95 / p99 ms | E1 cache-cold decisions/s | Cold vs E0 throughput | B0 cache-warm decisions/s |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 223.93 | 4.46 | 138.91 / 147.03 / 152.19 | 7.17 | 1.61× | 8.09 |
| 8 | 1,430.08 | 5.58 | 754.43 / 785.67 / 803.51 | 10.56 | 1.89× | 11.41 |
| 32 | 5,789.51 | 5.52 | 3,086.91 / 3,130.39 / 3,135.80 | 10.26 | 1.86× | 11.36 |

Each concurrency ran in its own process with 32 warmups and 224 timed requests, the B0 sequence, and 256 vision encoder calls. Cache reuse had inflated B0 vLLM throughput by 7–11%. [C = 1](../../artifacts/b0/v2/baseline_vllm_timing_cold_c1.json) · [C = 8](../../artifacts/b0/v2/baseline_vllm_timing_cold_c8.json) · [C = 32](../../artifacts/b0/v2/baseline_vllm_timing_cold_c32.json)

**Prediction:** vLLM BF16 stays below the 2.0× bar at every concurrency once its cache is cold. A W4A16 variant on vLLM that only cuts weight bandwidth is predicted to stay below it too. The eager path with Decision 1 (≈ 1.72× direct) and Decision 4 is the more likely route to 2.0× at C = 1.

## Consequences

- B2 adds an `E0v` row and attributes speedups separately: vision kernel, engine, quantization and Triton kernels.
- B2b's required kernel stays. The second-kernel slot goes to the vision non-GEMM chain, conditional on the `torch.compile` reference. Vision attention and `lm_head` work are dropped.
- About 44 ms of E0 HTTP latency lies outside the backend, in request handling. It is CPU work, not a Triton target. It is the next largest item after Decision 1 and needs a host-side profile in B2.
- The batch-parity question in B0 also applies to Decision 1. An owner decision is pending.
