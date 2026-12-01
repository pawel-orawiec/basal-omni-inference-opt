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

ADR-0002 predicted an HTTP C = 1 p50 of about 150 ms and up to about 0.67 GB less peak allocation. Both are confirmed. The direct-path probe measured 104 ms for the same change, so about 44 ms per request sits outside the backend. [Host request path](#host-request-path-and-the-harness-tcp-stall) traces it to a TCP stall in the harness listener.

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

The maximum absolute error is 0.0 for both, against a limit of 1e-3. Shapes are identical for both outputs. Position IDs and soft-token counts were compared on the float32 call; the BF16 call computes them with the same code, and the parity script and test now compare both calls. BF16 against float32 differs by up to 1.95e-3. That is BF16 spacing in the served input, not kernel error. [Parity and timing](image_prep.json)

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

## W4A16 on vLLM (E2) and the per-layer embedding ablation

E2 serves the pinned checkpoint with every decoder linear layer quantized to INT4 weights (symmetric, group 128, GPTQ), BF16 activations, on vLLM 0.31.0 with Marlin kernels. The vision and audio towers, their projectors, the per-layer embedding (PLE) path and the tied `lm_head` stay in BF16. Quantization calibration used 256 `cal_fit` samples. A recipe was chosen on the other 244 `cal_fit` samples by mean KL to E0v; `val_eval` was not used for either step. The E2-ple rows replace the 5.6 GB BF16 PLE table inside the vLLM worker after the weights load: `offload` keeps it in pinned host memory and copies only the looked-up rows, and `int8` keeps it on the GPU with one scale per token and decoder layer.

### Recipe selection on `cal_fit`

| Recipe | Quantized linears | Checkpoint | Mean KL to E0v | p99 KL | Top-1 flips | Top-1 (E0v 75.41%) | NLL (E0v 0.6710) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| GPTQ, all decoder layers (chosen) | 258 | 10.11 GB | 6.27e-3 | 0.040 | 4.9% | 74.59% | 0.6790 |
| GPTQ, layers 0, 1, 40, 41 in BF16 | 234 | 10.66 GB | 7.99e-3 | 0.093 | 4.9% | 73.36% | 0.6849 |
| RTN, data-free | 258 | 10.11 GB | 0.117 | 0.748 | 19.7% | 75.82% | 0.6500 |

The pre-declared rule picks the lowest mean KL. RTN's better label metrics on these 244 samples come with 19× GPTQ's KL, so the rule does not pick it. [Calibration split](w4a16_calibration.json) · [GPTQ build](w4a16_build_gptq.json) · [Edges build](w4a16_build_gptq-edges.json) · [RTN build](w4a16_build_rtn.json) · [GPTQ selection](w4a16-gptq_selection.json) · [Edges selection](w4a16-gptq-edges_selection.json) · [RTN selection](w4a16-rtn_selection.json)

### Quality on `val_eval`

| `val_eval` metric | E0 eager BF16 | E2 W4A16 (= E2-ple-offload) | E2-ple-int8 |
| --- | ---: | ---: | ---: |
| Top-1 | 76.125% | 75.875% (−0.25 pp; CI −1.625 to +1.0) | 76.500% (+0.375 pp; CI −0.75 to +1.625) |
| Macro-F1 | 0.6020 | 0.6034 | 0.6186 |
| Uniform / adaptive ECE | 0.0557 / 0.0487 | 0.0406 / 0.0404 | 0.0460 / 0.0440 |
| Multiclass Brier | 0.3132 | 0.3152 (CI includes zero) | 0.3154 (CI includes zero) |
| NLL | 0.5845 | 0.5899 (+0.0055; CI −0.0024 to +0.0134) | 0.5907 (+0.0062; CI −0.0019 to +0.0140) |
| Stock 1% target: accepted / empirical error | 119 / 0.00% | 115 / 0.00% | 118 / 0.00% |
| Stock 5% target: accepted / empirical error | 449 / 6.24% | 433 / 4.62% | 434 / 4.61% |
| Mean KL / p99 KL to E0 | — | 6.37e-3 / 0.090 | 6.58e-3 / 0.084 |
| Top-1 flips against E0 | — | 4.5% | 4.25% |

All 800 decisions were scored, so every quantized row has full Rule 3 metrics. Paired intervals for Top-1, ECE, Brier and NLL include zero. The KL to E0 is about 15× the BF16 equivalent-path drift of E0v (4.17e-4), so the BF16 parity envelope is reported only as a diagnostic for these rows. E2-ple-offload's option logits are bit-identical to E2's on all 800 decisions. [E2 evaluation](e2_eval.json) · [E2 vs E0](e2_vs_e0.json) · [E2 vs E0v](e2_vs_e0v.json) · [Offload evaluation](e2-ple-offload_eval.json) · [Offload vs E0](e2-ple-offload_vs_e0.json) · [INT8 evaluation](e2-ple-int8_eval.json) · [INT8 vs E0](e2-ple-int8_vs_e0.json)

### Speed over HTTP

These rows are cache-cold, B = 1, with vLLM's default 0.90 memory budget, like E1.

| Concurrency | E2 p50 / p95 / p99 ms | E2 decisions/s | E2-ple-offload decisions/s | E2-ple-int8 decisions/s | E1 cache-cold decisions/s | E0 decisions/s | E2 vs E0 (throughput / p50) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 130.98 / 139.91 / 144.01 | 7.58 | 7.51 | 7.59 | 7.17 | 4.46 | 1.70× / 1.71× |
| 8 | 702.99 / 723.70 / 739.98 | 11.34 | 11.28 | 11.47 | 10.56 | 5.58 | 2.03× / 2.03× |
| 32 | 2,818.79 / 2,860.47 / 2,870.17 | 11.26 | 11.02 | 11.21 | 10.26 | 5.52 | 2.04× / 2.05× |

Against E0, E2-ple-offload reaches 1.68× / 2.02× / 1.997× throughput (p50 1.69× / 2.02× / 2.006×), and E2-ple-int8 reaches 1.70× / 2.05× / 2.03×. Most of the gain comes from the engine: E1 is already 1.61× / 1.89× / 1.86× E0. 4-bit weights add 6–10% on top. [E2 C = 1](e2_timing_cold_c1.json) · [C = 8](e2_timing_cold_c8.json) · [C = 32](e2_timing_cold_c32.json) · [Offload C = 1](e2-ple-offload_timing_cold_c1.json) · [C = 8](e2-ple-offload_timing_cold_c8.json) · [C = 32](e2-ple-offload_timing_cold_c32.json) · [INT8 C = 1](e2-ple-int8_timing_cold_c1.json) · [C = 8](e2-ple-int8_timing_cold_c8.json) · [C = 32](e2-ple-int8_timing_cold_c32.json)

### Peak GPU memory

Memory rows replace the 0.90 budget with an explicit 2 GiB KV pool, which holds 36,631 tokens: 35.8 requests at the full 1,024-token context. The number is the worker's peak PyTorch allocation during the timed C = 32 cache-cold run, the same definition as E0's 16,680,584,704 bytes. The 35% target is a peak of at most 10,842,380,057 bytes.

| Row | Peak allocation (bytes) | Change vs E0 | Sampled process peak | Decisions/s at C = 32 |
| --- | ---: | ---: | ---: | ---: |
| E1 BF16 vLLM | 19,382,668,288 | +16.2% | 19,576 MiB | 10.34 |
| E2 W4A16 | 13,623,846,400 | −18.3% | 14,208 MiB | 11.11 |
| E2-ple-int8 | 10,850,448,896 | −34.95% (misses by 8.07 MB) | 11,562 MiB | 11.11 |
| E2-ple-offload | 7,986,507,264 | −52.1% | 8,832 MiB | 11.08 |

4-bit weights save 5.76 GB against E1, as ADR-0002 estimated, but vLLM's KV pool, graph pools and buffers add about 2.7 GB over eager. That leaves E2 alone at −18.3%. The BF16 PLE table (5.64 GB) is the largest remaining block. Moving it to host memory passes the gate, and INT8 halves it, which falls 8 MB short. vLLM resets the peak counter after startup profiling, so the brief load-time transient, while the BF16 table is on the GPU before it is replaced, is not part of these numbers. [E1](e1_timing_cold_c32_memory.json) · [E2](e2_timing_cold_c32_memory.json) · [Offload](e2-ple-offload_timing_cold_c32_memory.json) · [INT8](e2-ple-int8_timing_cold_c32_memory.json)

### B2a status

| B2a point | E2 | E2-ple-offload | E2-ple-int8 |
| --- | --- | --- | --- |
| ≥ 2.0× throughput or latency vs E0, C = 1 | missed (1.70×) | missed (1.68×) | missed (1.70×) |
| ≥ 2.0×, C = 8 | met (2.03×) | met (2.02×) | met (2.05×) |
| ≥ 2.0×, C = 32 | met (2.04×) | met by p50 only (2.006×; throughput 1.997×) | met (2.03×) |
| ≥ 35% peak VRAM reduction | missed (18.3%) | met (52.1%) | missed (34.95%) |
| Full Rule 3 `val_eval` metrics | recorded | recorded (bit-identical to E2) | recorded |

The eager rows below (E0v+compile and E0v+compile+ple-offload) are judged in the [B2 status across all rows](#b2-status-across-all-rows) table at the end.

## Second kernel: `torch.compile` reference for the vision stage

The candidate for a hand-written second kernel was the vision RMSNorm, clamp, residual and cast chain. ADR-0002 keeps such a kernel only if it predicts at least a further 1.25× on the vision stage over `torch.compile`. The probe ran on 64 `cal_fit` inputs at B = 1, with 20 warmup and 200 timed CUDA-event iterations per mode.

| Vision stage (E0v) | p50 / p95 / p99 ms | Kernel launches | Elementwise / GEMM / attention ms | Direct request p50 | Parity vs eager (mean / p99 KL, Top-1 flips) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Eager | 41.62 / 41.76 / 41.98 | 1,889 | 20.85 / 12.23 / 7.33 | 110.17 ms | — |
| `torch.compile` default | 23.55 / 24.01 / 24.50 | 302 | 2.88 / 12.32 / 7.45 | 92.51 ms | 7.2e-4 / 8.7e-3, 0 of 64 |
| `torch.compile` max-autotune-no-cudagraphs | 22.51 / 22.67 / 22.88 | 284 | 2.68 / 11.38 / 7.67 | 91.42 ms | 6.9e-4 / 8.6e-3, 0 of 64 |

The compiler fuses the chain from 20.85 to 2.68 ms of kernel time, and the stage becomes 1.85× faster, inside ADR-0002's predicted 22–25 ms. A hand kernel that brought the remaining 2.68 ms down to the 2.0 ms floor estimate would make the stage at most 1.03× faster. That is below the 1.25× bar, so no second kernel is written. [Probe](vision_compile.json)

### E0v+compile: the eager server with the compiled vision stage

Row E0v+compile serves E0v with `get_image_features` under `torch.compile` mode `default`. It stays BF16 eager with no quantization.

| E0v+compile vs E0, 800 `val_eval` decisions | Value | B2 rule |
| --- | ---: | ---: |
| Centered logit RMSE | 0.0447 | ≤ 0.08 |
| Mean / p99 KL | 6.49e-4 / 8.88e-3 | ≤ 1e-3 / ≤ 1e-2 |
| Top-1 change (95% CI) | 0 pp (−0.625 to +0.75) | lower bound ≥ −1 pp |
| Adaptive ECE change | −0.0103 | ≤ +0.01 |
| Status | passed | |

Top-1 76.125%, macro-F1 0.6005, ECE 0.0508 / 0.0384 (uniform / adaptive), Brier 0.3140, NLL 0.5858. It also passes against E0v (mean KL 6.77e-4, Top-1 flip rate 1.1%).

| Listener | C = 1 p50 / p95 / p99 ms | Decisions/s at C = 1 / 8 / 32 | Throughput vs E0, same listener |
| --- | ---: | ---: | ---: |
| Harness (recorded) | 129.95 / 137.02 / 141.99 | 7.66 / 11.64 / 11.38 | 1.72× / 2.09× / 2.06× |
| TCP_NODELAY (diagnostic) | 88.75 / 96.37 / 101.10 | 11.14 / 11.45 / 11.38 | 2.04× / 2.07× / 2.06× |

It is the fastest row at every concurrency. Peak PyTorch allocation is 16,014,917,632 bytes (−4.0% vs E0), so it misses the 35% point. [Eval](e0v_compile_eval.json) · [vs E0](e0v_compile_comparison.json) · [vs E0v](e0v_compile_vs_e0v.json) · [Timing](e0v_compile_timing.json) · [TCP_NODELAY timing](e0v_compile_ipproto_tcp_timing.json)

### E0v+compile+ple-offload: the same row with the per-layer embeddings in host memory

This row adds upstream basal's eager `--ple-offload on`. The 5.64 GB per-layer embedding table stays in pinned host memory, and each forward copies only its own rows to the GPU. The option logits on all 800 decisions are bit-identical to E0v+compile, so its quality and its B2 parity result against E0 are the same: passed.

| Listener | C = 1 p50 / p95 / p99 ms | Decisions/s at C = 1 / 8 / 32 | Throughput vs E0, same listener | Peak PyTorch allocation |
| --- | ---: | ---: | ---: | ---: |
| Harness (recorded) | 131.05 / 148.83 / 154.28 | 7.48 / 11.26 / 10.72 | 1.68× / 2.02× / 1.94× | 10,377,772,544 (−37.8%) |
| TCP_NODELAY (diagnostic) | 90.20 / 97.79 / 101.90 | 10.97 / 11.30 / 11.21 | 2.01× / 2.04× / 2.03× | 10,368,597,504 (−37.8%) |

The 35% point is met with 465 MB of margin. Against E0v+compile, the host row copy costs 2–6% of throughput and lengthens the p95 tail at C = 8 / 32. [Eval](e0v_compile_ple-offload_eval.json) · [vs E0](e0v_compile_ple-offload_comparison.json) · [vs E0v+compile](e0v_compile_ple-offload_vs_e0v_compile.json) · [Timing](e0v_compile_ple-offload_timing.json) · [TCP_NODELAY timing](e0v_compile_ple-offload_ipproto_tcp_timing.json)

## Host request path and the harness TCP stall

ADR-0002 put about 44 ms of the E0 C = 1 HTTP latency outside the backend. The host-path probe timed every stage of the 224 B0 timing requests at C = 1, B = 1, with the backend call synchronized.

| Row | HTTP p50 | ASGI app p50 | Direct p50 | HTTP − direct | Client and transport | Handling outside the backend |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| E0 | 222.86 ms | 180.76 ms | 179.50 ms | 43.36 ms | 41.82 ms | < 3 ms |
| E0v | 147.86 ms | 105.50 ms | 104.01 ms | 43.85 ms | 41.86 ms | < 3 ms |
| E0v, `IPPROTO_TCP` listener | 107.26 ms | 105.71 ms | 104.01 ms | 3.25 ms | 1.44 ms | < 3 ms |

Inside the server, validation, image decode (2.1–2.4 ms, also paid on the direct path), prompt rendering, scheduling and the response together take under 3 ms. The rest is a TCP stall in the in-process harness. `run_bf16.localhost` binds its listener with `socket.socket()`, whose protocol number is 0. asyncio sets `TCP_NODELAY` only on `IPPROTO_TCP` sockets, so accepted connections keep Nagle's algorithm, and the response body waits for the client's delayed ACK. A CPU-only probe with the same uvicorn and httpx settings reproduces it: +42.67 ms with the harness listener (`TCP_NODELAY` 0) and +1.91 ms with an `IPPROTO_TCP` listener (`TCP_NODELAY` 1).

Every recorded HTTP row used the harness listener, so the comparisons are like-for-like, and the gate numbers above are as recorded. The stall adds about 40 ms to every C = 1 request. At C = 8 and 32 other requests' GPU work hides it, so E0 throughput is unchanged there (5.54 / 5.52 decisions/s with `TCP_NODELAY`). The [TCP_NODELAY timing rows](#tcp_nodelay-diagnostic-timing) show the ratios without it. [Host path](host_path.json) · [Transport probe](http_transport.json)

### TCP_NODELAY diagnostic timing

These rows use the same configurations and request sequence as the recorded ones, with `--listener ipproto_tcp`. vLLM rows are cache-cold. They are diagnostics; the recorded rows above stay the gate numbers until the owner decides otherwise.

| Row | C = 1 p50 / p95 / p99 ms | Decisions/s at C = 1 / 8 / 32 | Throughput vs E0, same listener | p50 vs E0, same listener |
| --- | ---: | ---: | ---: | ---: |
| E0 | 181.94 / 189.40 / 194.36 | 5.47 / 5.54 / 5.52 | 1 | 1 |
| E0v | 106.80 / 114.18 / 118.32 | 9.29 / 9.56 / 9.48 | 1.70× / 1.73× / 1.72× | 1.70× / 1.73× / 1.72× |
| E1 | 98.15 / 106.84 / 112.39 | 10.10 / 10.34 / 10.25 | 1.85× / 1.86× / 1.86× | 1.85× / 1.87× / 1.87× |
| E2 | 91.59 / 104.17 / 119.02 | 10.71 / 11.32 / 11.12 | 1.96× / 2.04× / 2.01× | 1.99× / 2.04× / 2.02× |
| E2-ple-offload | 91.70 / 100.92 / 106.23 | 10.77 / 11.05 / 10.98 | 1.97× / 1.99× / 1.99× | 1.98× / 1.99× / 2.00× |

Removing the stall takes the same ~40 ms off every C = 1 request, so the C = 1 ratios rise from about 1.70× to about 1.97×. They still stay below 2.0×. [E0](baseline_ipproto_tcp_timing.json) · [E0v](e0v_ipproto_tcp_timing.json) · [E1 C = 1](e1_timing_cold_c1_ipproto_tcp.json) · [C = 8](e1_timing_cold_c8_ipproto_tcp.json) · [C = 32](e1_timing_cold_c32_ipproto_tcp.json) · [E2 C = 1](e2_timing_cold_c1_ipproto_tcp.json) · [C = 8](e2_timing_cold_c8_ipproto_tcp.json) · [C = 32](e2_timing_cold_c32_ipproto_tcp.json) · [Offload C = 1](e2-ple-offload_timing_cold_c1_ipproto_tcp.json) · [C = 8](e2-ple-offload_timing_cold_c8_ipproto_tcp.json) · [C = 32](e2-ple-offload_timing_cold_c32_ipproto_tcp.json)

## B2 status across all rows

**Verdict: B2a is met by E0v+compile+ple-offload.** That row is BF16 with the per-layer embedding table in host memory. Under the owner's decisions of 2026-12-01, speed is judged on the TCP_NODELAY listener, using the median of 3 fresh-process timing runs, and memory is judged the same way. The B2b DRAM-traffic criterion stays missed by owner decision. Harness-listener numbers are kept beside the verdict.

| E0v+compile+ple-offload vs E0, median of 3 runs | C = 1 | C = 8 | C = 32 |
| --- | ---: | ---: | ---: |
| Throughput ratio | 2.000× | 2.038× | 2.031× |
| p50 latency ratio | 2.012× | 2.041× | 2.031× |
| Peak allocation | 10,368,597,504 bytes in all three runs (−37.8%) | | |

At C = 1, latency meets the point with margin and throughput sits exactly at the line. One of the row's three runs ran at 89–95% of the others, while Chrome and a CPU-heavy service were active on the workstation. It is reported, and the median absorbs it. E0's own three runs stay within 0.6%.

Speed in the table below is the E0 throughput ratio at C = 1 / 8 / 32. Memory is peak PyTorch allocation against E0's 16,680,584,704 bytes. Every row passed the B2 parity rule or has full Rule 3 metrics.

| Row | Weights | Speed, harness listener | Speed, TCP_NODELAY | Memory cut | B2a |
| --- | --- | ---: | ---: | ---: | --- |
| E0v | BF16 | 1.51× / 1.73× / 1.72× | 1.70× / 1.73× / 1.72× | 4.1% | missed |
| E0v+compile | BF16 | 1.72× / 2.09× / 2.06× | 2.04× / 2.07× / 2.06× | 4.0% | missed (memory) |
| E0v+compile+ple-offload | BF16, PLE on host | 1.68× / 2.02× / 1.94× | median of 3: 2.00× / 2.04× / 2.03× | 37.8% | **met** |
| E2 | W4A16 | 1.70× / 2.03× / 2.04× | 1.96× / 2.04× / 2.01× | 18.3% | missed (memory, C = 1) |
| E2-ple-offload | W4A16, PLE on host | 1.68× / 2.02× / 2.00× | 1.97× / 1.99× / 1.99× | 52.1% | missed (speed) |
| E2-ple-int8 | W4A16, INT8 PLE | 1.70× / 2.05× / 2.03× | — | 34.95% (median of 3) | missed (memory) |

W4A16 rows have one TCP_NODELAY run each. E2-ple-offload is the option with the most memory saved, but it is just below the speed line. [E0 repeats](baseline_ipproto_tcp_repeat1_timing.json) · [2](baseline_ipproto_tcp_repeat2_timing.json) · [Row repeats](e0v_compile_ple-offload_ipproto_tcp_repeat1_timing.json) · [2](e0v_compile_ple-offload_ipproto_tcp_repeat2_timing.json) · [Harness repeats](e0v_compile_ple-offload_repeat1_timing.json) · [2](e0v_compile_ple-offload_repeat2_timing.json) · [INT8 memory repeats](e2-ple-int8_timing_cold_c32_memory_repeat1.json) · [2](e2-ple-int8_timing_cold_c32_memory_repeat2.json)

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

# W4A16: quantization env (llm-compressor 0.15.0) and the separate vLLM 0.31.0 env
/path/to/server/python benchmarks/scripts/build_w4a16_calibration.py \
  --model /path/to/verified/snapshot --output /path/to/quant/calibration/cal_fit_256.pt
for r in gptq gptq-edges rtn; do
  /path/to/quant/python benchmarks/scripts/build_w4a16.py --model /path/to/verified/snapshot \
    --calibration /path/to/quant/calibration/cal_fit_256.pt --recipe "$r" \
    --output "/path/to/quant/w4a16-$r" --artifact "artifacts/b2/w4a16_build_$r.json"
  /path/to/vllm/python benchmarks/scripts/run_vllm_w4a16.py --model /path/to/verified/snapshot \
    --checkpoint "/path/to/quant/w4a16-$r" --build "artifacts/b2/w4a16_build_$r.json" \
    --row "w4a16-$r" --select
done
W4="--model /path/to/verified/snapshot --checkpoint /path/to/quant/w4a16-gptq \
  --build artifacts/b2/w4a16_build_gptq.json"
for p in bf16 offload int8; do
  row=$([ "$p" = bf16 ] && echo e2 || echo "e2-ple-$p")
  /path/to/vllm/python benchmarks/scripts/run_vllm_w4a16.py $W4 --row "$row" --ple "$p" --eval
  /path/to/server/python benchmarks/scripts/compare_b2.py "artifacts/b2/${row}_eval.json" \
    "artifacts/b2/${row}_vs_e0.json" --model /path/to/verified/snapshot
  for c in 1 8 32; do
    /path/to/vllm/python benchmarks/scripts/run_vllm_w4a16.py $W4 --row "$row" --ple "$p" --cold "$c"
  done
  /path/to/vllm/python benchmarks/scripts/run_vllm_w4a16.py $W4 --row "$row" --ple "$p" \
    --cold 32 --kv-cache-bytes 2147483648
done
/path/to/server/python benchmarks/scripts/compare_b2.py artifacts/b2/e2_eval.json \
  artifacts/b2/e2_vs_e0v.json --model /path/to/verified/snapshot --reference artifacts/b2/e0v_eval.json
/path/to/vllm/python benchmarks/scripts/run_vllm_w4a16.py --model /path/to/verified/snapshot \
  --row e1 --cold 32 --kv-cache-bytes 2147483648

# Second-kernel decision, E0v+compile and the host request path
/path/to/server/python profiling/probe_vision_compile.py --model /path/to/verified/snapshot --autotune
E0VC="--dataset v2 --model /path/to/verified/snapshot --vision-attention efficient_bf16 \
  --vision-compile default"
/path/to/server/python benchmarks/scripts/run_bf16.py $E0VC
/path/to/server/python benchmarks/scripts/compare_b2.py artifacts/b2/e0v_compile_eval.json \
  artifacts/b2/e0v_compile_comparison.json --model /path/to/verified/snapshot
/path/to/server/python benchmarks/scripts/compare_b2.py artifacts/b2/e0v_compile_eval.json \
  artifacts/b2/e0v_compile_vs_e0v.json --model /path/to/verified/snapshot \
  --reference artifacts/b2/e0v_eval.json
/path/to/server/python benchmarks/scripts/run_bf16.py $E0VC --ple-offload on
/path/to/server/python benchmarks/scripts/compare_b2.py \
  artifacts/b2/e0v_compile_ple-offload_eval.json \
  artifacts/b2/e0v_compile_ple-offload_comparison.json --model /path/to/verified/snapshot
/path/to/server/python benchmarks/scripts/compare_b2.py \
  artifacts/b2/e0v_compile_ple-offload_eval.json \
  artifacts/b2/e0v_compile_ple-offload_vs_e0v_compile.json --model /path/to/verified/snapshot \
  --reference artifacts/b2/e0v_compile_eval.json
for n in 1 2; do
  /path/to/server/python benchmarks/scripts/run_bf16.py $E0VC --phase timing --repeat "$n"
  /path/to/server/python benchmarks/scripts/run_bf16.py $E0VC --phase timing --ple-offload on \
    --repeat "$n"
done
/path/to/server/python profiling/probe_host_path.py --model /path/to/verified/snapshot
/path/to/server/python profiling/probe_http_transport.py --output artifacts/b2/http_transport.json

# TCP_NODELAY diagnostic timing (timing only, written next to the recorded rows)
S="--dataset v2 --model /path/to/verified/snapshot --phase timing --listener ipproto_tcp"
/path/to/server/python benchmarks/scripts/run_bf16.py $S
/path/to/server/python benchmarks/scripts/run_bf16.py $S --vision-attention efficient_bf16
/path/to/server/python benchmarks/scripts/run_bf16.py $S --vision-attention efficient_bf16 \
  --vision-compile default
/path/to/server/python benchmarks/scripts/run_bf16.py $S --vision-attention efficient_bf16 \
  --vision-compile default --ple-offload on
# Median-of-3 confirmation (repeats 1 and 2 beside the first run)
for n in 1 2; do
  /path/to/server/python benchmarks/scripts/run_bf16.py $S --repeat "$n"
  /path/to/server/python benchmarks/scripts/run_bf16.py $S --vision-attention efficient_bf16 \
    --vision-compile default --ple-offload on --repeat "$n"
  /path/to/vllm/python benchmarks/scripts/run_vllm_w4a16.py $W4 --row e2-ple-int8 --ple int8 \
    --cold 32 --kv-cache-bytes 2147483648 --repeat "$n"
done
for c in 1 8 32; do
  /path/to/vllm/python benchmarks/scripts/run_vllm_w4a16.py --model /path/to/verified/snapshot \
    --row e1 --cold "$c" --listener ipproto_tcp
  /path/to/vllm/python benchmarks/scripts/run_vllm_w4a16.py $W4 --row e2 --cold "$c" \
    --listener ipproto_tcp
  /path/to/vllm/python benchmarks/scripts/run_vllm_w4a16.py $W4 --row e2-ple-offload \
    --ple offload --cold "$c" --listener ipproto_tcp
done
```
