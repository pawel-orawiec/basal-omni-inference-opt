# Roadmap — basal-omni-inference-opt

## Problem

Optimize and rigorously evaluate single-forward-pass multimodal typed-decision inference for **`basal-omni-mini`** (Google **Gemma 4 E4B** backbone, ~4.5B effective / ~8B total parameters with Per-Layer Embeddings and a dedicated ~150M ViT vision encoder) across two physical hardware tiers:

1. **Server Ampere GPU (`rtx3090_server`):** RTX 3090 (24 GB, SM 8.6, no native FP8) — move multimodal inference beyond eager `BF16` via `W4A16` (Marlin) quantization and custom fused OpenAI Triton kernel(s) backed by `nsys`/`ncu` profiling.
2. **Embedded Edge ARM64 (`jetson_edge_verified`):** Jetson Orin NX 16 GB (SM 8.7, Unified Memory, JetPack 6.2, `40W` mode) — deploy a verified `INT4` (`TensorRT-Edge-LLM` or best verified ARM64 engine) single-pass decision runtime with zero-copy buffers and sustained thermal verification.
3. **Quantization vs. Probability Calibration (ECE):** Empirically measure whether `INT4`/`W4A16` quantization degrades `basal`'s calibrated probability distributions and certified triage error rates even when Top-1 accuracy holds — and validate post-quantization recalibration (`CALIBRATION.<backend>.json`).

## Target Hardware

- **Server:** NVIDIA GeForce RTX 3090, 24 GB GDDR6X, Ampere SM 8.6 (`rtx3090_server`). Native `FP16`/`BF16`/`INT8` and `W4A16` Marlin; no native FP8.
- **Edge:** Seeed reComputer Industrial J4012, NVIDIA Jetson Orin NX 16 GB (Unified RAM, SM 8.7), JetPack 6.2 (L4T 36.4.3), CUDA 12.6, TensorRT 10.3, power mode `40W` (`nvpmodel` id 4) (`jetson_edge_verified`).

## Gates

### B0 — Upstream Audit, Frozen Multimodal Eval Suite & BF16 Baseline

Pin the upstream `rkinas/basal` version and `basal-omni-mini` checkpoint (with licence verification in ADR-0001). Build a frozen, two-split (`cal_fit` / `val_eval`, zero overlap) multimodal typed-decision benchmark covering multiple decision types (`choice`, `yes/no`, `score`, `multi`) and option cardinalities. Implement the calibration evaluator (Top-1, uniform & adaptive ECE, Brier, NLL, certified-threshold error rate, logit KL) and record the Rule-1 `BF16` baseline on RTX 3090 at `C ∈ {1, 8, 32}`.

### B1 — Silicon Bottleneck Audit (`nsys` / `ncu` on RTX 3090)

Capture Nsight Systems (`.nsys-rep`) and Nsight Compute (`ncu`) profiles of single-pass multimodal `basal-omni-mini` (`--media on`) on RTX 3090 at `C = 1` and `C = 32`. Produce an exact stage-by-stage time and memory breakdown (CPU image decode/preprocess, HtoD copy, ViT encoder, PLE lookups, prefill transformer, option-logit gather, host idle gaps) and commit the data-driven optimization plan in ADR-0002.

### B2 — Server Optimization on RTX 3090: `W4A16` (Marlin) & Custom Triton Kernel(s)

- **B2a (Quantized Server Path):** Build and benchmark `W4A16` (AWQ/GPTQ + Marlin kernels, protecting sensitive layers where needed) vs `BF16` eager and `BF16` vLLM at `C ∈ {1, 8, 32}`. Criterion: ≥ 2.0× throughput (decisions/s) or latency speedup over `BF16` eager baseline, ≥ 35% peak VRAM reduction, Rule-1 timing verified.
- **B2b (Custom OpenAI Triton Kernel(s)):** Implement a fused OpenAI Triton image-preprocessing kernel matching Gemma 4's image processor (`atol ≤ 1e-3` on 100% of `val_eval` images), verified with `ncu` to reduce GPU DRAM traffic and achieving ≥ 3.0× batch preprocessing speedup (B = 8 and B = 32). Optionally add a second profiler-driven Triton kernel if `B1` identifies a dominant GPU kernel bottleneck.

### B3 — Quantization vs. Probability Calibration (ECE) & Recalibration Study

Evaluate every server and edge quantized variant on frozen `val_eval` with (a) stock `CALIBRATION.json` and (b) post-quantization recalibrated `CALIBRATION.<backend>.json` fitted strictly on `cal_fit`. Report bootstrap 95% CIs for Top-1, uniform/adaptive ECE, Brier, NLL, logit KL divergence, and empirical error rates at certified 1% / 5% triage thresholds. Criterion: Top-1 degradation `< 1.0%` vs `BF16`, and recalibrated ECE recovered within `≤ +0.01` absolute (or full root-cause analysis + mitigation ADR if scalar temperature scaling is insufficient).

### B4 — Physical Edge Deployment & Soak Test (`jetson_edge_verified`)

Compile and run quantized `INT4` `basal-omni-mini` directly on the physical Jetson Orin NX 16 GB (`40W` mode) via `TensorRT-Edge-LLM` (or documented fallback in ADR-0003 if blocked by JetPack 6.2 / TRT 10.3 op support), with a zero-copy unified-memory input path verified in `nsys`. Record Rule-1 `p50`/`p95`/`p99` latency (`B = 1`, `B = 4`), peak unified RAM (target model footprint `≤ 4.5 GB`), a 30-minute continuous `tegrastats` soak test with zero thermal throttling and zero memory growth, and full `val_eval` accuracy + calibration scores from physical Jetson logits.

### B5 — Reproducible Report & Upstream Contribution Package

Generate the cross-platform summary table and plots (`artifacts/summary/`), verify end-to-end CLI reproducibility, and prepare upstream-ready technical notes / PR artifacts (`docs/upstream-pr-notes.md`) for `rkinas/basal`.
