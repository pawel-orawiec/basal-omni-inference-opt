# Implementation Plan: Quantization & Multimodal Inference Optimization for `basal-omni` (RTX 3090 + Jetson Orin NX)

> **Status:** Active Execution Plan (Drafted 2026-11-30)  
> **Target Implementer:** Strong autonomous engineering agent (e.g., GPT 6.2 Sol) working under [`AGENTS.md`](../AGENTS.md)  
> **Scope:** Focused 1–2 weekend engineering sprint — silicon-verified profiling, `W4A16` Marlin + Triton server optimization, probability-calibration (`ECE`) quantization study, and physical Jetson Orin NX 16 GB deployment.  
> **Non-goals:** Training a `basal` model from scratch, competing on 31B/FP8 benchmarks (H100/B200 class), or building end-user SaaS/application wrappers.

---

## 0. Executive Summary & Architectural Context

### 0.1 Why `basal-omni` Is a Distinct Inference Workload

Unlike generative Vision-Language Models that spend 70–95% of wall time in autoregressive, memory-bandwidth-bound token decoding, **`basal-omni`** executes **typed-decision inference in a single forward pass**:

1. **Input:** Structured state (text/JSON + image and/or audio) + a closed option list (2–255 options) + decision type (`choice`, `yes/no`, `score`, `multi`, `act`, `tool`, etc.).
2. **Execution:** Multimodal preprocessing → Vision encoder → LLM **prefill only** (1 forward pass; no decode loop!) → extract logits exclusively for the allowed option token IDs.
3. **Output:** Calibrated probability distribution over the allowed options using external temperature parameters and certified confidence thresholds stored in `CALIBRATION.json` (or backend-specific variants such as `CALIBRATION.vllm.json`).

### 0.2 Backbone Specifics: Google Gemma 4 E4B

Both `Remek/basal-omni-1.0-mini` and `Remek/basal-omni-2.0-mini-preview` (Apache-2.0) are built on **Google Gemma 4 E4B**:

- **Effective vs. Total Parameters:** ~4.5B active/effective parameters, ~8B total parameters due to **Per-Layer Embeddings (PLE)** — per-layer embedding lookup tables that boost capacity without proportionally increasing GEMM FLOPs, but **directly impact VRAM/Unified RAM footprint and quantization behavior**.
- **Dedicated Vision Encoder:** ~150M-parameter ViT supporting variable aspect ratios / dynamic resolution with axial 2D-RoPE and non-causal attention (distinct from larger encoder-free Gemma 4 variants).
- **Hybrid Attention & KV-Cache Sharing:** Alternating local sliding-window and global full-attention layers with shared KV caches. (In `basal-omni-2.0`, *two-way reading* additionally introduces bidirectional attention over the state segment — a critical compatibility detail to inspect at Gate `B0`.)

### 0.3 Three Concrete Engineering Hypotheses

| ID | Hypothesis | How We Test It |
| :--- | :--- | :--- |
| **H1 (Bottleneck)** | In single-pass multimodal `basal-omni` (`--media on`), lack of a decode phase shifts the bottleneck heavily toward CPU image prep/HtoD transfer at low concurrency (`C=1`) and ViT/prefill compute at high concurrency (`C=32`). | `nsys` + `ncu` stage breakdown on RTX 3090 (Gate `B1`). |
| **H2 (Ampere + Edge Efficiency)** | `W4A16` (AWQ/GPTQ + Marlin kernels, protecting sensitive non-linear/PLE/ViT weights as needed) + fused OpenAI Triton preprocessing on RTX 3090, and `INT4` `TensorRT-Edge-LLM` (zero-copy) on Jetson Orin NX (`40W`), deliver large latency/VRAM wins without native FP8. | Rule-1 synchronized benchmarks on physical RTX 3090 (Gate `B2`) and physical Jetson Orin NX (Gate `B4`). |
| **H3 (Quantization-Induced Calibration Drift)** | `INT4` / `W4A16` quantization can keep Top-1 accuracy within `< 1.0%` of `BF16` while silently distorting logit sharpness/temperature — degrading `ECE`, Brier score, and certified 1%/5% triage error rates — and lightweight post-quantization recalibration on a held-out `cal_fit` split restores `BF16`-grade calibration. | Controlled ablation on frozen `val_eval` with bootstrap 95% CIs before and after recalibration (Gate `B3`). |

---

## 1. Repository & Package Blueprint

The implementing agent may refine module boundaries as needed, keeping this clean separation of concerns:

```text
basal-omni-inference-opt/
├── AGENTS.md
├── README.md
├── pyproject.toml                  # uv-managed; optional extras: [server], [quant], [jetson], [dev]
├── docs/
│   ├── roadmap.md
│   ├── IMPLEMENTATION_PLAN.md      # this document (+ Decision log at bottom)
│   ├── specs/                      # focused per-gate specs (b0..b4) if deviations or deep contracts arise
│   ├── adr/
│   │   ├── 0001-target-model-and-upstream-pin.md
│   │   ├── 0002-server-optimization-plan.md
│   │   ├── 0003-jetson-edge-runtime.md
│   │   └── 0004-post-quant-calibration.md
│   └── upstream-pr-notes.md        # Gate B5: clean technical notes / PR draft for rkinas/basal
├── benchmarks/
│   ├── PROVENANCE.md               # exact source URLs, licences, generation seeds
│   ├── frozen/
│   │   └── basal-mm-v1.lock.json   # SHA-256 hashes of cal_fit.jsonl, val_eval.jsonl, and image assets
│   └── scripts/                    # deterministic dataset builder (zero overlap check)
├── profiling/
│   ├── rtx3090_nsys.sh             # Nsight Systems capture (C=1, C=32)
│   ├── rtx3090_ncu.sh              # Nsight Compute DRAM/compute metrics
│   ├── jetson_nsys.sh              # Jetson zero-copy + single-pass trace
│   ├── jetson_soak.sh              # 30-min soak + tegrastats logger (40W mode)
│   └── parsers/                    # sqlite/CSV parsers -> JSON stage tables
├── src/basal_opt/
│   ├── common/                     # hardware metadata, platform flag guard, Rule-1 CUDA timer, artifact schema
│   ├── eval/                       # dataset loader, ECE (uniform + adaptive), Brier, NLL, certified thresholds, bootstrap CIs
│   ├── calibration/                # CALIBRATION.json parser, temperature/affine fitter, basal-recalibrate CLI
│   ├── runners/
│   │   ├── base.py                 # unified DecisionRunner interface returning raw option logits + timing
│   │   ├── basal_eager.py          # PyTorch / basal-serve BF16 eager baseline
│   │   ├── vllm_runner.py          # vLLM BF16 & W4A16 Marlin single-pass runner
│   │   └── jetson_trt_runner.py    # TensorRT-Edge-LLM (or ADR-0003 fallback) zero-copy ARM64 runner
│   ├── kernels/
│   │   ├── gemma4_image_prep.py    # fused OpenAI Triton image preprocessor (resize/pad/norm/patchify/cast)
│   │   └── optional_gpu_ops.py     # profiler-driven 2nd Triton kernel if B1 justifies it
│   ├── quant/                      # AWQ/GPTQ W4A16 export, layer-sensitivity ablation, TRT-Edge-LLM export
│   └── cli.py                      # `basal-opt` unified entrypoint
├── tests/
│   ├── test_calibration_math.py    # synthetic ground-truth tests for ECE, Brier, NLL, temperature fitting
│   ├── test_split_integrity.py     # enforces zero overlap between cal_fit and val_eval + lockfile SHA checks
│   ├── test_platform_guard.py      # prevents x86 runs from emitting jetson_edge_verified
│   ├── test_triton_prep_parity.py  # @pytest.mark.gpu parity vs Gemma 4 HF processor (atol <= 1e-3)
│   └── test_runner_parity.py       # @pytest.mark.gpu / @pytest.mark.jetson logit & schema parity
└── artifacts/
    ├── b0/                         # upstream audit + BF16 baseline JSON/MD
    ├── b1/                         # nsys/ncu parsed stage breakdowns & Roofline notes
    ├── b2/                         # W4A16 throughput/VRAM + Triton prep parity/ncu results
    ├── b3/                         # calibration tables, reliability plots, CALIBRATION.<backend>.json
    ├── b4/                         # jetson_edge_verified latency, RAM, tegrastats soak, Jetson ECE
    └── summary/                    # final cross-platform comparison table + charts
```

---

## 2. Detailed Gate-by-Gate Execution Plan

### Gate B0 — Upstream Audit, Frozen Multimodal Eval Suite & BF16 Baseline

#### Objective
Establish an ironclad ground truth before optimizing anything: verify the exact upstream `basal` code and `basal-omni-mini` checkpoint, freeze a leak-free two-split multimodal benchmark, implement and unit-test all calibration metrics, and collect the `BF16` baseline on `rtx3090_server`.

#### Tasks
1. **Upstream & Model Reconnaissance (Agent Analysis Slot):**
   - Inspect the latest `rkinas/basal` repository and package (`basal[media]`):
     - Exact CLI flags and serving modes supported with `--media on` (`eager`, `fast`, `vllm`, `sglang`, `gguf`). Note: verify whether `--media on` still falls back to `eager` or already supports `vllm` in the current release — **measure reality, do not assume**.
     - Exact prompt template, special option tokens, logit extraction indexing (single forward pass vs `max_tokens=1` + `logprobs` in vLLM), and `CALIBRATION.json` schema (`temperatures` per decision type & option-count bucket, `thresholds` for 1%/5% error).
   - Compare **`Remek/basal-omni-1.0-mini`** vs **`Remek/basal-omni-2.0-mini-preview`**:
     - Verify exact Hugging Face commit SHAs, Apache-2.0 licence headers, `config.json` (PLE shapes, ViT patch size/resolution policy, attention mask type).
     - Test whether `2.0-mini-preview`'s *two-way reading* requires custom attention masks unsupported by standard `vLLM` or `TensorRT-Edge-LLM`.
     - **Decision output:** Write `docs/adr/0001-target-model-and-upstream-pin.md` pinning the primary model, optional secondary comparison model, exact HF revision, and `rkinas/basal` commit/version.
2. **Deterministic Two-Split Multimodal Benchmark (`benchmarks/frozen/basal-mm-v1.lock.json`):**
   - Construct a reproducible, permissively licensed multimodal typed-decision dataset with **strictly disjoint splits**:
     - `cal_fit`: **≥ 500 samples** (used exclusively for quantization calibration where needed and for refitting `CALIBRATION.<backend>.json`).
     - `val_eval`: **≥ 800 samples** (strictly held-out; never used for tuning temperatures or quantization scales).
   - **Design space for the agent (Dataset Composition):**
     - Source from permissive, publicly downloadable datasets (e.g., CC0/CC-BY/MIT/Apache-2.0 visual inspection, industrial defect/object recognition, document/UI page classification, count/attribute verification) and/or deterministic synthetic visual tasks (known ground truth by construction).
     - Ensure realistic diversity across:
       - **Decision types:** `choice` (4-way, 8-way, 16-way), `yes/no` (binary verification including hard negatives), `score` (ordinal quality/severity 1–5), and optionally `multi`.
       - **Image resolutions & aspect ratios:** Mix of edge-like ROI crops (e.g., 224×224, 384×384, 512×384) and higher-resolution images (e.g., 1024×768, 1280×720) so dynamic resolution / image preprocessing costs are exercised honestly.
       - **Difficulty gradient:** Include genuinely ambiguous/borderline images (not trivial 100%-accuracy cases!), because **calibration (`ECE`) and selective-triage thresholds cannot be meaningfully tested if every prediction has 99.9% accuracy**. Target baseline `BF16` accuracy roughly in the **75%–90%** band!
   - Lock image hashes, split membership, and labels in `benchmarks/frozen/basal-mm-v1.lock.json`, and enforce zero overlap (by sample ID AND image perceptual/SHA-256 hash) in `tests/test_split_integrity.py`.
3. **Evaluation & Calibration Metric Suite (`src/basal_opt/eval/`):**
   - Implement pure-Python/NumPy metrics verified by synthetic unit tests (`tests/test_calibration_math.py` — e.g., perfectly calibrated synthetic logits yield `ECE ≈ 0`, overconfident logits yield known exact ECE/Brier/NLL):
     - **Accuracy / Macro-F1** (overall and per decision type).
     - **Uniform ECE** (15 equal-width bins) and **Adaptive ECE** (15 equal-mass quantile bins).
     - **Brier Score** (multi-class proper scoring rule) and **Negative Log-Likelihood (NLL)**.
     - **Certified-Threshold Triage Metrics:** Given `CALIBRATION.json` thresholds targeting `max_error ∈ {0.01, 0.05}` (or derived on `cal_fit` if stock thresholds don't cover a custom bucket), compute:
       - *Coverage* (% of `val_eval` auto-accepted above threshold),
       - *Empirical Error Rate on Accepted Set* (does a nominal 5% threshold actually stay ≤ 5% after quantization?),
       - *AURC / Risk-Coverage Curve* (area under risk-coverage curve).
     - **Logit Parity Metrics (vs `BF16` reference):** Max absolute logit error, logit RMSE, mean & p99 `D_KL(P_bf16 || P_candidate)`, and Top-1 flip rate (% of samples where argmax changes).
     - **Uncertainty Quantification:** Paired bootstrap (1,000 resamples) 95% confidence intervals for all deltas vs `BF16`.
4. **BF16 Reference Baseline on RTX 3090 (`artifacts/b0/`):**
   - Run full `val_eval` accuracy + calibration pass in `BF16` (`basal-serve` / PyTorch eager, plus `vLLM BF16` if supported out of the box), saving raw option logits per sample as the golden reference (`artifacts/b0/bf16_reference_logits.npz` or `.parquet`).
   - Run Rule-1 timing benchmarks (`≥ 20` warmup, `≥ 200` timed, synchronized) at concurrency `C ∈ {1, 8, 32}` (and batch size `B ∈ {1, 8, 32}` for direct forward pass), logging `p50`/`p95`/`p99` ms, decisions/s, and peak VRAM (`torch.cuda.max_memory_allocated` + `nvidia-smi` / NVML process memory).

#### Exit Criteria (Gate B0)
- [ ] `docs/adr/0001-target-model-and-upstream-pin.md` committed with exact checkpoint SHA, licence verification, and upstream engine findings.
- [ ] Frozen `cal_fit` (≥ 500) and `val_eval` (≥ 800) splits locked in `benchmarks/frozen/basal-mm-v1.lock.json`; `test_split_integrity.py` and `test_calibration_math.py` pass.
- [ ] Baseline `BF16` accuracy sits in an informative range (not saturated at 99%+) and golden logits + Rule-1 timing (`C = 1, 8, 32`) are saved in `artifacts/b0/` with `"platform": "rtx3090_server"`.

---

### Gate B1 — Silicon Bottleneck Audit (`nsys` / `ncu` on RTX 3090)

#### Objective
Replace guesswork with silicon truth. Measure exactly where every millisecond and DRAM byte goes during single-pass multimodal `basal-omni-mini` inference on RTX 3090 at both low concurrency (`C = 1`) and high concurrency (`C = 32`).

#### Tasks
1. **Nsight Systems End-to-End Trace (`profiling/rtx3090_nsys.sh`):**
   - Instrument the pipeline with explicit NVTX ranges (`nvtx.range_push/pop`) around:
     - `S1_image_decode` (host JPEG/PNG decode)
     - `S2_image_prep` (CPU resize/pad/normalize/patchify)
     - `S3_h2d_transfer` (host-to-device tensor copy)
     - `S4_vision_encoder` (Gemma 4 E4B ~150M ViT)
     - `S5_mm_projector_and_ple` (multimodal projection + Per-Layer Embedding lookups)
     - `S6_llm_prefill` (Gemma 4 hybrid attention + MLP layers)
     - `S7_logit_gather_and_cal` (`lm_head` / option-token logit slice + calibration)
   - Capture `.nsys-rep` traces (after ≥ 10 warmup requests, capturing ≥ 30–50 steady-state requests) for `BF16` eager (and `vLLM BF16` if available) at `C = 1` and `C = 32`.
   - Export SQLite (`nsys stats` / custom parser in `profiling/parsers/`) to compute:
     - Exact ms and % share per stage (`S1`–`S7`),
     - GPU utilization / idle gap fraction between consecutive requests,
     - Top 15 CUDA kernels by cumulative GPU time (separating GEMMs, attention, elementwise, memory copies, and PLE gather ops).
2. **Nsight Compute Micro-Audit (`profiling/rtx3090_ncu.sh`):**
   - Profile the top GPU kernels (and the baseline GPU-side image normalization/upload path) for:
     - Achieved DRAM bandwidth (`dram__bytes_read.sum`, `dram__bytes_write.sum`, % of RTX 3090's 936 GB/s peak),
     - Tensor Core / SM compute utilization (`sm__throughput.avg.pct_of_peak_sustained_elapsed`),
     - Memory-bound vs compute-bound Roofline classification at `C = 1` and `C = 32`.
   - *Operational note:* If `ncu` fails due to `RmProfilingAdminOnly` permissions, log the exact error immediately and ask the owner before changing driver settings (do not attempt workarounds); continue `nsys` and PyTorch profiler / analytical byte accounting in the meantime.
3. **Data-Driven Optimization Plan (`docs/adr/0002-server-optimization-plan.md`):**
   - **Agent Analysis Slot:** Synthesize the `B1` numbers to determine:
     - What fraction of end-to-end latency is `S1+S2+S3` (preprocessing) vs `S4` (ViT) vs `S5` (PLE) vs `S6` (LLM prefill) vs `S7` (`lm_head`)?
     - Because `basal` only needs **1 token's logits** (the final position) and only **≤ 255 option rows of `lm_head`**, check whether computing the full vocabulary `lm_head` (Gemma 4 has a large ~262k vocab!) is wasting significant time/VRAM — if so, slicing `lm_head` to active option token IDs is a zero-loss optimization!
     - Decide the exact scope of Gate `B2b` (always include the fused Triton image-prep kernel; optionally add a second Triton kernel targeting the #1 GPU bottleneck found in `B1`, e.g., ViT INT8 attention or fused PLE/logit-gather, only if the data predicts ≥ 1.25× stage speedup).

#### Exit Criteria (Gate B1)
- [ ] Parsed `nsys` stage breakdown (`S1`–`S7`), GPU idle gap %, and top-kernel table committed in `artifacts/b1/` (`rtx3090_server`).
- [ ] `ncu` kernel metrics (DRAM bytes + compute utilization) recorded in `artifacts/b1/` (or explicitly logged as permission-blocked for owner action).
- [ ] `docs/adr/0002-server-optimization-plan.md` committed with evidence-backed predictions for Gate `B2`.

---

### Gate B2 — Server GPU Optimization on RTX 3090 (Ampere SM 8.6): `W4A16` (Marlin) + Custom Triton Kernel(s)

#### Objective
Deliver and benchmark a high-throughput, low-VRAM server path tailored to Ampere SM 8.6 (strictly avoiding nonexistent native FP8) plus a verified custom OpenAI Triton preprocessing kernel (and optional profiler-driven second kernel).

#### Track B2a — Quantized Single-Pass Server Engine (`W4A16` AWQ/GPTQ + Marlin)
1. **Quantization Engineering for Gemma 4 E4B (`src/basal_opt/quant/`):**
   - Use **`cal_fit` ONLY** for calibration activations (e.g., 128–256 multimodal samples from `cal_fit` covering all decision types). Never touch `val_eval`.
   - Build a `W4A16` checkpoint compatible with **Marlin kernels** on Ampere SM 8.6 (via `llm-compressor` / `AutoAWQ` / `GPTQModel` → served in `vLLM` or compiled PyTorch Marlin runner).
   - **Agent Analysis Slot (Gemma 4 E4B Architecture Sensitivity):**
     - Carefully inspect which modules should be quantized to 4-bit vs preserved in `BF16`/`FP16`:
       - **Baseline recipe (`W4A16-safe`):** Quantize LLM transformer linear layers (`q/k/v/o_proj`, `gate/up/down_proj`) to `INT4` (`group_size=128`, symmetric for Marlin); keep Vision Tower (150M), multimodal projector, Per-Layer Embeddings (PLE), norms, and `lm_head` in `BF16`/`FP16`.
       - **Aggressive ablation (`W4A16-full` or `PLE-INT8`):** Measure how much VRAM is actually occupied by the ~3.5B PLE parameters vs the ~4.5B linear layers! Test whether quantizing PLE tables to `INT8`/`INT4` (or CPU-offloading/pinned-lookup if supported) saves critical VRAM with acceptable calibration drift — or whether it wrecks logit fidelity.
       - **Optional Ampere comparison (`W8A8` INT8 SmoothQuant):** Since SM 8.6 has fast native `INT8` Tensor Cores (useful at high-batch `C = 32` prefill where GEMMs become compute-bound rather than weight-bandwidth-bound!), test `W8A8` if time permits and compare `BF16` vs `W8A8` vs `W4A16 Marlin` across `C = 1` (bandwidth-bound) and `C = 32` (compute-bound)!
2. **Single-Pass Serving Integration (`src/basal_opt/runners/vllm_runner.py`):**
   - Ensure the runner integrates cleanly with `basal`'s typed-decision contract (single forward pass, `max_tokens=1`, option-token logprob extraction — or direct `basal-serve --mode vllm` if upstream supports `W4A16` Marlin checkpoints seamlessly).
   - If `B1` revealed `lm_head` overhead over the ~262k vocab or batching stalls, test `torch.compile` / CUDA Graphs or option-sliced `lm_head` for the direct runner and compare against `vLLM`.
3. **Rule-1 Server Benchmarks (`artifacts/b2/server/`):**
   - Like-for-like matrix on RTX 3090 (`C ∈ {1, 8, 32}`, ≥ 20 warmup, ≥ 200 timed, synchronized):
     - `E0`: `BF16` eager (`basal-serve --media on --mode eager`)
     - `E1`: `BF16` optimized engine (`vLLM` / compiled)
     - `E2`: `W4A16` Marlin (`vLLM` / Marlin runner)
     - *(Optional `E3`)*: `W8A8` INT8 (if `B1` shows `C=32` is strongly compute-bound)
   - Report `p50`, `p95`, `p99` ms, **decisions/s**, and peak VRAM (MB & % reduction vs `E0`).

#### Track B2b — Custom OpenAI Triton Kernel(s) (`src/basal_opt/kernels/`)
1. **Required Kernel — Fused GPU Multimodal Image Preprocessing (`gemma4_image_prep.py`):**
   - **Reference contract:** Inspect the exact Gemma 4 E4B `AutoImageProcessor` math (resize interpolation mode, antialiasing, aspect-ratio/patching grid, rescale factor, mean/std normalization, output dtype/layout).
   - **Pipeline design:** Decode compressed images (multi-threaded CPU decode for PNG/JPEG or `torchvision.io.decode_jpeg` on GPU for JPEG-only batches — document decode split honestly!) → upload compact `uint8` RGB bytes to GPU → run a **single fused OpenAI Triton kernel** (or documented 2-pass kernel if separable bicubic requires it) performing resize/pad + normalize + patch-layout + `BF16`/`FP16` cast in one pass over VRAM.
   - **Verification:**
     - **Numerical parity (`tests/test_triton_prep_parity.py`):** Run on 100% of `val_eval` images against the Hugging Face Gemma 4 image processor reference. Requirement: **`max_abs_error ≤ 1e-3`** and identical patch/grid shapes (never widen `atol` to hide interpolation mismatches).
     - **Timing (Rule 1):** Compare full image batch preparation (`decode + prep + HtoD`) at `B = 8` and `B = 32` against the CPU/HF reference (`≥ 20` warmup, `≥ 200` timed, synchronized).
     - **Memory traffic (`ncu`):** Compare `dram__bytes_read.sum + dram__bytes_write.sum` (+ counted HtoD bytes) for the fused Triton path vs the reference path on a batch of 8 images.
2. **Optional Profiler-Driven 2nd Kernel (Agent Discretion from Gate `B1`):**
   - Only build if `B1` shows a single GPU op consuming ≥ 20% of steady-state request time with clear headroom on SM 8.6 (examples: INT8 `Q·Kᵀ` / FP16 `P·V` Triton attention for the Gemma 4 ViT encoder, or a fused Triton option-logit gather + temperature scaling + calibrated softmax kernel).
   - Must follow the exact same parity (`Rule 2`) + `nsys`/`ncu` verification standard.

#### Exit Criteria (Gate B2)
- [ ] **B2a:** `W4A16` Marlin benchmarked at `C ∈ {1, 8, 32}` vs `E0` (`BF16` eager) and `E1` (`BF16` vLLM). Target: **≥ 2.0× throughput (decisions/s) or latency speedup** vs `E0` and **≥ 35% peak VRAM reduction** (if any target misses, document exact measured figures and bottleneck reason).
- [ ] **B2b:** Fused Triton image-prep kernel passes `max_abs_error ≤ 1e-3` on 100% of `val_eval` images, achieves **≥ 3.0× batch prep speedup** (`B = 8`, with `B = 32` also reported), and proves **lower GPU DRAM traffic in `ncu`**.
- [ ] All `artifacts/b2/` JSON files include complete provenance metadata and `"platform": "rtx3090_server"`.

---

### Gate B3 — Quantization vs. Probability Calibration (`ECE` / Brier / Certified Thresholds) & Recalibration Study

#### Objective
Rigorously test **Hypothesis H3** — the core scientific differentiator of this project. Measure how quantization perturbs `basal`'s calibrated decision probabilities and whether lightweight post-quantization recalibration (without retraining weights) restores production-grade confidence guarantees.

#### Tasks
1. **Quantization Calibration Audit (Raw vs. Stock `CALIBRATION.json`):**
   - For every server model variant (`E0 BF16`, `E1 vLLM BF16`, `E2 W4A16-safe`, plus any `W4A16-full` / `W8A8` ablations from B2a), collect raw option logits on **both `cal_fit` and `val_eval`**.
   - Evaluate on `val_eval` using the **stock upstream `CALIBRATION.json`**:
     - Top-1 Accuracy & Macro-F1 (overall and per decision type: `choice`, `yes/no`, `score`, `multi`)
     - Uniform ECE (15 bins) and Adaptive ECE (15 bins)
     - Brier Score and NLL
     - **Certified-threshold triage audit:** Empirical error rate and coverage at the stock 1% and 5% max-error thresholds (specifically checking for *silent safety violations*, e.g., a 5% threshold experiencing 9% actual error after INT4 quantization!).
     - Logit-space drift vs `E0 BF16`: max abs error, RMSE, `D_KL(P_bf16 || P_quant)`, and argmax flip rate.
2. **Post-Quantization Recalibration (`src/basal_opt/calibration/`):**
   - Implement a clean, deterministic `basal-opt recalibrate` tool that takes `cal_fit` raw logits + ground-truth labels and outputs a drop-in **`CALIBRATION.<backend>.json`** compatible with `basal-serve`:
     - **Method 1 (Stock `basal` schema — Scalar Temperature Scaling):** Optimize per-(decision-type, option-count-bucket) temperature $T_{t,b} > 0$ by minimizing NLL on `cal_fit` (L-BFGS / Brent's method with strict convergence checks), then recompute certified 1% and 5% max-error confidence thresholds on `cal_fit` (using Clopper-Pearson / binomial upper confidence bounds or split-conformal calibration if helpful — document exact threshold estimation math!).
     - **Agent Analysis Slot (Diagnostic & Advanced Mitigation):**
       - Inspect *how* quantization shifts logits: is it purely a scale/temperature contraction/expansion (recoverable by scalar $T$), or does quantization introduce option-index bias, tail heavy-skew, or vision-vs-text calibration divergence?
       - If scalar temperature scaling alone fails to recover `ECE` within `+0.01` of `BF16` or fails to control certified-threshold error rates, investigate and compare:
         1. Affine / Platt / temperature+bias scaling,
         2. Keeping sensitive layers (`lm_head`, ViT, or PLE) in `BF16`/`FP16` (linking back to B2a layer ablation),
         3. Image-resolution-conditioned or entropy-aware threshold recalibration.
       - Record findings and chosen calibration recipe in `docs/adr/0004-post-quant-calibration.md`.
3. **Bootstrap Statistical Significance & Visual Artifacts (`artifacts/b3/`):**
   - Re-evaluate all quantized variants on frozen `val_eval` with their freshly fitted `CALIBRATION.<backend>.json`.
   - Compute 1,000-sample paired bootstrap 95% CIs for `ΔAccuracy`, `ΔECE_uniform`, `ΔECE_adaptive`, `ΔBrier`, `ΔNLL`, and `ΔError@5%Threshold`.
   - Generate publication-grade plots (saved as PNG/SVG in `artifacts/b3/plots/`):
     - Reliability diagrams (`BF16` vs `W4A16 stock` vs `W4A16 recalibrated`),
     - Risk-Coverage curves (selective classification error vs auto-accept coverage),
     - Logit difference distribution & per-layer sensitivity table.
   - *(Note: After Gate `B4` produces physical Jetson `INT4` logits on `cal_fit` and `val_eval`, append the Jetson row to the exact same B3 evaluation table and plots so server and edge are directly comparable!)*

#### Exit Criteria (Gate B3)
- [ ] Complete `val_eval` table (with 95% bootstrap CIs) for `BF16` vs quantized stock vs quantized recalibrated committed in `artifacts/b3/`.
- [ ] `CALIBRATION.<backend>.json` generated strictly from `cal_fit` and validated against `basal-serve` schema.
- [ ] Criterion check: **Top-1 degradation `< 1.0%`** vs `BF16`, and **recalibrated ECE within `≤ +0.01` absolute** of `BF16` with certified-threshold empirical error rates back in bounds (or root-cause + mitigation documented in ADR-0004 if a specific aggressive quantization recipe breaks irreparably).
- [ ] Reliability diagrams and risk-coverage plots generated by script (never hand-edited).

---

### Gate B4 — Physical Edge Deployment & Soak Test on Jetson Orin NX 16 GB (`jetson_edge_verified`)

#### Objective
Bring `basal-omni-mini` (`Gemma 4 E4B`) onto the physical ARM64 edge hardware (Seeed reComputer Industrial J4012, Jetson Orin NX 16 GB, JetPack 6.2 / L4T 36.4.3, CUDA 12.6, TensorRT 10.3, **`40W` power mode**), eliminate redundant unified-memory copies, verify sustained thermal/memory stability, and measure real on-device calibration quality.

#### Tasks
1. **Jetson Runtime Feasibility & Selection (`docs/adr/0003-jetson-edge-runtime.md`):**
   - **Primary target: NVIDIA `TensorRT-Edge-LLM` (`INT4` AWQ / W4A16)** — export Gemma 4 E4B multimodal components (ViT encoder + LLM prefill + PLE) on the x86_64 host, compile `.engine` files directly on the physical Jetson Orin NX (SM 8.7, TRT 10.3), and expose a single-forward-pass C++ or thin Python/ctypes hook returning raw option logits (skipping autoregressive decode completely!).
   - **Agent Analysis & Fallback Protocol:**
     - Check early (first 1–2 hours of B4) whether `TensorRT-Edge-LLM` under JetPack 6.2 / TRT 10.3 supports the exact pinned `basal-omni-mini` Gemma 4 E4B checkpoint (including PLE + ViT + single-pass raw logit extraction).
     - If a genuine upstream blocker exists (e.g., missing TRT 10.3 plugin for a Gemma 4 E4B op, or C++ runtime does not expose prefill logits cleanly without major C++ surgery), document the exact error trace in `docs/adr/0003-jetson-edge-runtime.md` and pivot to the best verified ARM64 alternative:
       1. `TensorRT` custom ViT engine + `llama.cpp` CUDA ARM64 (`Q4_K_M` / `Q4_0` with raw logit extraction & mmproj), OR
       2. `vLLM` ARM64 (`W4A16` Marlin on SM 8.7), OR
       3. `TensorRT-LLM` ARM64 build.
     - Whichever engine is selected MUST execute on the physical Jetson Orin NX GPU (SM 8.7) and emit exact raw option logits for `val_eval`.
2. **Zero-Copy Unified Memory Input Path:**
   - On Jetson Orin NX's 16 GB Unified Memory, avoid unnecessary `NumPy → CPU copy → cudaMemcpy HtoD` bounces when feeding camera/image frames into the vision encoder:
     - Use CUDA mapped pinned memory (`cudaHostAllocMapped`) / zero-copy GPU tensor handoff / `DLPack` (and reuse the fused GPU preprocessing logic where supported on ARM64 SM 8.7).
   - Verify with **`nsys` on the physical Jetson** (`profiling/jetson_nsys.sh`) that redundant `HtoD`/`DtoH` copies are eliminated compared to a naive OpenCV/NumPy host loop, and log ARM CPU core utilization delta.
3. **Physical Jetson Benchmarks (`artifacts/b4/`, `"platform": "jetson_edge_verified"`):**
   - Confirm power mode before every run (`nvpmodel -q` must report **`40W`**, id 4; record `jetson_clocks` state if applicable; **never** use `MAXN_SUPER`).
   - **Latency (Rule 1):** `≥ 20` warmup, `≥ 200` timed single-pass multimodal decisions at `B = 1` (real-time edge robotics / System 2 mode) and `B = 4` (micro-batch mode), reporting `p50`, `p95`, `p99` ms and decisions/s.
   - **Unified RAM Budget:** Measure peak total system + GPU memory via `tegrastats` and `/proc/meminfo` (target model footprint **`≤ 4.5 GB`**, leaving ample headroom within 16 GB Unified RAM for concurrent real-time 3D perception pipelines).
   - **30-Minute Sustained Thermal & Memory Soak Test (`profiling/jetson_soak.sh`):**
     - Run continuous single-pass multimodal decisions for **30 minutes** (at realistic edge duty cycle, e.g., 5 Hz continuous or max sustained rate — record exact rate) while logging `tegrastats --interval 1000`.
     - Parse `tegrastats` logs to verify:
       - Zero thermal throttling (GPU clock stays stable at `40W` envelope; GPU/SoC temperature stays safely below throttle threshold),
       - Zero memory leak (RAM usage at minute 30 ≈ minute 2, slope ≈ 0 MB/min),
       - Steady latency across the entire 30-minute window (last 5 min `p99` vs first 5 min `p99`).
4. **Close the Calibration Loop on Physical Jetson Logits:**
   - Run frozen `cal_fit` and `val_eval` through the physical Jetson engine, save logits, fit `CALIBRATION.jetson_int4.json` strictly on `cal_fit`, and evaluate `val_eval` accuracy, ECE, Brier, NLL, and certified-threshold error rates (appending to `artifacts/b3/` and `artifacts/b4/`).

#### Exit Criteria (Gate B4)
- [ ] Physical Jetson Orin NX (`40W` mode) run emits `"platform": "jetson_edge_verified"` with full JetPack/L4T/CUDA/TRT/power-mode provenance.
- [ ] `nsys` trace on Jetson confirms zero-copy input path without redundant host↔device copies.
- [ ] Rule-1 latency (`B = 1`, `B = 4`) and peak unified RAM (target `≤ 4.5 GB` model footprint) recorded.
- [ ] 30-minute `tegrastats` soak test passes with **zero thermal throttling** and **zero memory growth**.
- [ ] Physical Jetson `val_eval` accuracy (`< 1.5%` drop vs `BF16` server reference) and recalibrated ECE verified and recorded.

---

### Gate B5 — Reproducible Cross-Platform Summary & Upstream Package

#### Objective
Consolidate all silicon-verified artifacts into a clean, reproducible engineering report and upstream-ready contribution package.

#### Tasks
1. **Cross-Platform Summary Generator (`artifacts/summary/`):**
   - Scripted aggregation (`basal-opt report`) producing `summary.json` and `report.md` with a single comparable master table across all verified configurations:
     - Platform (`rtx3090_server` vs `jetson_edge_verified`), Power Mode, Engine & Precision, Concurrency/Batch, `p50`/`p95`/`p99` (ms), Decisions/s, Peak VRAM/Unified RAM (GB), Top-1 Accuracy, Uniform/Adaptive ECE (Stock vs Recalibrated), Brier, NLL, Empirical Error @ 5% Certified Threshold.
2. **Upstream Contribution Draft (`docs/upstream-pr-notes.md`):**
   - Concise, strictly technical summary structured for `rkinas/basal` maintainers/community:
     - `nsys`/`ncu` multimodal single-pass bottleneck breakdown on Ampere,
     - Fused Triton preprocessing kernel & `W4A16` Marlin findings,
     - Quantization calibration drift (`ECE`) findings + `basal-recalibrate` workflow for `CALIBRATION.<quant>.json`,
     - Physical Jetson Orin NX 16 GB (`40W`) edge benchmarks.
3. **Final Verification Sweep:**
   - Run `uv run ruff format --check .`, `uv run ruff check .`, `uv run mypy`, `uv run pytest` (CPU suite + marked GPU/Jetson verification checks).
   - Verify no private/non-public references exist anywhere in the repo.

#### Exit Criteria (Gate B5)
- [ ] `artifacts/summary/report.md` and `summary.json` generated purely from Gate `B0`–`B4` artifacts.
- [ ] `docs/upstream-pr-notes.md` written and verified against actual measured numbers (zero unverified claims).
- [ ] All code quality gates (`ruff`, `mypy`, `pytest`) pass cleanly.

---

## 3. Risks, Failure Modes & Mitigations

| Risk | Likelihood | Impact | Concrete Mitigation / Stop Rule |
| :--- | :--- | :--- | :--- |
| **`basal-omni-2.0-mini-preview` two-way reading** breaks standard causal-mask assumptions in `vLLM` or `TensorRT-Edge-LLM`. | Medium–High | High | Audit at Gate `B0` first. If `2.0` requires unsupported bidirectional attention masks, pin `basal-omni-1.0-mini` as primary and document `2.0` compatibility findings in ADR-0001. |
| **Gemma 4 E4B Per-Layer Embeddings (PLE)** dominate VRAM even after 4-bit linear quantization, capping VRAM reduction below 35%. | Medium | Medium | Measure exact parameter-group VRAM breakdown in `B1`/`B2a`. Test PLE `INT8`/offload ablation; report true physics honestly if PLE limits total VRAM savings. |
| **Upstream `basal-serve` already supports `--mode vllm --media on`** with decent speed, shrinking the gap vs `E0`. | Medium | Low | Always benchmark both `E0` (`BF16` eager) and `E1` (`BF16` vLLM) in `B0`/`B2` so both raw and engine-adjusted gains of `W4A16` + Triton are completely transparent. |
| **Benchmark too easy (`BF16` accuracy > 97%)**, making `ECE` and certified-threshold drift unmeasurable. | Medium | High | Explicitly include borderline/ambiguous samples and multi-option buckets (8–16 options) in `B0`; verify `BF16` accuracy is in the ~75–90% sweet spot before freezing `basal-mm-v1.lock.json`. |
| **`ncu` blocked by `RmProfilingAdminOnly=1`** on workstation. | Low–Medium | Low | Check permissions in `B1`; if blocked, report cleanly and request owner approval rather than circumventing. |
| **`TensorRT-Edge-LLM` on JetPack 6.2 / TRT 10.3** lacks an op or prefill-logit API for Gemma 4 E4B. | Medium | Medium | Time-box initial TRT-Edge-LLM bring-up; if blocked by upstream runtime support, record exact error in ADR-0003 and execute verified fallback (`llama.cpp` CUDA ARM64 or `vLLM` ARM64) on the physical Jetson. |
| **Scalar temperature scaling does not fix INT4 calibration** (e.g., non-monotonic distortion or option bias). | Low–Medium | Positive (interesting finding!) | Diagnose logit scatter vs `BF16`, test selective FP16 protection (`lm_head`/ViT/PLE) or affine scaling on `cal_fit`, and document in ADR-0004. |

---

## 4. Guidance for GPT 6.2 Sol (How to Run This Plan Well)

1. **Let silicon measurements steer implementation.** Just as real profiling often reveals surprises (e.g., `lm_head` over 262k vocab or ViT attention dominating over image resize), treat Gate `B1` as a genuine discovery phase, not a formality.
2. **Keep every slice small, tested, and committed with its evidence.** Land Gate `B0` (tests + frozen dataset + baseline) completely before touching quantizers or kernels.
3. **Never conflate `cal_fit` and `val_eval`.** Treat `val_eval` as read-only test data for reporting; all temperature optimization, threshold estimation, and AWQ/GPTQ activation calibration belong strictly on `cal_fit`.
4. **Prefer upstream compatibility where clean, direct harnesses where exact.** If `basal-serve` HTTP overhead obscures GPU kernel timings, measure *both* the direct synchronized GPU runner (for kernel/quantization physics) and end-to-end serving (for realistic concurrency `C = 1, 8, 32`).
5. **Log every surprise in the Decision Log below** as soon as it happens so nothing is lost between sessions.

---

## Decision log

- 2026-11-30 decision: Initialized `basal-omni-inference-opt` as a standalone, self-contained project with Gates `B0`–`B5`, two-split calibration hygiene (`cal_fit` vs `val_eval`), Ampere SM 8.6 (`W4A16` Marlin + Triton, no FP8) server scope, and physical Jetson Orin NX 16 GB (`40W` mode) edge scope.
- 2026-11-30 deviation: Begin the independent B1 HTTP profiling slice with B0 direct batching recorded as missed, rather than delaying the verified C = 1 and C = 32 serving traces (B1 HTTP executes B = 1; the direct B = 8 and B = 32 parity and timing requirements remain open at the original limits). See [B0 evidence](../artifacts/b0/v2/README.md) and the [B1 capture spec](specs/b1-http-profiling.md).
