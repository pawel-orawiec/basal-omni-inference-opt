# B4 — Physical Jetson edge deployment, option scores, calibration and soak

Gate B4 of the [roadmap](../roadmap.md), executing [IMPLEMENTATION_PLAN Gate B4](../IMPLEMENTATION_PLAN.md#gate-b4--physical-edge-deployment--soak-test-on-jetson-orin-nx-16-gb-jetson_edge_verified). The runtime choice and any blockers are recorded in [ADR-0003](../adr/0003-jetson-edge-runtime.md).

## Platform

- Seeed reComputer Industrial J4012: Jetson Orin NX 16 GB, SM 8.7, JetPack 6.2 (L4T 36.4.3), CUDA 12.6, TensorRT 10.3, cuDNN 9.3.
- Power mode `40W` (`nvpmodel` id 4), checked and recorded before every run. `MAXN_SUPER` is never used. No change to `nvpmodel`, `jetson_clocks` or fan settings.
- Everything runs in user space under `~/basal-b4` on the board: `uv`, a Python 3.10 environment, and cmake and ninja from PyPI. No `sudo` and no `apt`.
- The workstation exports and repacks in a separate environment, `/data/basal-omni-inference-opt/venv-edgellm`. The frozen B0–B3 environments are not touched.

## Runtime

TensorRT-Edge-LLM **0.10.0** (git `71dd1bae032e70771265917ec74d3ff4cad07a10`, Apache-2.0). This is the last release that lists Jetson Orin on JetPack 6.2 / CUDA 12.6, at the "compatible" level. Flow:

1. On x86: export the checkpoint to ONNX (`llm/`, `visual/`) with `tensorrt-edgellm-export`.
2. On the board: build TensorRT engines with `llm_build` and `visual_build`.
3. On the board: run one prefill per decision and read the option scores.

## 4-bit weights

The Jetson engine uses the **B2 W4A16 GPTQ weights** (int4, symmetric, group 128, fitted on `cal_fit` only; `artifacts/b2/w4a16_build_gptq.json`). They are repacked losslessly from the compressed-tensors layout into the AutoGPTQ layout that the runtime loads (`benchmarks/scripts/repack_w4a16_gptq.py`, `src/basal_opt/quant/gptq_layout.py`). The repack checks:

- every layer's 4-bit codes against compressed-tensors' own unpacking and the runtime's own GPTQ unpacking;
- every scale for an exact BF16 → FP16 round trip;
- that the runtime reads the result as `int4_gptq` with zero point 8 and excludes no quantized layer.

The vision tower, the per-layer input gates and projections, the embedding tables and `lm_head` stay unquantized, as in B2.

## Option scores

One prefill per decision, no decode. The readout must give a score for every option token from the same pass. The softmax over option scores is invariant to a per-sample constant, so option log-probabilities and option logits give the same calibrated probabilities (as in B3).

## Measurement rules

- Rule 1 latency: ≥ 20 warmup and ≥ 200 timed decisions at B = 1 and B = 4, with synchronized timing; report p50, p95, p99 and decisions/s.
- Memory: peak unified memory from `tegrastats` and `/proc/meminfo`, with the idle baseline recorded. The target is a model footprint of ≤ 4.5 GB.
- Soak (owner-approved thresholds): 30 minutes at the highest sustained rate, with `tegrastats --interval 1000`:
  - GPU clock never below the 40W cap while busy, and no throttle event;
  - memory slope ≤ 1 MB/min (fitted over minutes 2–30) and ≤ 30 MB growth in total;
  - p99 of the last 5 minutes within 10% of the first 5 minutes.
- Calibration: score all 500 `cal_fit` and 800 `val_eval` decisions on the board. Fit `CALIBRATION.jetson_int4.json` on `cal_fit` only with the B3 tool, then add the Jetson row to the B3 tables under the stock and refitted calibration. Criterion: Top-1 drop < 1.5 pp against the BF16 server.
- Every artifact produced on the board records `"platform": "jetson_edge_verified"` (guarded by `require_platform_architecture`), with L4T, CUDA, TensorRT, power mode, the engine files' SHA-256 and the reproduction command.

## Decision log

- 2026-12-01 decision: pin TensorRT-Edge-LLM 0.10.0 on JetPack 6.2, with no reflash (owner-approved brief). Release 0.10.1 and later require JetPack 7.2 / CUDA 13.
- 2026-12-01 finding: 0.10.0 ships prebuilt CuTe DSL kernels for sm_87 only for CUDA 13. Generated them on the board for CUDA 12 with the release's own `kernelSrcs/build_cutedsl.py --gpu_arch sm_87 --arch aarch64 --kernels fmha,int4_fp16_gemm` (the cutlass-dsl backend reports CUDA 12.9 and relies on the 12.6 driver's minor-version compatibility). FMHA-v2 is the context and ViT attention on sm_87; `int4_fp16_gemm` is the W4A16 GEMM.
- 2026-12-01 finding: `cuda-python==12.6.2.post1` conflicts with cutlass-dsl (needs ≥ 12.8); used `cuda-python>=12.8,<13` (12.9.10) in the board environment.
- 2026-12-01 finding: the runtime's activations are FP16, not BF16 (`_require_fp16_input`); Gemma 4 MLP intermediates are clamped to ±2048 before the FP16 down projection. Expect small numerical differences from the BF16 server beyond the 4-bit weights.
- 2026-12-01 finding: the runtime loads the whole per-layer embedding table (262144 × 10752) to the GPU in FP16/BF16 (`Gemma4EmbeddingPreprocessor`), i.e. 5.6 GB of unified memory. `--fp8-embedding` covers only the main embedding table. Without a patch, the 4.5 GB footprint target will be missed.
- 2026-12-01 finding: the runtime reads INT4 GPTQ only with `quant_method: gptq` (AutoGPTQ layout). The B2 compressed-tensors `pack-quantized` checkpoint has no `quant_algo` and would load as unquantized.
- 2026-12-01 deviation: the brief says the Jetson 4-bit model is built "with the runtime's own quantizer". Instead the B2 GPTQ weights (fitted on `cal_fit` only) are repacked losslessly into the runtime's GPTQ layout. Why: the same weights as B3's E2 row make the Jetson row a like-for-like check of engine and GPU differences, not of a second quantizer. The brief's autonomy section lets the agent choose the 4-bit recipe on calibration data only. Fallback if the GPTQ path fails: the runtime's `int4_awq` quantizer with a `cal_fit`-only calibration set.
- 2026-12-01 finding: the repack is exact. All 258 layers have identical codes under compressed-tensors' and Edge-LLM's own unpacking, and every scale is exact in FP16. Edge-LLM reads the result as `int4_gptq` with zero point 8 and excludes none of the 258 layers (its 835 excluded modules are the vision and audio towers, norms, the per-layer gates and projections, and `lm_head`). Record: `artifacts/b4/w4a16_repack_autogptq.json`.
- 2026-12-01 decision: the option readout uses the runtime's reduced output vocabulary (`--reduced-vocab-dir`). The engine's LM head is cut to basal's 255 format-2 option codes (`benchmarks/scripts/build_vocab_map.py`, entry k = code k), computed from a neutral probe prompt with `basal.prompt.letter_ids` and checked against all 500 `cal_fit` golden option IDs. Why: a softmax over a decision's first n entries equals the softmax over its options in the full vocabulary, so the readout is exact, and the FP16 LM-head GEMM shrinks from 262144 to 255 rows. The input embedding table keeps the full vocabulary.
- 2026-12-01 decision: runtime patch `patches/trt-edgellm-0.10.0/0001-logprobs-top-k-256.patch` raises `kMaxLogprobsK` from 50 to 256, so one request returns the log-probability of every code (decisions have up to 255 options). The top-K kernel is correct at K equal to the vocabulary size (one 256-thread block covers the 255 entries; other lanes return `-FLT_MAX` sentinels). The runner still checks every response: the IDs returned are exactly the map, and their probabilities sum to 1.
- 2026-12-01 finding: the first export failed in transformers 5.14.1 (pinned exactly by Edge-LLM 0.10.0), with `AmbiguousGlobalPerLayerAttributeError: 'head_dim' is a per-layer attribute`. The basal snapshot's config, written by a newer transformers, stores the full-attention head size as `text_config.per_layer_config` (head_dim 512 on layers 5, 11, …, 41); 5.14.1 cannot validate that, and Edge-LLM reads `global_head_dim` (it would see 0).
- 2026-12-01 decision: the repack writes the config with `per_layer_config` folded back into `global_head_dim: 512` (`src/basal_opt/quant/config_compat.py`). It is the exact inverse of transformers 5.17's own conversion: parsed by 5.17, the translated text config equals the original in every key. The repack output was regenerated with this change; the weights are unchanged.
- 2026-12-01 decision: the board receives frozen model inputs, not raw records (`benchmarks/scripts/prepare_jetson_inputs.py`, record `artifacts/b4/jetson_inputs.json`). For each decision, the eager server's own path renders the prompt (split at its single image placeholder) and resizes the image. The processor's resized image is stored as a PNG, which re-patchifies exactly to the server's `pixel_values`. The runtime is fed that image with `do_resize: false`, because its GPU resize (Catmull-Rom, float) differs from the processor's (torchvision bicubic, antialiased, uint8). Both platforms therefore see identical pixels. Labels are not written.
- 2026-12-01 decision: engines are built for at most 512 input tokens (the longest prompt is 433, including 264 image tokens), a KV capacity of 1024, at most 4 requests per batch, 280 image tokens per image (basal's `max_soft_tokens`) and 1120 per batch (`benchmarks/scripts/build_jetson_engines.py`).
- 2026-12-01 decision: CPU-side computations on the workstation from Jetson scores (parity, refit, scoring) record `platform: rtx3090_server`, where they ran, and the archive's `scores_platform: jetson_edge_verified`. Why: `jetson_edge_verified` is never emitted off the board; the scores themselves come from records written on the board.
- 2026-12-01 decision: timed runs use the runtime's Python binding (`-DBUILD_PYTHON_BINDINGS=ON`, pybind11 2.13.6 in the board environment). `LLMRuntime.handle_request` ends with `cudaStreamSynchronize` before it returns the log-probabilities, so host time around it is synchronized (Rule 1). Images are decoded once before timing.
- 2026-12-01 finding: the first 20-decision runtime check ran end to end but failed parity. Against E0 the mean KL was 0.54 with 11 of 20 top-1 flips, while E2 (the same GPTQ weights on vLLM) is at 0.006 and 1 of 20. Jetson distributions were much flatter (`score` decisions near uniform). Excluded causes: image pixels (the runtime's normalization is `x/255` with mean 0 and std 1, like the processor), image attention (E4B's config and the export both use causal attention over image tokens), and the code readout (exact map, probabilities sum to 1 within 2e-7). Found: every prompt had one token more than the reference.
- 2026-12-01 finding: TensorRT-Edge-LLM 0.10.0's BPE tokenizer mis-encodes Gemma's merge-priority vocabulary. It splits " answer" (one token, 3890) into " an" + "swer" in all prompts. Cause: after a merge, `TokenEncoder::bytePairEncode` recomputes the left neighbour's pair with `getMergedRank(i - 1)`, which keys the pair as (left neighbour + old part, next part) instead of (left neighbour, merged part). Tiktoken-style tokenizers look up only the concatenation, so they are unaffected; split-keyed merge priorities miss valid merges.
- 2026-12-01 decision: runtime patch `patches/trt-edgellm-0.10.0/0002-bpe-left-neighbour-merge-priority.patch` keys the left neighbour's pair at the correct split. For tiktoken-style tokenizers the lookup is unchanged. `benchmarks/scripts/check_jetson_tokens.py` (with `benchmarks/jetson/encode_prompts.cpp`) verifies, on the board, that the runtime's tokenizer plus its image expansion reproduces the processor's `input_ids` for every frozen decision. The runner also checks each response's prompt token count.
- 2026-12-01 finding: with the tokenizer fixed (1300 of 1300 frozen prompts tokenized exactly), the 20-decision check was unchanged: the tokenizer bug was real but not the cause of the flat scores. Text-only prompts stayed close to the 16-bit reference, so the fault was on the image path. The runtime's own vision model, run eagerly on the workstation with inputs built exactly as its C++ code builds them (patch order, (x, y) positions, 2-D rotary angles, pooling matrix), matches the reference vision tower on decision 0: cosine 0.99992 mean, 0.9975 minimum over 256 soft tokens. That clears the vision encoder.
- 2026-12-01 finding: TensorRT-Edge-LLM 0.10.0 zero-fills the per-layer (PLE) token-identity embedding at image placeholders. The reference model (`Gemma4Model.forward`) first replaces multimodal positions with `pad_token_id` (0) and looks that row up. The pad row is not zero (norm 6.37 before the √256 scale), so the runtime fed all 42 layers a different per-layer input at every image position (256 of ~330 prompt tokens).
- 2026-12-01 decision: runtime patch `patches/trt-edgellm-0.10.0/0003-ple-pad-row-for-multimodal-placeholders.patch` gathers the pad token's PLE row for image and audio placeholders. The runtime reads `pad_token_id` from the engine config, defaulting to 0: PLE models are Gemma-family, and the exported config omits the field. -1 restores the old zero-fill, which the kernel unit test keeps. The patch is runtime-only; the engines are not rebuilt. With it, the 20-decision check passes: Jetson vs E2 (same weights) mean KL 0.0004, 0 of 20 flips; Jetson vs E0 KL 0.0052, 1 of 20 flips (E2 vs E0: 0.0058, 1 of 20).
