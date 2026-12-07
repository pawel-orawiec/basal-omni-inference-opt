# Upstream notes for basal (draft)

**Status: draft, not sent.** These notes are written for `rkinas/basal` maintainers and are kept here until the repository owner decides whether and how to share them. Nothing in them has been filed as an issue or pull request.

### Upstream status (checked 2026-12-07)
- Claim: section 1 — `basal/engine.py` turns off the flash, memory-efficient and cuDNN SDPA kernels for every Gemma 4 model, so the vision tower runs the FP32 math kernel — made on `rkinas/basal@v2.8.1` (`50ce799`)
- Newest release checked: `v3.0.3` (2026-12-03); default branch `main` at `c8fae49` (2026-12-03)
- Verdict: **NEW**
- Evidence: `basal/engine.py@v3.0.3` lines 245–251 and the same lines on `main`: in the `elif is_gemma4(self.model):` branch `enable_flash_sdp(False)`, `enable_mem_efficient_sdp(False)`, `enable_cudnn_sdp(False)`, unconditionally (the torch ≥ 2.14.1 escape in `eager_sdpa_kernels`, lines 80–92, only changes the transformers-forward kernel list, not these switches). `basal/gemma4.py@main` lines 26–35: the `--eager-attn` plan lets the decoder layers choose the memory-efficient kernel; nothing in `gemma4.py` or `engine.py` treats `vision_tower` attention. No issue or PR found for "vision tower", "SDPA", "memory-efficient", "191937", "math kernel", "get_image_features" (open or closed).
- Contribution path: outside PRs are merged (e.g. #52, #60, #87, #89, #94 by outside authors); `CONTRIBUTING.md` lists contributors by PR and has each PR add its release-notes entry.
- Caveat: the 2× was measured on 2.8.1 with torch 2.11 and the transformers forward; re-measure on 3.0.3 (default `--eager-forward basal`) before sending.
- Re-check before publishing if older than 30 days.

Scope: basal 2.8.1 at commit `50ce7997520b336e214d6f916aa3e0e4ed83cdc7` with `Remek/basal-omni-1.0-mini` at revision `7aa563b413674ddf2418ff85395aff74a12128d3` ([ADR-0001](adr/0001-target-model-and-upstream-pin.md), [software record](../artifacts/b2/e0v_eval.json)), eager BF16 on one RTX 3090 (Ampere SM 8.6, torch 2.11.0+cu128) and, for the edge section, a Jetson Orin NX 16 GB in 40W mode. Every number below links to the committed evidence it comes from; `tests/test_upstream_notes.py` checks each one against those files.

## 1. Gemma 4 vision tower: the memory-efficient SDPA kernel is safe and much faster

**What upstream does.** In `basal/engine.py` (eager backend), any Gemma 4 model disables the flash, memory-efficient and cuDNN SDPA kernels for the whole process. The reason is `pytorch/pytorch#191937`: the memory-efficient kernel returns wrong attention for keys and values expanded from fewer KV heads. The decoder needs this. The vision tower does not: it has as many KV heads as query heads, so it never produces the expanded layout. It still falls back to the math kernel, which upcasts to FP32 and writes the full score matrix in each layer.

**What it costs.**

- The vision encoder is 68.840% of eager GPU activity at C = 1 ([B1 traces](../artifacts/b1/README.md)).
- The math-attention chain (FP32 `sgemm`, mask add, `where`, `isneginf`, softmax, casts) takes about 70% of vision kernel time and moves about 57 GB of the vision stage's 73 GB of DRAM traffic per image ([B1 kernel counters](../artifacts/b1/README.md)).

**Suggested change.** Keep the restriction for the decoder and let the vision tower use the memory-efficient kernel in BF16. This repository does it without editing the package: `src/basal_opt/runners/vision_attention.py` wraps only `vision_tower.forward` in `sdpa_kernel([SDPBackend.EFFICIENT_ATTENTION])`. It refuses to run if the tower ever expands KV heads, is not on SDPA, or is not BF16.

**Measured effect** (B = 1, 64 `cal_fit` inputs for the [probe](../artifacts/b1/vision_sdpa_probe.json); all 800 `val_eval` decisions for [quality](../artifacts/b2/e0v_comparison.json)):

- Vision stage p50 falls from 116.50 to 41.85 ms, and the direct request p50 from 179.23 to 104.42 ms ([ADR-0002](adr/0002-server-optimization-plan.md), [probe](../artifacts/b1/vision_sdpa_probe.json)).
- Extra vision allocation falls from 729 MB to 62 MB ([ADR-0002](adr/0002-server-optimization-plan.md)).
- Against the BF16 math-kernel logits: centered-logit RMSE 0.0402, mean KL 4.17e-4, Top-1 76.125% → 76.000% ([B2 evidence](../artifacts/b2/README.md)).
- On one layer, the layer probe puts both kernels' errors against a float64 reference at the scale of BF16 rounding; the drift is consistent with BF16 rounding amplified through the model rather than a kernel error ([ADR-0002](adr/0002-server-optimization-plan.md)).

vLLM already runs this kernel for the vision tower (`fmha_cutlassF_bf16`).

## 2. `torch.compile` on the vision stage

With the change above, compiling `get_image_features` (mode `default`) fuses the vision RMSNorm, clamp, residual and cast chain.

- Vision stage p50 falls from 41.62 to 23.55 ms, with 302 kernel launches instead of 1,889 ([B2 evidence](../artifacts/b2/README.md), [probe](../artifacts/b2/vision_compile.json)).
- Served on all 800 `val_eval` decisions against the BF16 math-kernel reference: centered RMSE 0.0447, mean KL 6.49e-4, p99 KL 8.88e-3, Top-1 unchanged ([B2 evidence](../artifacts/b2/README.md)).
- A hand-written kernel for the remaining elementwise work would make the stage at most 1.03× faster, so none was written ([B2 evidence](../artifacts/b2/README.md)).

## 3. `--ple-offload on` with the two changes above

Upstream's own `--ple-offload on` keeps the per-layer embedding table in pinned host memory. Combined with sections 1 and 2, the eager server becomes this repository's default configuration ([ADR-0005](adr/0005-default-server-configuration.md)).

- Option logits are bit-identical to the same row without offload on all 800 `val_eval` decisions ([B2 evidence](../artifacts/b2/README.md)).
- Peak PyTorch allocation is 10,368,597,504 bytes, 37.8% below the upstream eager configuration ([B2 evidence](../artifacts/b2/README.md)).
- Throughput against the upstream eager configuration, median of 3 fresh-process runs over HTTP: 2.000× / 2.038× / 2.031× at C = 1 / 8 / 32 ([B2 evidence](../artifacts/b2/README.md)).
- Decisions/s: 10.90 / 11.29 / 11.21, against 5.45 / 5.54 / 5.52 for the upstream eager configuration ([summary](../artifacts/summary/summary.json)).

A spot re-run in a fresh clone reproduced this configuration's 800 `val_eval` logits byte for byte ([B5 evidence](../artifacts/b5/README.md)).

## 4. Calibration after 4-bit quantization: the stock file holds as well as for BF16

W4A16 (GPTQ fitted on this benchmark's `cal_fit` split, Marlin kernels, served by vLLM 0.31.0) was scored with the checkpoint's own `CALIBRATION.json` and with a per-row refit from upstream's own fitter on 500 `cal_fit` decisions ([ADR-0004](adr/0004-post-quant-calibration.md)).

- Under the stock file, W4A16 rows have a lower uniform ECE than BF16: 0.0406 and 0.0460 against 0.0557 ([B3 evidence](../artifacts/b3/README.md)).
- At the stock 5% certified threshold, W4A16 accepts 433 decisions at 4.62% error; BF16 accepts 449 at 6.24% ([B3 evidence](../artifacts/b3/README.md)).
- Refitted temperatures match BF16's for choice and are 7% lower for yes/no ([ADR-0004](adr/0004-post-quant-calibration.md)).
- A refit on 500 decisions lowers NLL and Brier but raises pooled ECE, and certifies only choice at 5%. Certifying 1% needs at least 299 accepted fit decisions of one type with zero errors ([ADR-0004](adr/0004-post-quant-calibration.md)).
- Yes/no stays poorly calibrated for every row and scheme (ECE ≥ 0.12); a single temperature does not fix it ([ADR-0004](adr/0004-post-quant-calibration.md)).
- The threshold results above are pooled over decision types. On its own, yes/no exceeds the stock 5% target for BF16 and W4A16 alike ([B3 evidence](../artifacts/b3/README.md)).

Suggestion for the docs: a quantized deployment can keep the stock `CALIBRATION.json` on this evidence, and `basal.calibrate` refits need far more labelled decisions per type than one small benchmark provides before they help.

## 5. Edge: Jetson Orin NX 16 GB, 40W

The same 4-bit weights run on TensorRT-Edge-LLM 0.10.0 with three small runtime fixes and one optional performance patch. Two of the fixes are general correctness bugs in the runtime, described in [the runtime notes](upstream/trt-edgellm-0.10.0-notes.md) ([ADR-0003](adr/0003-jetson-edge-runtime.md)).

- `val_eval` Top-1 is 76.00% against 76.12% for the BF16 server; uniform ECE under the stock file is 0.0393 ([summary](../artifacts/summary/summary.json)).
- One synchronized runtime call per request: p50 409.4 ms and 2.40 decisions/s at B = 1. B = 4 is no faster ([B4 evidence](../artifacts/b4/README.md)).
- Model footprint in unified memory is 11.10 GB. Most of it is two unquantized FP16 embedding tables (the 5.6 GB per-layer table and the 1.3 GB token table) ([ADR-0003](adr/0003-jetson-edge-runtime.md)).

Server and Jetson timings use different methods (HTTP end to end against one direct runtime call) and are not compared by ratio.

## 6. Fused Triton image prep for Gemma 4

`src/basal_opt/kernels/gemma4_image_prep.py` replaces the processor's CPU resize, rescale, patch layout and padding with two Triton kernels. It ports PyTorch's `uint8` antialiased bicubic resize with the same int16 fixed-point weights, so it is exact rather than close. On all 800 `val_eval` images the output equals the processor's bit for bit, as float32 and as BF16 (maximum absolute error 0.0), and the served option logits are bit-identical ([B2 evidence](../artifacts/b2/README.md), [parity](../artifacts/b2/image_prep.json)). Images so thin that the aspect-preserving grid rounds one side to zero patches are refused with an error: the processor has special cases there that the port does not reproduce.

- Batch prep including CPU decode and upload: p50 62.76 → 20.23 ms at B = 8 (3.10×) and 289.05 → 106.37 ms at B = 32 (2.72×) ([B2 evidence](../artifacts/b2/README.md)).
- End to end over HTTP the gain is small, 2.7–3.6% lower p50, because prep was a small share of a request ([B2 evidence](../artifacts/b2/README.md)). CPU decode is now most of the fused time.
- The upload shrinks 3.73× (one `uint8` copy instead of a BF16 tensor). Total VRAM traffic rises from 31.29 to 63.96 MB, because the processor's path launches no GPU kernels at all ([B2 evidence](../artifacts/b2/README.md), [counters](../artifacts/b2/image_prep_ncu.json)).

Suggestion: worth offering as an optional fast path for batched or CPU-bound serving, not as a latency fix for single requests.

## 7. W4A16 on vLLM (Marlin)

GPTQ, symmetric, group 128, on every decoder linear layer, with vision, audio, the per-layer embedding path and `lm_head` in BF16. It was fitted on 256 `cal_fit` samples, and the recipe was chosen on the other 244 ([B2 evidence](../artifacts/b2/README.md)). On `val_eval`, Top-1 is 75.875% against 76.125% for BF16 (CI −1.625 to +1.0 pp), with mean KL 6.37e-3 to the BF16 logits ([B2 evidence](../artifacts/b2/README.md)). The 4-bit weights save 5.76 GB, but vLLM's KV pool, graph pools and buffers add about 2.7 GB over eager. The BF16 per-layer embedding table (5.64 GB) is then the largest block, and moving it to host memory brings the cut to 52.1% ([B2 evidence](../artifacts/b2/README.md)).

## Measurement caveat for anyone re-timing basal over HTTP

This repository's in-process harness first bound its listener with `socket.socket()` (protocol number 0). asyncio sets `TCP_NODELAY` only on `IPPROTO_TCP` sockets, so the response body waited for the client's delayed ACK. That added about 40 ms to every C = 1 request. It is a harness issue, not a basal one: request handling outside the model took under 3 ms ([B2 evidence](../artifacts/b2/README.md)). The speed numbers above use a `TCP_NODELAY` listener, except the end-to-end HTTP comparison in section 6, which ran both sides with the original listener: its relative gain is like for like, its absolute latencies include the stall.
