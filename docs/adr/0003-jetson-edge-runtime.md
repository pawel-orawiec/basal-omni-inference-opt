# ADR 0003 — Jetson edge runtime

**Status:** Accepted, 2026-12-01, by the owner with the B4 report (proposed the same day from the Gate B4 runtime check).

## Context

Gate B4 runs basal-omni (Gemma 4 E4B) on a Jetson Orin NX 16 GB (JetPack 6.2, L4T 36.4.3, CUDA 12.6, TensorRT 10.3, 40W mode) with 4-bit weights fitted on `cal_fit`. The readout needs one prefill per decision and a score for every option token from that pass. No decode is needed. The approved plan names TensorRT-Edge-LLM first, then llama.cpp (ARM64 CUDA), vLLM (ARM64) and TensorRT-LLM as fallbacks, in that order, with no reflash of the board.

The runtime check passes if the board's option scores for the first 20 `cal_fit` decisions agree with the same 4-bit weights served by vLLM on the RTX 3090 (row E2). The bar is E2's own agreement with the 16-bit server (E0).

## Decision

**Use TensorRT-Edge-LLM 0.10.0** (git `71dd1bae`, Apache-2.0) on JetPack 6.2 with three small runtime correctness patches and one opt-in performance patch, kept in [`patches/trt-edgellm-0.10.0/`](../../patches/trt-edgellm-0.10.0/). No fallback runtime is needed.

- 0.10.0 is the last release that lists Jetson Orin on JetPack 6.2 / CUDA 12.6. Release 0.10.1 and later need JetPack 7.2 / CUDA 13, which would mean reflashing the board.
- **Flow:**
  - Export to ONNX on x86, in a separate environment: `tensorrt-edgellm-export` with `--reduced-vocab-dir`, so the output vocabulary is exactly basal's 255 option codes.
  - Build the engines on the board: `llm_build`, `visual_build`.
  - Score with one prefill per request and one generated token, reading back the log-probability of every code.
- **4-bit weights:** the B2 GPTQ build (fitted on `cal_fit`), losslessly repacked to the runtime's AutoGPTQ layout. They are not requantized by the runtime's own quantizer.
- **Board-side CUDA 12 kernels:** the release ships prebuilt CuTe DSL kernels for sm_87 only for CUDA 13. The FMHA and `int4_fp16_gemm` kernels are generated on the board with the release's own `build_cutedsl.py`. Everything is installed in user space under `~/basal-b4`.

### Runtime patches

| Patch | Problem in 0.10.0 | Effect |
|---|---|---|
| `0001-logprobs-top-k-256` | `kMaxLogprobsK` is 50; decisions have up to 255 options | one request returns the log-probability of all 255 codes |
| `0002-bpe-left-neighbour-merge-priority` | after a merge, the BPE loop keys the left neighbour's pair at the wrong split, so merge-priority (SentencePiece-style) vocabularies miss valid merges (`" answer"` → `" an" + "swer"` in every prompt) | all 1300 frozen prompts tokenize exactly like the reference processor (`artifacts/b4/tokenization_check.json`) |
| `0003-ple-pad-row-for-multimodal-placeholders` | the per-layer (PLE) token-identity input is zero-filled at image placeholders; the reference model uses the pad token's row, which is not zero | the image path matches the reference; this was the cause of near-uniform scores |
| `0004-gemma4-zero-copy-pre-sized-images` | each pre-sized image is copied host-to-device although the integrated GPU can read the pinned host buffer | opt-in (`EDGELLM_ZERO_COPY_IMAGES=1`): one copy per image removed, bit-identical scores, no measurable latency or CPU change |

Patches 0002 and 0003 are general correctness fixes for Gemma-family models in this runtime, not tuning. Each is logged with its evidence in the [B4 spec](../specs/b4-jetson-edge.md#decision-log).

## Evidence (runtime check, 20 `cal_fit` decisions)

Before patches 0002 and 0003, the board ran end to end but its scores were far flatter than the server's: KL 0.54 against E0, 11 of 20 top-1 flips. After both:

| Comparison | Mean KL | p99 KL | Top-1 flips | Max centered logit error |
|---|---|---|---|---|
| Jetson vs E2 (same weights, vLLM) | 0.0004 | 0.0016 | 0 / 20 | 0.14 |
| Jetson vs E0 (BF16 server) | 0.0052 | 0.037 | 1 / 20 | 0.44 |
| E2 vs E0 | 0.0058 | 0.039 | 1 / 20 | 0.53 |

Source: `artifacts/b4/jetson_int4_cal_fit_smoke20_parity.json`. The full-split parity, calibration, latency, memory and soak results are in `artifacts/b4/README.md`.

## Consequences

- The board uses FP16 activations (the runtime requires them), not BF16. The 4-bit weights are the only intended difference from row E2, and the 20-decision check puts the remaining runtime difference an order of magnitude below quantization's.
- The engine files total 9.57 GB on disk. The largest part is two unquantized FP16 embedding tables: the 5.6 GB per-layer table and the 1.3 GB token table, against 2.2 GB for the 4-bit LLM engine. A model footprint of ≤ 4.5 GB is not reachable without quantizing or offloading those tables. Measured footprint: 11.10 GB (target missed).
- Full-split results:
  - `val_eval` Top-1 is 76.00% against 76.12% for the BF16 server. Jetson vs E2 KL is 0.0010 on both splits.
  - Speed is 2.40 decisions/s at B = 1, and B = 4 is no faster.
  - In 40W mode the workload triggers frequent over-current hardware throttle events. The 30-minute soak therefore misses its no-throttling threshold, while memory and tail latency stay stable.
  - The board is passively cooled: it has no fan (owner; the tachometer reads 0 rpm at full PWM duty). OC3 is an over-current alarm, not a temperature limit, and these runs do not establish whether the passive cooling contributes to it.
  - Paced at 1 decision/s, a second soak logs 348 over-current events instead of 33,143 (junction temperature 74 °C), with memory and tail latency still stable. The owner accepted the throttling as this board's 40W behaviour.
  - Details are in `artifacts/b4/README.md`.
- The patches are pinned to 0.10.0. Moving to a later release (JetPack 7.2) means re-checking each one against upstream.
- llama.cpp, vLLM ARM64 and TensorRT-LLM were not evaluated. None was needed.
