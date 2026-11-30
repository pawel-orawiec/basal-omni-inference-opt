# ADR 0001 — Pin the B0 model and upstream engine

**Status:** Accepted for the B0 reference. Runtime compatibility checks are pending.

Use [basal 2.8.1 at commit `50ce7997520b336e214d6f916aa3e0e4ed83cdc7`](https://github.com/rkinas/basal/tree/50ce7997520b336e214d6f916aa3e0e4ed83cdc7) and [Remek/basal-omni-1.0-mini at `7aa563b413674ddf2418ff85395aff74a12128d3`](https://huggingface.co/Remek/basal-omni-1.0-mini/tree/7aa563b413674ddf2418ff85395aff74a12128d3). The upstream project and the pinned model card declare Apache-2.0. The snapshot has no standalone LICENSE file. Its `basal.json` names [Gemma 4 E4B IT at `ee0ef6023621cff504d758262d4e04895a5af4a2`](https://huggingface.co/google/gemma-4-E4B-it/tree/ee0ef6023621cff504d758262d4e04895a5af4a2), whose revision metadata also declares Apache-2.0. The checkpoint lists SHA-256 `dd79e50cad8858c1593efab8b301a538059d68e3b70dd8768ade2f790ae6ac9b` for its BF16 safetensors file.

[Remek/basal-omni-2.0-mini-preview at `faabeed3de0d3136d2e3c23705d599b55abb4a2a`](https://huggingface.co/Remek/basal-omni-2.0-mini-preview/tree/faabeed3de0d3136d2e3c23705d599b55abb4a2a) also declares Apache-2.0 in its card and ships without a standalone LICENSE file. Its `basal.json` enables two-way reading for eligible prompts. Basal implements that with a non-causal mask in the global layers and rejects vLLM at startup for this model. The 1.0 checkpoint keeps the causal text path and is the primary target for later engine comparisons. TensorRT-Edge-LLM compatibility remains open.

## Engine and calibration contract

- Basal 2.8.1 accepts `--media on` with `--mode eager` and `--mode vllm`. Startup validation rejects graph modes (including fast and fast-nocompile), SGLang and GGUF with this media flag. Acceptance by the CLI is a source finding. The vLLM media path still needs verification on the RTX 3090.
- Use the model's format 2, checkpoint chat template with thinking disabled, and the answer prefill `{"answer": "`. The engine maps option positions to single-token codes and gathers their scores at the last prompt position. Lock one option order for the single-pass baseline.
- Eager returns normalized option probabilities. vLLM requests one output token with allowed token IDs and returns log-probabilities from which it computes option probabilities. Raw eager logit capture and vLLM centered score parity must preserve that distinction.
- Stock `CALIBRATION.json` records `prompt`, `orders`, `engine`, `temperature_per_prim`, `temperature_per_bucket`, and `thresholds`. Format 2 selects the choice temperature from `2-10`, `11-26`, or `27-255`, then falls back to the primitive temperature. Basal names yes/no `noul`. Threshold entries `"0.01"` and `"0.05"` include pooled and `per_type` confidence values. A null primitive confidence means defer. Report empirical coverage and error on the new split independently of the checkpoint's certification.
- The pinned processor uses bicubic resize, RGB rescaling by 1/255, no mean/std normalization, 16-pixel patches, and 3×3 pooling with a default budget of 280 image soft tokens. The vision tower has 16 layers and 64-dimensional attention heads. Text uses 35 sliding-window and 7 global layers, 18 KV-sharing layers, 262,144 vocabulary entries, tied token embeddings, and 256-dimensional per-layer inputs.

Engine evidence is in the pinned [server implementation](https://github.com/rkinas/basal/blob/50ce7997520b336e214d6f916aa3e0e4ed83cdc7/basal/server.py) and [backend implementation](https://github.com/rkinas/basal/blob/50ce7997520b336e214d6f916aa3e0e4ed83cdc7/basal/engine.py).

## Checkpoint tensor inventory

The safetensors header lists 2,076 BF16 tensors occupying 15,882,203,604 bytes, excluding the header. Counts below include stored buffers and count tied weights once. The PLE table shape is 262,144 × 10,752 (42 layers × 256); the token embedding shape is 262,144 × 2,560. There is no separate stored `lm_head` tensor.

| Component | BF16 elements | Stored bytes |
| --- | ---: | ---: |
| Token embedding / tied output head | 671,088,640 | 1,342,177,280 |
| PLE table | 2,818,572,288 | 5,637,144,576 |
| PLE input projection and norm | 27,525,376 | 55,050,752 |
| Transformer layers and final norm | 3,945,827,114 | 7,891,654,228 |
| Vision tower | 167,365,056 | 334,730,112 |
| Vision projector | 1,966,080 | 3,932,160 |
| Audio tower | 304,825,088 | 609,650,176 |
| Audio projector | 3,932,160 | 7,864,320 |

The Hugging Face API reports 7,941,100,874 BF16 elements, 928 fewer than the raw header count. The table uses tensor shapes and offsets from the pinned file. These are storage sizes. Runtime VRAM must be measured separately.

## vLLM runtime check

Basal 2.8.1's media route ran the pinned checkpoint on the RTX 3090 with [vLLM 0.31.0](https://pypi.org/project/vllm/0.31.0/), PyTorch 2.13.0+cu130, a 0.90 GPU-memory budget, and a 1,024-token context limit. vLLM selected Triton attention for Gemma 4's mixed 256/512 head dimensions because FA4 is unavailable on this GPU. All 800 frozen evaluation requests returned the same option-token sets as eager. Its normalized option log-probabilities permit centered-score parity. Absolute logits remain specific to the eager readout. [Evaluation artifact](../../artifacts/b0/baseline_vllm_eval.json)
