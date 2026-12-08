# TensorRT-Edge-LLM 0.10.0: two correctness bugs found with Gemma 4 E4B (draft)

### Upstream status (checked 2026-12-07)

These notes document the pinned runtime `NVIDIA/TensorRT-Edge-LLM@v0.10.0`
(the last release for Jetson Orin on JetPack 6.2), not the current upstream.

- Claims: the BPE left-neighbour merge bug (patch `0002`) and the PLE pad-row
  bug for multimodal placeholders (patch `0003`); also the earlier idea of
  quantizing the PLE table.
- Newest releases checked: `v0.12.0` (2026-11-13) and `v0.12.1` (2026-12-05).
- Verdicts:
  - BPE merge: **FIXED_IN 0.11.0** (2026-09-29). Release notes: "Fixed …
    Gemma 4 BPE merging"; the faulty lookup is gone from `tokenEncoder.cpp`
    in every release since, and `v0.12.1` rewrites the merge loop around a
    priority queue that recomputes the left neighbour with the correct split.
  - PLE pad row: **FIXED_IN 0.11.1** (2026-10-28). Release notes: "Fixed …
    multimodal placeholder embeddings"; `gemma4PleGatherKernel` takes a
    `padTokenId` and media placeholders use the PAD row, the same rule as
    patch `0003`. Not checked: whether upstream's default `pad_token_id` when
    the export omits it matches this patch's (0).
  - PLE quantization: **SHIPPED_BY_OTHERS 0.12.0** (2026-11-13) as FP8
    per-layer embedding and NVFP4 token-embedding quantization, from an outside
    contribution (issue #188, PR #249).
- Contribution path: outside pull requests are not merged directly; the code
  lands in NVIDIA's release commits with a credit line in the release notes.
- Consequence: the patches here are needed only on `v0.10.0`; there is nothing
  left to report upstream. Moving to a newer release (JetPack 7.2) means
  dropping them after re-checking.
- Re-check before publishing if older than 30 days.

**Status: draft, not sent.** Bug notes for the NVIDIA TensorRT-Edge-LLM maintainers, kept here until the repository owner decides whether and how to report them. Nothing has been filed.

Version: TensorRT-Edge-LLM 0.10.0 (git `71dd1bae`) on a Jetson Orin NX 16 GB, JetPack 6.2, with a Gemma 4 E4B checkpoint (`Remek/basal-omni-1.0-mini`) exported with `tensorrt-edgellm-export` ([ADR-0003](../adr/0003-jetson-edge-runtime.md)). Both fixes are small patches kept in [`patches/trt-edgellm-0.10.0/`](../../patches/trt-edgellm-0.10.0/). Every number below links to the committed evidence it comes from.

**Combined effect.** Before both fixes, the runtime ran end to end, but on the first 20 `cal_fit` decisions its scores were much flatter than the reference: mean KL 0.54 against the BF16 server, with 11 of 20 top-1 flips ([ADR-0003](../adr/0003-jetson-edge-runtime.md)). After both, the runtime is within mean KL 0.0004 and 0 of 20 flips of the same 4-bit weights served by vLLM ([ADR-0003](../adr/0003-jetson-edge-runtime.md)). That is a different reference from the BF16 server used for the figures before the fixes; against the BF16 server, what remains is mostly the 4-bit weights' own difference ([B4 parity](../../artifacts/b4/README.md)).

## Bug 1: BPE merge loop updates the left neighbour with the wrong pair

**Where.** `cpp/tokenizer/tokenEncoder.cpp`, `TokenEncoder::bytePairEncode`, main merge loop.

**What happens.** After merging `parts[i]` and `parts[i+1]`, the loop recomputes the rank of the pair to the left as `getMergedRank(i - 1)`. That helper keys the pair as (`parts[i-1..i+1]`, `parts[i+1..i+2]`), which splits the string at the wrong place. The new left pair is (`parts[i-1]`, merged `parts[i..i+2]`).

- With tiktoken-style ranks, `getPairPriority` looks up only the concatenation, which is the same string either way. Those tokenizers are unaffected.
- With merge priorities (`mUseMergePriorities`, keyed by `left + '\0' + right`, as for SentencePiece and Hugging Face BPE), the lookup asks for a pair that does not exist, and a valid merge is skipped.

**Observed with Gemma.** The runtime split `" answer"` (one token, id 3890) into `" an"` + `"swer"` in every prompt, so each prompt had one token more than the reference processor ([B4 decision log](../specs/b4-jetson-edge.md)).

**Minimal reproduction.** [`bpe_merge_priority_repro.py`](bpe_merge_priority_repro.py) ports the loop line for line to Python. With merge priorities `b + c → 0` and `a + bc → 1`, the piece `abcd` gives:

```text
0.10.0 : ['a', 'bc', 'd']
patched: ['abc', 'd']
```

Run it with `python docs/upstream/bpe_merge_priority_repro.py` (standard library only).

**Fix.** [`0002-bpe-left-neighbour-merge-priority.patch`](../../patches/trt-edgellm-0.10.0/0002-bpe-left-neighbour-merge-priority.patch) looks up the left pair at the correct split. For tiktoken-style tokenizers the lookup is unchanged. With the fix, the runtime's tokenizer plus its image expansion reproduces the reference `input_ids` for all 1300 frozen prompts in the benchmark (`all_exact` in [the tokenization check](../../artifacts/b4/tokenization_check.json); count in the [B4 decision log](../specs/b4-jetson-edge.md)).

## Bug 2: Gemma 4 per-layer input is zero-filled at multimodal placeholders

**Where.** `cpp/kernels/embeddingKernels/embeddingKernels.cu`, `gemma4PleGatherKernel`.

**What happens.** The kernel gathers each token's row of the per-layer embedding table (PLE) and writes zeros at image and audio placeholder positions. The reference model does something else: transformers' `Gemma4Model.forward` first replaces every multimodal placeholder id with `text_config.pad_token_id`, then calls `get_per_layer_inputs`. Placeholders therefore read the pad token's row, and that row is not zero.

**Observed with Gemma 4 E4B.** The pad row (id 0) has norm 6.37 before the per-layer scale, so the runtime fed all 42 decoder layers a different per-layer input at every image position. That is 256–266 soft tokens per image, most of each prompt ([B4 decision log](../specs/b4-jetson-edge.md), [B4 evidence](../../artifacts/b4/README.md)). Text-only prompts stayed close to the reference, and the runtime's vision encoder matched the reference vision tower, which isolated the fault to this gather ([B4 decision log](../specs/b4-jetson-edge.md)).

**Minimal reproduction.** [`ple_pad_row_repro.py`](ple_pad_row_repro.py) reads the pad token's PLE row straight from a Gemma 4 E2B / E4B checkpoint (numpy only, no model load) and prints its norm. Run it with `python docs/upstream/ple_pad_row_repro.py /path/to/checkpoint`. On the checkpoint above it prints (norm 6.37 as in the [B4 decision log](../specs/b4-jetson-edge.md)):

```text
pad_token_id 0: row norm 6.37 over 42 layers
```

Any non-zero norm means the runtime and the reference disagree at every image position.

**Fix.** [`0003-ple-pad-row-for-multimodal-placeholders.patch`](../../patches/trt-edgellm-0.10.0/0003-ple-pad-row-for-multimodal-placeholders.patch) passes `padTokenId` to the kernel and gathers that row for multimodal placeholders. The runtime reads `pad_token_id` from the engine config and defaults to 0, because the exported config omits the field. -1 keeps the old zero-fill, which the kernel's unit test still covers. The patch is runtime-only; engines need no rebuild.

## Other patches (not bugs)

- [`0001-logprobs-top-k-256.patch`](../../patches/trt-edgellm-0.10.0/0001-logprobs-top-k-256.patch) raises `kMaxLogprobsK` so one request returns log-probabilities for a 255-code reduced vocabulary. This is a limit for this workload, not a defect ([ADR-0003](../adr/0003-jetson-edge-runtime.md)).
- [`0004-gemma4-zero-copy-pre-sized-images.patch`](../../patches/trt-edgellm-0.10.0/0004-gemma4-zero-copy-pre-sized-images.patch) is an opt-in copy-free image path for integrated GPUs. It gave bit-identical scores but no measurable latency change ([ADR-0003](../adr/0003-jetson-edge-runtime.md)).
