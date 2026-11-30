# B2 server optimization on the RTX 3090

Execute [ADR-0002](../adr/0002-server-optimization-plan.md) on the pinned BF16 checkpoint and the frozen v2 benchmark. Every row runs on `rtx3090_server` and follows Rule 1 timing (≥ 20 warmups, ≥ 200 timed, synchronized, p50/p95/p99 and decisions/s) at C = 1, 8 and 32 unless stated. Each engine is timed cache-cold: a fresh process per concurrency, with images it has not served before. Evidence goes to `artifacts/b2/`.

## Rows

| Row | Path | Source |
| --- | --- | --- |
| E0 | Pinned eager BF16 over HTTP | B0, unchanged |
| E0v | E0 with the vision tower's SDPA on the memory-efficient kernel in BF16; the decoder keeps the upstream kernel restriction | ADR-0002 Decision 1 |
| E1 | vLLM 0.31.0 BF16, cache-cold | B0 `--cold` timings |
| E2 | W4A16 (INT4 weights, group 128, Marlin-compatible) decoder linears; vision tower, projector, PLE, norms and tied embedding in BF16 | B2a |
| E2-ple | E2 plus a PLE ablation (offload or INT8), recorded separately | B2a |

## Work items, in order

1. **E0v.** Patch only the vision tower's attention kernel selection, inside this repository's runner, without editing the pinned upstream package. Run the full `val_eval` quality and parity evaluation, then HTTP and direct B = 1 timing.
2. **Direct batches on E0v.** Rerun the B0 direct B = 8 and B = 32 probes on E0v under the batch-parity rule below. If they pass, time them; this closes the open B0 item.
3. **Fused Triton image-prep kernel (B2b).** Reproduce the pinned processor contract (bicubic resize, 1/255 rescale, no mean/std, 16-pixel patches, position IDs). Pass `max_abs_error ≤ 1e-3` and identical patch and grid shapes on 100% of `val_eval` images. Reach ≥ 3.0× batch prep speedup at B = 8 (B = 32 reported) and show lower DRAM traffic in `ncu`. Report the end-to-end effect against the ADR prediction of ≤ 4%.
4. **W4A16 (B2a).** Draw calibration activations from `cal_fit` only, 128–256 samples covering every decision type. Record the tool, recipe and licence. Serve it, then run the full `val_eval` metrics (otherwise the status is `unverified`) and the timing matrix against E0, E0v and E1. Report peak VRAM against E0. Run the PLE ablation if the VRAM target is missed or marginal.
5. **Optional second kernel.** Measure `torch.compile` on the E0v vision tower first. Write a Triton kernel for the vision RMSNorm, clamp, residual and cast chain only if it predicts at least a further 1.25× on the vision stage over that reference. It must pass Rule 2 parity and Nsight verification.
6. **Host request profile.** Sample the CPU path of an E0 / E0v HTTP request to explain the ≈ 44 ms outside the backend. This is measurement only.
7. **Close-out.** Mark each ADR-0002 prediction confirmed or refuted and each B2 gate point met or missed, with full numbers.

## Batch and kernel parity rule (pending owner approval)

B1 showed that any change that is not bit-identical (another attention kernel, a batched GEMM shape) moves centered option logits by about 0.2. The cause is single-ulp BF16 rounding amplified through 58 layers. A 0.01 max limit therefore rejects every such change, including numerically better ones. The proposal applies to BF16 paths that compute the same function as the B = 1 reference (E0v, direct batches, kernel or fusion swaps):

- Report the 0.01 centered max as a diagnostic. It is not pass/fail.
- **Parity (Rule 2), on all 800 `val_eval` decisions against the B = 1 golden logits:** centered-logit RMSE ≤ 0.08, mean KL ≤ 1e-3 and p99 KL ≤ 1e-2. That envelope just covers the accepted vLLM BF16 reference (0.061, 7.1e-4, 6.6e-3).
- **Quality (Rule 3), non-inferior to E0:** the paired-bootstrap 95% lower bound of the Top-1 change is ≥ −1.0 percentage point, and adaptive ECE rises by no more than 0.01. Brier, NLL and certified-threshold coverage and error are reported.

Quantized rows are not equivalent computations. They are judged by full Rule 3 metrics, and their calibration is B3's subject.

## Decision log

- 2026-11-30 decision: Create the B2 spec from accepted ADR-0002. Order the work: E0v, direct batches on E0v, image-prep kernel, W4A16, optional second kernel, host profile. The cheapest and most certain changes come first, so later rows are measured on top of them.
- 2026-11-30 question: Proposed replacement of the 0.01 batch-parity limit for equivalent BF16 paths: RMSE ≤ 0.08, mean KL ≤ 1e-3 and p99 KL ≤ 1e-2 on full `val_eval`, plus Top-1 and ECE non-inferiority. The owner decides through the B2 Plan Brief. Until then, the B0 0.01 limit stands.
- 2026-11-30 decision: The owner approved the B2 Plan Brief, and with it the parity rule above for equivalent BF16 paths. The B0 0.01 max centered limit becomes a reported diagnostic for those paths. The rule is implemented in `basal_opt.eval.parity_rule` and tested against the accepted vLLM reference.
- 2026-11-30 decision: Implement E0v as a `--vision-attention efficient_bf16` switch on the unchanged B0 harness (`run_bf16.py`). It restricts SDPA to the memory-efficient kernel inside `vision_tower.forward` only, and fails rather than falling back if that kernel is unavailable. Evaluation and timing code stay identical to E0. Outputs go to `artifacts/b2/e0v_*.json` and `build/b2/`. `compare_b2.py` pairs E0v with the B0 golden logits.
- 2026-11-30 finding: E0v passed the B2 parity rule on all 800 `val_eval` decisions: RMSE 0.0402, mean KL 4.17e-4, p99 KL 4.94e-3, Top-1 change −0.125 pp (CI −0.75 to +0.375), adaptive ECE +0.0028. There were 5 Top-1 flips, and the diagnostic max centered error was 0.558. Brier (+0.0020) and NLL (+0.0024) rose with intervals excluding zero; the rule does not gate them, so they are reported. HTTP p50 fell to 147.95 / 826.03 / 3,363.79 ms at C = 1 / 8 / 32, with 6.73 / 9.66 / 9.48 decisions/s (1.51× / 1.73× / 1.72× E0, 91–94% of cache-cold vLLM). Peak allocation fell by 684 MB. This confirms ADR-0002's ≈ 150 ms and ≈ 0.67 GB predictions. Phase 1 is done.
- 2026-11-30 decision: Phase 2 runs `run_b2_batches.py`. It feeds all 800 `val_eval` decisions in frozen order through the B0 batched direct forward at B = 8 and B = 32 on E0v, and judges each batch size with the B2 rule against the B0 B = 1 golden logits (`compare_b2.py`). Only a passing batch size is timed. E0v direct B = 1 is timed as the batch-speedup reference. A comparison against E0v B = 1 (`--reference`) is reported as a diagnostic, to separate batching drift from the kernel change.
- 2026-11-30 finding: Direct batches on E0v passed the B2 rule on all 800 `val_eval` decisions. B = 8: RMSE 0.0392, mean / p99 KL 4.51e-4 / 4.67e-3, Top-1 76.375%. B = 32: RMSE 0.0397, mean / p99 KL 4.65e-4 / 6.39e-3, Top-1 76.500%. B = 32 now fits (18.55 GB peak allocation). Throughput was 9.48 / 11.16 / 11.09 decisions/s at B = 1 / 8 / 32, so batching adds about 18% and saturates by B = 8. Batching alone against E0v B = 1 gives RMSE of about 0.042, the same size as the kernel change, and the two do not add. This closes the open B0 direct-batch item under the approved rule. Phase 2 is done.
- 2026-11-30 finding: The pinned processor resizes `uint8` tensors with PyTorch's antialiased bicubic in two separable passes with int16 fixed-point weights, rounding to `uint8` after each pass, then multiplies by the float32 rescale factor. A NumPy port of that arithmetic matched torchvision bit for bit on all six v2 image sizes. An exact GPU port therefore needs the `uint8` intermediate, so the kernel is the plan's documented two-pass form: a horizontal pass, then a vertical pass fused with rescale, patch layout, padding, cast and position IDs.
- 2026-11-30 decision: Image-prep parity is judged like-for-like. The kernel's float32 output is compared with the processor's float32 `pixel_values`, and its BF16 output with those values after the server's own BF16 cast, which is what the model receives. Both must be within 1e-3, with identical shapes, position IDs and soft-token counts. BF16 output against the float32 values is reported only as a diagnostic: BF16 spacing near 1.0 is 2⁻⁸, so it measures the served input precision, not kernel error. The kernel is bit-identical on all 800 `val_eval` images in both dtypes.
- 2026-11-30 decision: The image-prep gate speedup is the B = 8 p50 of the full path (decode, prep and host-to-device), with the server's serial CPU decoder in both paths, so decode is identical. Prep alone and decode alone are reported. Resize weight tables are cached by (input, output) size, since they depend on nothing else. The `ncu` comparison flushes caches before each kernel (`--cache-control all`) and adds counted host-to-device bytes, because kernel counters do not see copies.
