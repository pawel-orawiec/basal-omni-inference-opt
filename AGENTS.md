# Repository instructions — basal-omni-inference-opt

## Source of truth

- Read [`docs/roadmap.md`](docs/roadmap.md) and [`docs/IMPLEMENTATION_PLAN.md`](docs/IMPLEMENTATION_PLAN.md) before planning or implementing work.
- Active first gate specification: [`docs/specs/b0-baseline-and-eval.md`](docs/specs/b0-baseline-and-eval.md).
- Create or update a focused specification in `docs/specs/` before implementing a non-trivial gate or subsystem.
- Record architecture-changing decisions (target checkpoint pin, upstream engine version, quantization recipe, Triton kernel targets, edge runtime selection, recalibration formulation) in `docs/adr/`.
- Append every non-trivial decision, deviation, probe finding, or open question to the `## Decision log` section of the active spec or `docs/IMPLEMENTATION_PLAN.md` when it happens:
  `- YYYY-MM-DD decision|deviation|finding|question: … (why)`
- Do not silently weaken accepted gates, metrics, schemas, dataset splits, or thresholds. If silicon evidence disproves a premise, report it honestly and record a formal spec/ADR update before pivoting.

## Self-contained public repository rules

- This repository is standalone and intended to be public. Never copy, quote, or reference private workspace files, commercial plans, employment details, or external NDA data.
- Never import source code from sibling repositories (`drawing-extraction-vlm`, `edge-3d-vlm-perception`, `delta-robot`). Reuse patterns cleanly inside this repo's `src/` tree.

## Specification-driven workflow & agent autonomy

This plan is designed to be executed by a strong coding/engineering agent (e.g., GPT 6.2 Sol) capable of deep profiling analysis and architecture iteration.

**The agent may decide and adapt autonomously:**
- Internal package layout, CLI design, helper scripts, and test organization under `src/`, `profiling/`, `benchmarks/`, `tests/`.
- Selecting the exact upstream `rkinas/basal` commit/tag and choosing between `Remek/basal-omni-1.0-mini` and `Remek/basal-omni-2.0-mini-preview` after inspecting model architecture, attention masks, and engine compatibility in Gate `B0` (recorded in ADR-0001).
- Designing and tuning quantization recipes (`W4A16` AWQ/GPTQ, selective layer protection for ViT / PLE / `lm_head`, optional `W8A8` ablation) based on `val_eval` metrics and `B1` profiler traces.
- Adding a profiler-driven second Triton kernel (beyond the required fused image-prep kernel) if `B1` (`nsys`/`ncu`) reveals a dominant GPU bottleneck on RTX 3090.
- Evaluating fallback edge runtimes (`llama.cpp` ARM64 CUDA, `vLLM` ARM64, or `TensorRT-LLM`) if `TensorRT-Edge-LLM` cannot compile or expose raw option logits for Gemma 4 E4B under JetPack 6.2 / TRT 10.3 (recorded in ADR-0003).
- Testing richer post-hoc calibration methods (e.g., affine / vector / temperature + bias scaling) if scalar per-bucket temperature refitting does not recover `ECE` or certified-threshold error rates.

**Hard invariants the agent must NEVER violate:**
1. **No tuning on `val_eval`.** Calibration fitting (`CALIBRATION.*.json`) and quantization calibration samples must come strictly from `cal_fit` (zero image/sample overlap with `val_eval`, enforced by unit test and SHA-256 lockfile).
2. **No silent threshold relaxation.** If a gate target (e.g., speedup, VRAM cut, ECE recovery) is missed, record it honestly as `missed` with full numbers and root cause.
3. **No unverified system changes.** Do not modify host OS drivers, kernel parameters (e.g., `RmProfilingAdminOnly`), or Jetson `nvpmodel` settings without explicit owner approval; report the blocker and continue non-blocked checks if possible.
4. **No `MAXN_SUPER` on Jetson.** Physical Jetson benchmarks run exclusively in `40W` mode (`nvpmodel` id 4).
5. **No fake platform flags.** Never emit `"platform": "jetson_edge_verified"` from an x86_64 machine, emulator, container limit, or memory cap.

## Hard measurement rules

1. **GPU timing (Rule 1).** Every GPU latency or throughput benchmark runs at least **20 warmup iterations**, uses `torch.cuda.Event(enable_timing=True)` or explicit `torch.cuda.synchronize()` at measurement boundaries (or server-side synchronized request timing for end-to-end serving), separates warmup from steady state, and reports **`p50`, `p95`, `p99`** (and throughput in **decisions/s**) from at least **200 timed runs/requests**. Unsynchronized wall-clock GPU timing is invalid.
2. **Numerical parity (Rule 2).** Every custom Triton kernel, quantized model, or compiled TensorRT engine must have a parity test comparing its output against the reference PyTorch `BF16` path, reporting maximum absolute error (and for logit-producing paths: logit RMSE, KL divergence, and full `val_eval` task + calibration metrics).
3. **Quantization & calibration quality (Rule 3).** Any `INT4` / `W4A16` / `INT8` / TensorRT result without full `val_eval` measurements of **Top-1 accuracy, ECE (uniform + adaptive), Brier score, NLL, and certified-threshold empirical error rate** has status `unverified` and cannot pass a gate.
4. **Hardware truth (Rule 4).**
   - Workstation runs (x86_64, RTX 3090 24 GB, Ampere SM 8.6) record `"platform": "rtx3090_server"`. Ampere SM 8.6 has **no native FP8 Tensor Cores**; never claim or assume FP8 acceleration on this GPU.
   - Physical Jetson runs (Seeed reComputer Industrial J4012, Jetson Orin NX 16 GB, ARM64 SM 8.7, JetPack 6.2 / L4T 36.4.3, CUDA 12.6, TensorRT 10.3, `40W` mode) record `"platform": "jetson_edge_verified"`.
5. **Like-for-like comparisons (Rule 5).** Compare engines and precisions on the exact same checkpoint, prompt template, image resolution/preprocessing contract, option set, and request sequence. Always state concurrency (`C = 1, 8, 32` on server; `B = 1, 4` on edge), batch size, and power mode alongside every metric.
6. **Artifact provenance.** Generated files in `artifacts/` are evidence, not hand-edited summaries. Every JSON artifact records: `git_commit`, `platform`, GPU/SoC model, driver/CUDA/TensorRT/PyTorch/vLLM/basal versions, exact model checkpoint + HF revision SHA, dataset lockfile SHA, power mode (edge), and exact reproduction command.

## Data and licences

- Repository licence: Apache-2.0.
- **Permissive licences only** for everything this repository distributes or downloads: code, model checkpoints, datasets and weight files must be Apache-2.0, MIT, BSD, or CC-BY / CC0 for data. Verify the exact Hugging Face model card and dataset licence before download and log it in `benchmarks/PROVENANCE.md` or ADR-0001.
- **Listed prerequisites:** vendor GPU runtimes (NVIDIA CUDA, cuDNN, TensorRT, JetPack) and third-party Python packages used unmodified, including weak-copyleft ones (MPL, LGPL), are installed from their sources, never redistributed here, and listed with their licences in `artifacts/b5/licences/` (`benchmarks/scripts/list_licences.py`). A GPL or AGPL dependency needs an owner decision.
- All benchmark splits are frozen with SHA-256 manifests in `benchmarks/frozen/`.

## Quality gates

Workstation development uses Python 3.12 with `uv` (lock file committed). Any Python code intended to run directly on the Jetson must remain compatible with **Python 3.10** (JetPack 6.2 system Python).

Before marking any code slice complete, run from repository root:

```bash
uv run ruff format --check .
uv run ruff check .
uv run mypy
uv run pytest
```

Mark hardware-dependent tests with `@pytest.mark.gpu` (RTX 3090) and `@pytest.mark.jetson` (physical Orin NX) so CPU-only unit tests (metrics, calibration fitting, schemas, lockfile integrity, reference math) always run fast anywhere.
