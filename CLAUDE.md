# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

@AGENTS.md

`AGENTS.md` (imported above) is authoritative: measurement rules, parity rules, hard invariants, licence policy and the decision-log format. This file adds only commands and architecture.

## Commands

```bash
uv sync --locked --python 3.12                  # CPU dev env (numpy, pillow, ruff, mypy, pytest)
uv sync --locked --python 3.12 --extra server   # + pinned basal, torch cu128 (RTX 3090 work)

uv run ruff format --check . && uv run ruff check . && uv run mypy && uv run pytest   # required before a slice is done
uv run pytest tests/test_calibration_math.py                 # one file
uv run pytest tests/test_calibration_math.py -k <name>       # one test
uv run pytest -m "not gpu and not jetson"                    # CPU-only subset
```

- `mypy` is strict and targets Python 3.10. It covers `src`, `tests`, `benchmarks/scripts` and `profiling`, not just `src`. Ruff also targets py310, with a line length of 100.
- `tests/test_split_integrity.py` runs `benchmarks/scripts/build_dataset.py` in a subprocess for every edition. It checks the result byte-for-byte against `benchmarks/frozen/*.lock.json`. Any change to the dataset generator that changes output bytes breaks the frozen lockfiles. Treat that as a dataset-version change, not a test fix.
- Run every script from the repository root. Paths such as `benchmarks/frozen/...`, `artifacts/b0` and `build/b0` are relative to the current working directory.

Reproduction commands for B0 (pilot, eager BF16, direct batches, v2, separate vLLM venv) are in `README.md`. Commands for B1 (nsys/ncu capture and parsers) are in `artifacts/b1/README.md`. Use those, don't re-derive them.

## Architecture

The workload is `basal` typed decisions: one prefill forward pass over text plus an image and a closed option set. The output is option logits, temperature-scaled into calibrated probabilities. There is no decode. Everything here measures or optimizes that path on an RTX 3090 (and later a Jetson).

**`src/basal_opt/`** is the small, reusable, CPU-testable library:
- `runners/base.py`: the `DecisionSample` record schema (one JSONL row) and the `DecisionRunner` protocol, which yields a `DecisionOutput` with option logits, option token IDs, calibrated probabilities and optional synchronized timing. Runners must keep sample order and option order.
- `eval/metrics.py`: `Decision` → `quality()` gives Top-1, macro-F1, ECE (uniform and adaptive, 15 bins), Brier, NLL and certified-threshold triage. Also `stratified_quality()` by option-count bucket, `parity()` (logit RMSE, KL, max abs error against the reference) and `bootstrap()`.
- `eval/calibration.py`: `StockCalibration` reads the upstream `CALIBRATION.json` per-primitive temperatures.
- `common/platform.py`: `require_platform_architecture()` refuses to emit `jetson_edge_verified` off ARM64. Every artifact producer must call it.

**`benchmarks/scripts/`** holds the heavy, GPU-side harnesses. They are plain scripts that import each other as siblings (`from build_dataset import sha256`, `from run_pilot import request_for`), so they only work as `python benchmarks/scripts/<x>.py`:
- `build_dataset.py` generates the procedural, seeded images and records for the `pilot`, `followup`, v1 and `v2` editions into `benchmarks/data/` (git-ignored, regenerated locally). The frozen SHA-256 lockfiles in `benchmarks/frozen/` are the tracked source of truth.
- `run_bf16.py` is the core B0 reference. It hosts the pinned `basal.server` in-process, captures option logits by patching the upstream readout, and has a direct (non-HTTP) runner. It handles the provenance header (`header()`), snapshot and lockfile hash checks, and peak-VRAM sampling. `--dataset v1|v2` selects paths through `benchmark_paths()`. Model, revision and weight SHAs are pinned constants at the top.
- `run_bf16_batch.py` and `probe_length_buckets.py`: direct batch-width probes, parity-gated against the B = 1 golden logits.
- `run_vllm_bf16.py` runs only in the separate `build/venv-vllm` (CUDA 13 / torch 2.13). It verifies the eager golden-logit hashes and aligns option token IDs before comparing.

**`profiling/`**: `profile_eager.py` drives the eager server with NVTX stage ranges and a `cudaProfilerApi` capture window. The `rtx3090_*.sh` wrappers run nsys/ncu on it. `parsers/` turn the sqlite and CSV exports into `artifacts/b1/*.json`.

**Data flow:** frozen splits → harness → golden logits as `.npz` under `build/` (git-ignored) and metric/timing JSON under `artifacts/<gate>/` (committed evidence, never hand-edited). Each `artifacts/<gate>/README.md` is the human-readable summary of that evidence. Later gates (W4A16, Triton kernels, recalibration, Jetson) check parity against the BF16 golden logits.

## Where status lives

- The current gate status and its open items are in `README.md` (Status line), `artifacts/b0/v2/README.md` and `artifacts/b1/README.md`.
- Active decision logs: `docs/specs/b1-http-profiling.md` (current B1 work) and the `## Decision log` sections of `docs/IMPLEMENTATION_PLAN.md`, `docs/specs/b0-*.md`.
- Pins (checkpoint `Remek/basal-omni-1.0-mini`, upstream `rkinas/basal` commit) are in `docs/adr/0001-target-model-and-upstream-pin.md` and `pyproject.toml`.
