# basal-omni-inference-opt

Quantization, fused GPU preprocessing, and probability-calibration study for single-forward-pass multimodal typed-decision models (`basal-omni` / Gemma 4 E4B) on server Ampere (`RTX 3090`) and embedded ARM64 (`NVIDIA Jetson Orin NX 16 GB`).

**Status:** Gates `B0`–`B5` complete (2026-12-01), including the cross-platform summary, the reproducibility check and the release audit. Gate B2 is closed on the RTX 3090. B2a is met by E0v+compile+ple-offload: BF16 eager with memory-efficient vision attention, a `torch.compile`d vision stage and the per-layer embedding table in host memory. On medians of 3 fresh-process runs it is 2.00× / 2.04× / 2.03× E0 throughput (2.01× / 2.04× / 2.03× p50 latency) at C = 1 / 8 / 32, with 37.8% less peak memory and parity passed on all 800 `val_eval` decisions. Speed is judged without the B0 harness's TCP stall, by owner decision. W4A16 GPTQ on vLLM (E2) keeps quality and offers up to 52% less memory, but stays just below 2.0×. B2b's fused Triton image prep is exact and 3.10× faster at B = 8; its DRAM-traffic criterion is recorded as missed. It is the default server (ADR-0005, `python -m basal_opt.serve`). Gate B3 (calibration) meets its criteria on every row: W4A16 changes Top-1 by under 0.4 pp and does not degrade calibration (stock ECE 0.041 against 0.056 for BF16; the stock 5% threshold holds pooled over decision types, though not for yes/no on its own, BF16 included). A refit on the 500 `cal_fit` decisions certifies only choice at 5%; by ADR-0004 (accepted), W4A16 is served with the stock calibration and the refits stay as evidence. Gate B4 ran the same 4-bit weights on the physical Jetson Orin NX (40W, TensorRT-Edge-LLM 0.10.0 with four logged patches, `jetson_edge_verified`). Top-1 on `val_eval` is 76.00% against 76.12% for the BF16 server (criterion < 1.5 pp: met), and the B3 calibration result holds. Speed is 2.40 decisions/s at B = 1. Two targets are missed: the model footprint is 11.10 GB against 4.5 GB, and the 30-minute back-to-back soak logs frequent over-current throttle events on this fanless board, though memory and tail latency are stable. Paced at 1 decision/s, a second soak cuts those events from 33,143 to 348 (still not zero). The owner accepted both misses, and ADR-0003 is accepted. Gate B5 adds the cross-platform [summary](artifacts/summary/report.md), generated only from the B0–B4 evidence. A fresh clone regenerates every CPU-derived result with no value changed, and spot re-runs on the RTX 3090 and the Jetson match the committed runs ([B5](artifacts/b5/README.md)). It also adds draft upstream notes for [basal](docs/upstream-pr-notes.md) and for [TensorRT-Edge-LLM](docs/upstream/trt-edgellm-0.10.0-notes.md), where a test checks that every number appears in the evidence it cites (not that it is read from the right metric). See [B4](artifacts/b4/README.md), [B3](artifacts/b3/README.md), [B2](artifacts/b2/README.md), [B1 profiling](artifacts/b1/README.md), [B0 v2](artifacts/b0/v2/README.md) and the [B2 optimization plan](docs/adr/0002-server-optimization-plan.md).
See [`docs/roadmap.md`](docs/roadmap.md) for gates and acceptance criteria, and [`docs/IMPLEMENTATION_PLAN.md`](docs/IMPLEMENTATION_PLAN.md) for the full execution plan and engineering design space.

## Default server (RTX 3090)

The default configuration is [ADR-0005](docs/adr/0005-default-server-configuration.md): BF16 eager with memory-efficient vision attention, a compiled vision stage and the per-layer embeddings in host memory. It is 2.0× faster than the stock eager server with 37.8% less peak GPU memory and the same Top-1 accuracy; individual answers can flip, within the B2 parity rule ([B2](artifacts/b2/README.md)).

```bash
uv sync --locked --python 3.12 --extra server
uv run python -m basal_opt.serve --model /path/to/verified/snapshot --port 8000
```

The first request compiles the vision stage (about 24 s). Every `basal.server` flag is available, except values that conflict with the default configuration.

## B0 pilot

Generate the independent difficulty pilot with Python 3.12. Use the local checkpoint snapshot from [ADR 0001](docs/adr/0001-target-model-and-upstream-pin.md) after verifying its `SHA256SUMS`.

```bash
uv sync --locked --python 3.12 --extra server
uv run python benchmarks/scripts/build_dataset.py --pilot
uv run --extra server basal-serve --model /path/to/verified/snapshot \
  --mode eager --eager-forward basal --media on --orders 1 --dtype bfloat16 \
  --device cuda --host 127.0.0.1 --port 8765
```

With the server running, use `uv run python benchmarks/scripts/run_pilot.py` to report Top-1 overall and by task and option count. The client reads only the pilot split. Dataset generation and split details are in [benchmark provenance](benchmarks/PROVENANCE.md).

## B0 BF16 reference

From a Git checkout with the pinned snapshot available locally, regenerate the locked data and run the eager reference:

```bash
uv run python benchmarks/scripts/build_dataset.py
uv run python benchmarks/scripts/build_dataset.py --pilot
uv run --extra server python benchmarks/scripts/run_bf16.py --model /path/to/verified/snapshot
uv run --extra server python benchmarks/scripts/run_bf16_batch.py --model /path/to/verified/snapshot
```

The reference validates the snapshot and input hashes before inference. It writes metric JSON under `artifacts/b0/` and golden option logits under `build/b0/`. HTTP timing uses concurrency 1, 8 and 32 at batch size 1. Direct timing uses batch sizes 1, 8 and 32, subject to the direct logit parity check.

### Frozen v2 and vLLM

The v2 lockfile uses the renderer that passed the separate 500-sample pilot. Generate the associated data and add `--dataset v2` to the benchmark commands. Results for v2 go under `artifacts/b0/v2/`.

```bash
uv run python benchmarks/scripts/build_dataset.py --followup
uv run python benchmarks/scripts/build_dataset.py --v2
uv run --extra server python benchmarks/scripts/run_bf16.py --dataset v2 --model /path/to/verified/snapshot
```

The vLLM reference uses a separate CUDA 13.0 environment with PyTorch 2.13.0. Run the matching eager evaluation first so the comparison can verify its golden-logit hashes and align option token IDs.

```bash
uv venv --python 3.12 build/venv-vllm
uv pip install --python build/venv-vllm/bin/python --torch-backend=cu130 \
  'vllm==0.31.0' 'pillow==12.3.0' \
  'basal[media] @ git+https://github.com/rkinas/basal.git@50ce7997520b336e214d6f916aa3e0e4ed83cdc7'
uv pip install --python build/venv-vllm/bin/python --no-deps -e .
build/venv-vllm/bin/python benchmarks/scripts/run_vllm_bf16.py --dataset v2 --model /path/to/verified/snapshot
build/venv-vllm/bin/python benchmarks/scripts/run_vllm_bf16.py --dataset v2 --model /path/to/verified/snapshot --bootstrap-only
for c in 1 8 32; do  # one fresh process per concurrency: every timed image is uncached
  build/venv-vllm/bin/python benchmarks/scripts/run_vllm_bf16.py --dataset v2 --model /path/to/verified/snapshot --cold $c
done
```

## Motivation

Typed-decision engines (`rkinas/basal`) replace autoregressive text decoding with a **single prefill forward pass** over structured state (text + image/audio) and a closed option set, outputting calibrated probabilities via `CALIBRATION.json`. That changes the inference optimization problem compared to standard generative LLMs:

1. **Prefill-only, zero-decode profile:** Latency and throughput are governed by multimodal preprocessing, vision encoding, Per-Layer Embedding (PLE) lookups, and prefill compute — not KV-cache decode bandwidth.
2. **Ampere SM 8.6 & Edge ARM64 gaps:** Upstream quantization focuses on FP8 (Hopper/Blackwell), GGUF, and MLX. RTX 3090 (SM 8.6) lacks native FP8 Tensor Cores and needs verified `W4A16` (Marlin) + fused GPU preprocessing; Jetson Orin NX (16 GB unified memory, SM 8.7) needs verified `INT4` / `TensorRT-Edge-LLM` with zero-copy memory handling and `tegrastats` thermal verification.
3. **Quantization vs. probability calibration:** In a decision engine whose core contract is calibrated confidence and certified error thresholds (e.g. 1% / 5% max-error triage), quantization can preserve Top-1 accuracy while silently degrading Expected Calibration Error (ECE), Brier score, and threshold error rates.

## Target Hardware

| Platform Flag | Device | Architecture & Memory | Constraints |
| :--- | :--- | :--- | :--- |
| `rtx3090_server` | NVIDIA GeForce RTX 3090 | x86_64, Ampere SM 8.6, 24 GB GDDR6X | Native `FP16`/`BF16`/`INT8` + `W4A16` Marlin; **no native FP8** |
| `jetson_edge_verified` | Seeed reComputer Industrial J4012 (Jetson Orin NX 16 GB) | ARM64, SM 8.7, 16 GB Unified RAM, JetPack 6.2 (CUDA 12.6, TRT 10.3) | Power mode **`40W`** (`nvpmodel` id 4); never `MAXN_SUPER` |

## Layout

| Path | Purpose |
| :--- | :--- |
| `AGENTS.md` | Authoritative engineering, measurement, and parity rules |
| `docs/roadmap.md` | Problem statement, gates `B0`–`B5`, and acceptance criteria |
| `docs/IMPLEMENTATION_PLAN.md` | Detailed execution plan, experimental design, and decision log |
| `docs/specs/` | Focused per-gate contracts (created before non-trivial implementation) |
| `docs/adr/` | Architecture Decision Records (model pin, kernel strategy, edge runtime, calibration method) |
| `benchmarks/` | Frozen `cal_fit` / `val_eval` multimodal decision splits, provenance, and lockfiles |
| `profiling/` | `nsys`, `ncu`, and `tegrastats` capture scripts and parsers |
| `src/` | Benchmark harnesses, Triton kernels, quantization pipelines, calibration/recalibration tooling, Jetson runtime |
| `tests/` | Numerical parity, schema, calibration-math, and timing tests |
| `artifacts/` | Generated, versioned metric tables, reliability diagrams, and profiler summaries |

## Licence

Apache License 2.0. Everything the repository distributes or downloads (code, models, data, weights) is permissively licensed (Apache-2.0 / MIT / BSD, CC0 for the generated benchmark data). The checkpoint licences are recorded in ADR-0001. NVIDIA's GPU runtimes (CUDA, cuDNN, TensorRT, JetPack) and unmodified Python dependencies are prerequisites under their own licences, not redistributed here. Every installed package and its licence is listed in [`artifacts/b5/licences/`](artifacts/b5/README.md#third-party-licences); none is GPL or AGPL.
