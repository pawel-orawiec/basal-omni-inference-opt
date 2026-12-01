# Gate B5 — cross-platform summary, reproducibility and upstream notes

Owner-approved brief (2026-12-01). Exit criteria from [`docs/IMPLEMENTATION_PLAN.md`](../IMPLEMENTATION_PLAN.md):

- `artifacts/summary/report.md` and `summary.json` generated purely from Gate `B0`–`B4` artifacts;
- `docs/upstream-pr-notes.md` written and verified against measured numbers (zero unverified claims);
- `ruff`, `mypy` and `pytest` pass.

## Summary generator

`basal-opt report` (entry point `basal_opt.cli:main`) reads only committed files under `artifacts/b0`–`artifacts/b4`. It writes `artifacts/summary/summary.json`, `report.md` and SVG plots. Every input is listed with its SHA-256 and the `git_commit` it records. No measurement is made, and no value is filled in: a missing measurement is `null` and reads "not measured".

### Rows

One configuration per row group. Server rows are timed at C = 1 / 8 / 32 and Jetson rows at B = 1 / 4.

| Id | Configuration | Timing source | Memory source | Quality source |
|---|---|---|---|---|
| `e0` | E0 eager BF16 (B0 baseline) | B2 TCP_NODELAY runs, median of 3 | same runs (peak PyTorch allocation) | `b3/e0_val_eval.json` |
| `e0d` | default server, E0v+compile+ple-offload (ADR-0005) | B2 TCP_NODELAY runs, median of 3 | same runs | `b3/e0d_val_eval.json` |
| `e1` | E1 vLLM BF16 | B2 TCP_NODELAY cache-cold runs | B2 C = 32 memory run (2 GiB KV pool) | `b3/e1_val_eval.json` |
| `e2` | E2 vLLM W4A16 | B2 TCP_NODELAY cache-cold runs | B2 C = 32 memory run | `b3/e2_val_eval.json` |
| `e2-ple-offload` | E2 with the per-layer table in host memory | B2 TCP_NODELAY cache-cold runs | B2 C = 32 memory run | stock: `b2/e2-ple-offload_eval.json`; refit not measured |
| `e2-ple-int8` | E2 with an INT8 per-layer table | B2 harness-listener runs (no TCP_NODELAY run exists) | B2 C = 32 memory runs, median of 3 | `b3/e2-ple-int8_val_eval.json` |
| `jetson` | Jetson W4A16, TensorRT-Edge-LLM 0.10.0, 40W | B4 Rule-1 runs, runtime default image path | B4 footprint per run (`jetson_memory.json`) | `b4/jetson_int4_val_eval.json` (scores from the board) |

### Columns and their definitions

- **Platform, power mode, engine, precision**: as the source artifacts record them.
- **Timing method**:
  - `http_tcp_nodelay`: end-to-end HTTP, synchronized server-side, the B2 gate basis.
  - `http_harness_listener`: the same with the B0 harness listener.
  - `direct_runtime_call`: one synchronized runtime call per request on the Jetson.
  - The methods are not interchangeable, and no cross-platform ratio is computed.
- **p50 / p95 / p99 (ms) and decisions/s**: per concurrency or batch. Where three runs exist, each statistic is the median of the three.
- **Memory**: one value per configuration (server) or per batch (Jetson), with its definition.
  - Server: peak PyTorch GPU allocation.
  - Jetson: unified-memory model footprint (idle MemAvailable minus the run's minimum, benchmark images excluded).
  - The two definitions are not comparable.
- **Quality**: per configuration on all 800 `val_eval` decisions, under the stock and the refitted (`cal_fit`-only) calibration. It covers:
  - Top-1;
  - uniform and adaptive ECE;
  - Brier;
  - NLL;
  - decisions accepted at the 5% certified threshold and their empirical error.

  Quality is measured once per configuration, not per concurrency.

## Decision log

- 2026-12-01 decision (owner, brief): server and Jetson timings stay in separate, labelled timing methods, with no cross-platform ratio. "Reproducible" means three checks: a fresh clone regenerates the CPU-derived files, a short RTX 3090 spot re-run, and a 20-decision Jetson spot re-run. Two sets of upstream notes are kept as drafts only. The privacy-scan term list stays in the private HQ repository. GPU noise is cleared for the spot re-run and the GPU-marked test.
- 2026-12-01 decision: the summary records `"platform": "aggregate"` and lists the platforms of its sources. It measures nothing, so it carries neither hardware flag. `jetson_edge_verified` stays on the Jetson rows, taken from their sources.
- 2026-12-01 decision: server speed uses the TCP_NODELAY listener wherever a run exists, as B2's verdict does. E2-ple-int8 has only harness-listener runs, so its timing method says so. Where B2 recorded three fresh-process runs (E0 and the default server), each statistic is the median of the three, as in B2's verdict.
- 2026-12-01 decision: E2-ple-offload has no B3 scoring. Its stock quality comes from its B2 evaluation (logits bit-identical to E2), and its refit columns read "not measured".
- 2026-12-01 decision: the Jetson rows use the runtime's default image path (device copy), as the soak does; the copy-free path ties.
