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

- 2026-12-01 decision (owner, brief): server and Jetson timings stay in separate, labelled timing methods, with no cross-platform ratio. "Reproducible" means three checks: a fresh clone regenerates the CPU-derived files, a short RTX 3090 spot re-run, and a 20-decision Jetson spot re-run. Two sets of upstream notes are kept as drafts only. The privacy-scan term list is kept outside this repository. GPU noise is cleared for the spot re-run and the GPU-marked test.
- 2026-12-01 decision: the summary records `"platform": "aggregate"` and lists the platforms of its sources. It measures nothing, so it carries neither hardware flag. `jetson_edge_verified` stays on the Jetson rows, taken from their sources.
- 2026-12-01 decision: server speed uses the TCP_NODELAY listener wherever a run exists, as B2's verdict does. E2-ple-int8 has only harness-listener runs, so its timing method says so. Where B2 recorded three fresh-process runs (E0 and the default server), each statistic is the median of the three, as in B2's verdict.
- 2026-12-01 decision: E2-ple-offload has no B3 scoring. Its stock quality comes from its B2 evaluation (logits bit-identical to E2), and its refit columns read "not measured".
- 2026-12-01 decision: the Jetson rows use the runtime's default image path (device copy), as the soak does; the copy-free path ties.
- 2026-12-01 finding: fresh-clone regeneration (clone of 92aef93 on /data, `uv sync --locked --extra server`, dataset rebuilt from its lockfile, GPU-made logit archives copied in and checked by their recorded SHA-256) reproduced every number in the B3 and B4 scoring, refit and parity files and the summary. The calibration files came out byte-identical. The other differences are time stamps, commit fields and the venv path in reproduction commands. Two structural differences come from later code: the B3 files gain the `scores_platform` field that B4 added to the scorer, and the B3 plots gain the fourth series colour B4 added to the plot style. No number differs, so committed evidence stays as it is.
- 2026-12-01 decision: the RTX 3090 spot re-run is the default server's 800-decision `val_eval` evaluation (`run_bf16.py --phase eval`, ADR-0005 flags), run in the fresh clone so it cannot overwrite committed archives. `compare_b2.py` gains `--candidate-archives` (read the candidate's archive from another folder, still checked by its recorded SHA-256) and `--gate`. The re-run is judged by the B2 parity rule twice: against the committed run of the same row (reproducibility) and against E0 (the rule's own reference).
- 2026-12-01 decision: the fresh-clone check becomes committed code: `benchmarks/scripts/regenerate_cpu.sh` (the regeneration commands) and `benchmarks/scripts/compare_regeneration.py`, which classifies each difference against the clone's committed files as provenance, structural, style, quoted checksum or value, and fails on any value difference. It is re-run at the commit that adds them, so the evidence file records a clone of committed code.
- 2026-12-01 finding: RTX 3090 spot re-run (fresh clone at a41fc14, default server, 800 `val_eval` decisions): the val_eval logit archive is byte-identical to the committed B2 archive, so the B2 rule passes against the committed run with every parity metric 0, and against E0 with the committed numbers (centered RMSE 0.0447, mean KL 6.49e-4). Top-1 76.12%.
- 2026-12-01 finding: Jetson spot re-run (first 20 `cal_fit` decisions, B = 1, 40W, idle board, tj 47 °C at start, clean tree at a41fc14). The scores match the committed B4 run: 20 of 20 Top-1 agree, max absolute log-probability difference 9.2e-6, mean KL 4.9e-17. They are not bit-identical; the difference is float rounding. Top-1 is 15 of 20, as committed. `compare_jetson.py` labels its output gate B4 (hard-coded); the file lives under `artifacts/b5`.
- 2026-12-01 decision: upstream notes are two drafts. `docs/upstream-pr-notes.md` (for basal: vision-tower SDPA kernel, compiled vision stage, `--ple-offload on`, calibration after W4A16, Jetson results, and a harness measurement caveat) and `docs/upstream/trt-edgellm-0.10.0-notes.md` (BPE left-neighbour bug and PLE pad-row bug). Each bug has a minimal reproduction: a line-for-line Python port of the BPE loop on a four-character toy piece, and a numpy reader of the checkpoint's pad PLE row. `tests/test_upstream_notes.py` requires every line that states a number to link to evidence, and finds each number in a linked file or in the summary. A planted wrong digit in two lines was caught before commit. Nothing is sent.
- 2026-12-01 finding: licence lists for 6 environments (`artifacts/b5/licences/`). No GPL or AGPL anywhere. Models, data and weights are Apache-2.0 or CC0. The CUDA wheels and the board's JetPack stack are NVIDIA proprietary. `certifi` and `pathspec` (MPL-2.0) and `pycountry` and `soxr` (LGPL-2.1) are weak copyleft. All are unmodified and none is redistributed. `cuda-toolkit` is a metapackage with no licence metadata.
- 2026-12-01 question: AGENTS.md asks for permissive licences for every runtime library. Read literally, it excludes the CUDA stack, which no CUDA project can meet. Owner to decide whether the policy covers what the repository distributes and downloads (models, data, weights, code), with vendor platform runtimes and unmodified weak-copyleft dependencies as listed prerequisites. Not changed silently.
- 2026-12-01 finding: the board checkout had an untracked copy of the Jetson re-run collection. The agent wrote it in phase 2, and its SHA-256 matches the committed copy. It was removed so the board could pull the licence script; nothing else on the board was touched.
- 2026-12-01 deviation: the plan's B5 task list asks the basal notes to cover the fused Triton prep kernel and the W4A16 Marlin findings, and the first draft did not. Sections 6 and 7 add them from the B2 evidence, including the missed DRAM-traffic criterion and the small end-to-end gain. Planted wrong numbers in three new lines were caught by the check.
- 2026-12-01 finding: privacy scan of files at HEAD and of the full history (126 commits; the term list and scanner are kept outside this repository, so it never contains the searched words). Two known findings, both open owner decisions. (1) 106 of 126 commits have an author and committer address built from the workstation's hostname and private network name. (2) 25 committed evidence files contain the home-folder path, and 7 of them also contain the local workspace folder name; the 25 include the B5 Jetson re-run collection. Process listings in 7 B4 board files also show the account name. No other term matches, in any file or any commit. Nothing was rewritten.
- 2026-12-01 finding: full quality checks pass on the CPU, and the 8 torch-dependent tests pass on the RTX 3090 with `BASAL_MODEL` set, including Triton prep parity on every `val_eval` image.
- 2026-12-01 decision (owner, after the B5 report): the licence rule covers what the repository distributes or downloads (code, models, data, weights). Vendor GPU runtimes and unmodified dependencies, including weak-copyleft ones, are listed prerequisites; GPL or AGPL needs an owner decision. Written into `AGENTS.md` and the README.
- 2026-12-01 decision (owner, after the B5 report): committed evidence keeps its recorded home-folder paths (honest provenance; editing it would break the checksums the summary quotes). From now on recorded command lines and runtime folders write the home folder as `~` (`basal_opt.common.provenance`); `tests/test_provenance.py` keeps new recorders on the helper. Command fields are provenance and are never read back as paths, so regeneration is unaffected.
- 2026-12-01 question: the owner approved rewriting the commit author to a GitHub no-reply address. A rewrite gives every commit a new hash, and committed evidence records the old hashes in `git_commit`. Held until the owner confirms how to keep that provenance traceable.
- 2026-12-01 decision (owner): the upstream notes stay unsent drafts for now; filing the two runtime bugs as issues after publication is the owner's later step.
- 2026-12-01 decision (owner): author and committer e-mail of the project's own 111 commits rewritten to the owner's GitHub no-reply address before first publication (backup bundle of the full history kept outside the repository). All 131 commits keep identical trees, dates, names and messages; only their IDs change. Committed evidence is not edited: `docs/provenance/commit-map.tsv` maps every original ID to its new one, and `tests/test_commit_provenance.py` checks that every commit recorded in `artifacts/` resolves. Future commits use the no-reply address (repository-local git config).
