# Gate B5 evidence — reproducibility

Plain summary of the generated files in this folder. The JSON files are the evidence; this page is not. Spec and decision log: [`docs/specs/b5-summary-and-upstream.md`](../../docs/specs/b5-summary-and-upstream.md). The cross-platform summary itself is in [`artifacts/summary/`](../summary/report.md).

## Verdict

| Check | Result |
|---|---|
| A fresh clone regenerates the CPU-derived files (B3 and B4 scoring, refits, parity, B3 plots, summary) | **met**: no value differs in any of 22 regenerated files |
| RTX 3090 spot re-run of the default server passes the parity rule | **met**: logit archive byte-identical to the committed run; B2 rule passed against it and against E0 |
| A 20-decision Jetson re-run matches the committed scores, at 40W, labelled `jetson_edge_verified` | **met**: 20 of 20 Top-1 agree, max absolute difference 9.2e-6 |
| Every reproduce command in the READMEs names an existing script and accepted options | **met**: 91 commands checked by `tests/test_reproduce_commands.py` |

## Fresh clone

A clone of the repository on the workstation (`uv sync --locked --python 3.12 --extra server`, dataset rebuilt from its frozen lockfiles) ran `benchmarks/scripts/regenerate_cpu.sh`. The GPU- and board-made logit archives (git-ignored) were copied into its `build/`, and every script checks them against the SHA-256 recorded in the committed artifacts.

`compare_regeneration.py` then compared each regenerated file with the committed version and classified every difference:

- **Provenance:** commits, time stamps, the venv path in reproduction commands, and the commit and checksums quoted in the summary's `report.md`.
- **Structural:** the 10 B3 scoring and refit files gain a `scores_platform` field. The scorer added it in B4, after those files were committed.
- **Style:** the 4 B3 plots gain a fourth series colour variable, which the B4 plot code added. No drawn element changes.
- **Input checksums:** `summary.json` records new checksums for the regenerated B3 and B4 files it reads. These follow from the two changes above.

No value differs. The calibration files themselves are byte-identical. After the pre-publication review ([`docs/reviews/`](../../docs/reviews/2026-12-sol-review.md)) the comparator became stricter: a removed field, a sign change in text, an all-digit token in backticks and the checksum of an input the clone did not regenerate now count as value changes, and staged changes are compared too. Every difference in this record classifies the same under the stricter rules (`tests/test_review_fixes.py`). The committed B3 files are kept as they are: they are evidence, and they still hold the same numbers. [Comparison](fresh_clone_regeneration.json)

## RTX 3090 spot re-run (default server, ADR-0005)

`run_bf16.py --phase eval` scored the 500 `cal_fit` and 800 `val_eval` decisions in the fresh clone, so it could not overwrite committed archives. The `val_eval` option-logit archive is byte-identical to the committed B2 run.

| Comparison, 800 `val_eval` decisions | Centered RMSE | Mean KL | p99 KL | Top-1 flips | B2 rule |
|---|---:|---:|---:|---:|---|
| Re-run vs committed run | 0 | 0 | 0 | 0 | passed |
| Re-run vs E0 (B0 golden logits) | 0.0447 | 6.49e-4 | 8.88e-3 | 8 | passed |

Top-1 is 76.12%, as committed. [Re-run evaluation](default_server_rerun_eval.json) · [vs committed](default_server_rerun_vs_committed.json) · [vs E0](default_server_rerun_vs_e0.json)

## Jetson spot re-run

The first 20 `cal_fit` decisions were scored at B = 1 on the physical board in 40W mode (`nvpmodel` id 4), from a clean tree at the commit that adds the B5 comparison options. The board was idle before the run (no other process, load 0.00, junction 47 °C).

| Comparison, 20 decisions | Top-1 agreement | Mean KL | Max abs log-probability difference |
|---|---:|---:|---:|
| Re-run vs committed B4 run | 20 of 20 | 4.9e-17 | 9.2e-6 |

Top-1 is 15 of 20 (75%), as committed. The scores are not bit-identical to the committed run; the difference is float rounding between engine runs. `compare_jetson.py` writes `"gate": "B4"` in its output; the file is B5 evidence. [Board collection](jetson_int4_cal_fit_smoke20_rerun_collection.json) · [vs committed](jetson_smoke20_rerun_vs_committed.json)

## Third-party licences

`benchmarks/scripts/list_licences.py` read the installed metadata of every package in each environment the gates used (files in [`licences/`](licences/)). When the metadata names no licence, it reads the shipped licence file instead.

| Environment | Used for | Permissive | Weak copyleft | NVIDIA proprietary | Unknown |
|---|---|---:|---:|---:|---:|
| `cpu` | quality checks, metrics, summary | 14 | 1 | 0 | 0 |
| `server` | eager BF16 server, Triton kernel (RTX 3090) | 65 | 2 | 15 | 1 |
| `quant` | GPTQ W4A16 with llm-compressor | 60 | 1 | 16 | 1 |
| `vllm` | vLLM serving | 176 | 2 | 25 | 1 |
| `edgellm-export` | ONNX export for the Jetson engines | 99 | 2 | 15 | 1 |
| `jetson-board` | the board's Python environment (`jetson_edge_verified`) | 11 | 0 | 5 | 0 |

No package is GPL or AGPL.

- **Model and data.** The checkpoint, the basal engine and the Gemma 4 E4B base declare Apache-2.0 ([ADR-0001](../../docs/adr/0001-target-model-and-upstream-pin.md)). The benchmark images are generated by this repository and released under CC0-1.0 ([provenance](../../benchmarks/PROVENANCE.md)). No other model or dataset was downloaded.
- **Main tools.** All are Apache-2.0: vLLM, llm-compressor, compressed-tensors, transformers, ONNX, Model Optimizer, and TensorRT-Edge-LLM (its licence file; the patches in [`patches/`](../../patches/) modify it). PyTorch is BSD-3-Clause or Apache-2.0 depending on the build; Triton is MIT.
- **Weak copyleft.** `certifi` (MPL-2.0), `pathspec` (MPL-2.0, a dev tool), `pycountry` (LGPL-2.1, pulled in by vLLM), `soxr` (LGPL-2.1+, pulled in by the export tools). All are used unmodified, and none is redistributed.
- **NVIDIA proprietary.** These are the CUDA, cuBLAS, cuDNN, NCCL, cuSPARSELt and CUTLASS DSL wheels pulled in by PyTorch and vLLM. The board's system stack is proprietary too: L4T 36.4.3, CUDA 12.6 and TensorRT 10.3 from JetPack. None is redistributed here; they are platform prerequisites, installed from NVIDIA.
- **Unknown.** `cuda-toolkit` is an NVIDIA metapackage with no licence metadata and no files of its own.

The repository policy asks for permissive licences for every third-party model, dataset, weight file and runtime library. Models, data and weights meet it. The CUDA runtime stack cannot, because no permissive CUDA runtime exists; the four weak-copyleft packages are a narrower case. The owner decided on 2026-12-01 that the rule covers what the repository distributes or downloads, and that vendor GPU runtimes and unmodified dependencies are listed prerequisites. `AGENTS.md` now says so ([decision log](../../docs/specs/b5-summary-and-upstream.md)).

## Files

| File | Content |
|---|---|
| `fresh_clone_regeneration.json` | every regenerated file's differences, classified; status |
| `default_server_rerun_eval.json` | the re-run's evaluation record, copied unchanged from the clone (archives under `build/b5/`, git-ignored, SHA-256 recorded) |
| `default_server_rerun_vs_{committed,e0}.json` | B2 parity rule results |
| `jetson_int4_cal_fit_smoke20_rerun_collection.json` | board option scores (archive under `build/b5/`) |
| `jetson_smoke20_rerun_vs_committed.json` | parity of the board re-run against the committed B4 run |
| `licences/<environment>.json` | every installed package with version, licence text and class |

## Reproduce

In a fresh clone (`F`), with the logit archives copied into its `build/`, `PY` its server python and `M` the verified snapshot. The refits record the served model folder's path (`fitted_on.model`), so `M` and the W4A16 checkpoint must be at the paths the committed runs used; elsewhere the calibration files differ in that field:

```bash
PY=$PY M=$M benchmarks/scripts/regenerate_cpu.sh
python benchmarks/scripts/compare_regeneration.py --clone $F --output artifacts/b5/fresh_clone_regeneration.json
$PY benchmarks/scripts/run_bf16.py --dataset v2 --model $M --vision-attention efficient_bf16 \
  --vision-compile default --ple-offload on --phase eval
```

Back in the main checkout, with the clone's evaluation copied to `artifacts/b5/default_server_rerun_eval.json` and its archives to `build/b5/`:

```bash
$PY benchmarks/scripts/compare_b2.py artifacts/b5/default_server_rerun_eval.json \
  artifacts/b5/default_server_rerun_vs_committed.json --model $M \
  --reference artifacts/b2/e0v_compile_ple-offload_eval.json --candidate-archives build/b5 --gate B5
$PY benchmarks/scripts/compare_b2.py artifacts/b5/default_server_rerun_eval.json \
  artifacts/b5/default_server_rerun_vs_e0.json --model $M --candidate-archives build/b5 --gate B5
```

On the board (`RT`, `EN`, `IN` as in [`artifacts/b4/README.md`](../b4/README.md)), then on the workstation with the collection and archive copied back:

```bash
$PY benchmarks/scripts/run_jetson.py --runtime $RT --engines $EN --inputs $IN --split cal_fit --limit 20 \
  --output build/b5/jetson_int4_cal_fit_smoke20_rerun.npz \
  --artifact artifacts/b5/jetson_int4_cal_fit_smoke20_rerun_collection.json
$PY benchmarks/scripts/compare_jetson.py --collection artifacts/b5/jetson_int4_cal_fit_smoke20_rerun_collection.json \
  --baseline artifacts/b4/jetson_int4_cal_fit_smoke20_collection.json \
  --output artifacts/b5/jetson_smoke20_rerun_vs_committed.json
```

Licence lists, with each environment's own interpreter (the board's runs from its venv with `--platform jetson_edge_verified`):

```bash
uv run python benchmarks/scripts/list_licences.py --environment cpu --output artifacts/b5/licences/cpu.json
$PY benchmarks/scripts/list_licences.py --environment server --output artifacts/b5/licences/server.json
```
