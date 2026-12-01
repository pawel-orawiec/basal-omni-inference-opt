# Pre-publication review by a second model

Owner-approved brief (2026-12-01). The repository's results were produced and checked mostly by one model. Its tests, fresh-clone regeneration and number check show that the results are consistent; they cannot show that the method is right. This review has a different model, GPT 6.2 Sol (high reasoning effort), read the code that produces the published claims and look for correctness defects.

## Rules

- **Read-only reviewer.** Sol runs in Codex's read-only sandbox on clones of this repository made outside any other workspace. It may run Python snippets to test a hypothesis; it cannot write files.
- **Six areas, one pass each**, plus at most one repeat for an area whose answer is shallow. The areas are listed below.
- **Triage.** Each finding is checked against the code before it counts, with a test or a concrete input wherever possible:
  - `confirmed`: demonstrated;
  - `plausible`: real but not demonstrated, or a matter of definition;
  - `rejected`: wrong, with the reason.
- **Fixes.** A confirmed defect is fixed, with a test that fails before the fix, only if no committed artifact and no published number changes. A defect that would change a number, a verdict or a threshold goes to the owner unfixed.
- **Only correctness counts:** wrong results, checks that can pass when they should fail, data leakage, and claims stronger than the evidence. Style, refactoring and performance suggestions are listed, not acted on.

## Areas and file scope

1. **Metrics and calibration math.**
   - Files: `src/basal_opt/eval/metrics.py`, `calibration.py`, `recalibration.py`; `benchmarks/scripts/refit_calibration.py`, `score_b3.py`, `b3_rows.py`; their tests.
   - Questions: are the definitions standard and correctly implemented? This covers Top-1, macro-F1, ECE (uniform and adaptive, 15 bins), multiclass Brier, NLL, certified-threshold triage, the bootstrap intervals and the temperature refit.
2. **Data separation.**
   - Files: `benchmarks/scripts/build_dataset.py`, `benchmarks/frozen/`, `build_w4a16_calibration.py`, `build_w4a16.py`, `refit_calibration.py`, `score_b3.py`; `tests/test_split_integrity.py`, `test_w4a16_calibration_split.py`.
   - Question: can `val_eval` data reach any fit, calibration or recipe choice, and are the frozen checksums actually enforced?
3. **Parity and comparisons.**
   - Files: `src/basal_opt/eval/parity_rule.py`, `benchmarks/scripts/compare_b2.py`, `compare_jetson.py`, `run_vllm_bf16.py`, `run_vllm_w4a16.py`, `check_jetson_tokens.py`, `run_bf16.py` (logit capture); `tests/test_parity_rule.py`.
   - Questions: metric definitions, KL direction, interval bounds, and option- and sample-order alignment between engines.
4. **Summary and reproducibility.**
   - Files: `src/basal_opt/report/`, `src/basal_opt/cli.py`, `benchmarks/scripts/compare_regeneration.py`, `regenerate_cpu.sh`, `docs/provenance/`; `tests/test_summary_report.py`, `test_reproduce_commands.py`, `test_commit_provenance.py`.
   - Questions: does the summary take the right values from its sources, and could the comparator classify a real value difference as provenance?
5. **Triton image-prep kernel.**
   - Files: `src/basal_opt/kernels/`, `tests/test_triton_prep_parity.py`, `test_resample_weights.py`, `benchmarks/scripts/run_b2_image_prep.py`.
   - Question: does the parity evidence cover what "bit-identical to the processor" claims (sizes, aspect ratios, padding, position IDs)? No GPU is available to the reviewer.
6. **Claims.**
   - Files: `docs/upstream-pr-notes.md`, `docs/upstream/`, `README.md`, `artifacts/*/README.md`, `artifacts/summary/report.md`, `tests/test_upstream_notes.py`.
   - Questions: is any statement stronger than its evidence, compared against the wrong baseline, or missing a caveat the evidence carries? Can the number check be satisfied by a wrong number?

## Prompt

Every area receives the same preamble with its own area paragraph (above) appended:

> You are reviewing a finished research repository before it is published. It measures and optimizes one workload: a vision-language model (Gemma 4 E4B, checkpoint `Remek/basal-omni-1.0-mini`) makes typed decisions in one prefill forward pass over text, an image and a closed option set. The option logits are temperature-scaled into calibrated probabilities. Engines compared: eager BF16, vLLM BF16, W4A16 GPTQ on vLLM, and TensorRT-Edge-LLM on a Jetson. Read `AGENTS.md` first: it states the hard rules, for example no tuning on `val_eval` and parity against the BF16 reference. Your task is to find correctness defects in the area below, not to suggest improvements. Do not modify any file. You may test a hypothesis with Python snippets using `PYTHONPATH=src $PY -B -c ...`; there is no GPU and no network. Files under `artifacts/` are generated evidence, and you may read them to check a claim.
>
> Report in Markdown. For each finding give:
> - an id;
> - a severity: `critical` (a published number or claim is wrong), `high` (a check can pass when it should fail, or data can leak), `medium` or `low`;
> - `file:line`;
> - what is wrong;
> - a concrete input, snippet output or line of reasoning that demonstrates it;
> - which committed artifact or published statement it would affect;
> - your confidence.
>
> Then add a section "Checked and found correct", listing what you verified and how. Do not report style, naming, refactoring, performance or missing features. If you find nothing wrong, say so plainly.

## Findings

Filled after triage: [`docs/reviews/2026-12-sol-review.md`](../reviews/2026-12-sol-review.md).

## Decision log

- 2026-12-01 decision (owner, brief): second-model review by GPT 6.2 Sol at high effort, read-only, six areas. Fixes only where no committed artifact or published number changes; anything else goes to the owner.
- 2026-12-01 decision: each area runs in its own clone, so the six reviews can run in parallel without sharing a working directory. One CPU environment, built from the lockfile, serves all six for Python snippets.
- 2026-12-01 finding: all six passes completed at commit `9316c1e` without modifying a clone; 42 findings, every area answered in depth, so no repeat pass was run. Triage: 38 confirmed, 3 plausible, 0 rejected, 1 duplicate ([findings](../reviews/2026-12-sol-review.md)).
- 2026-12-01 decision: line between fixing and asking. A wording fix that adds or changes no measured number is applied (caveats, corrected scope, a corrected commit count in the provenance README). A change to a measured number in prose, or to any generated artifact (including regenerating one with unchanged values), goes to the owner. (The brief allows wording fixes only when no published number changes.)
- 2026-12-01 decision: the new input checks live in one CPU-only module (`src/basal_opt/eval/guards.py`), plus `b3_rows.py`, so each fix has a unit test in the standard CPU suite even though the scripts that call them need the GPU environments. Every committed input passes every new check.
- 2026-12-01 finding: on the pre-fix code, 11 of the new tests fail and the old reproduce-command helper accepts `score_b3.py --phase`. The guard-only tests pass there because the module is new; each asserts the old behaviour inline (for example `max(0.0, nan) == 0.0`).
- 2026-12-01 deviation: the GPU parity test (`tests/test_triton_prep_parity.py`) was tightened but not run, because the brief allows no GPU run. It needs `BASAL_MODEL` and the RTX 3090.
- 2026-12-01 decision (owner): apply three of the six owner items before publication. (a) Every vLLM row of the summary carries the memory note, and the memory definition names the B2 memory run; regenerated with no value changed. (b) DRAM attribution: the seven math-attention kernels move 56.73 GB of the vision stage's 73.13 GB (sum of `dram_read_bytes` + `dram_write_bytes` over the stage's top seven kernels in `artifacts/b1/eager-request-c1-ncu.json`, 69.6% of the stage's kernel time); at 936 GB/s that is 60.6 ms, not the 78 ms the B1 README stated for the whole stage. (c) The PLE note says 256–266 soft tokens per image (B4 README). The `certified_on` label (A1-02) and an exact bound for zero-error sets (A1-03) stay as known limitations; per-type numbers in prose (A6-02, A6-09) are not added.
- 2026-12-01 finding (owner-approved GPU run): the GPU-marked tests pass on the RTX 3090 at `6999409` (`-m gpu`: 3 passed, including the tightened 800-image processor parity test). Run with `BASAL_MODEL` set to the verified snapshot and the B5 fresh clone's server environment with `PYTHONPATH=src`, so the current code was tested; nothing was written to the repository.
