# Pre-publication review, December 2026: findings and triage

Review spec, prompts and rules: [`docs/specs/review-sol.md`](../specs/review-sol.md). The reviewer was GPT 6.2 Sol (high reasoning effort, Codex CLI read-only sandbox). It reviewed six areas, one clone each, at commit `9316c1e`. It reported 42 findings and did not modify a file. Each finding below was checked against the code and the committed evidence.

## Outcome in brief

- **No measured number and no gate verdict is wrong.** Every finding about a result is about wording, a missing caveat, or a check that could have accepted a bad input; the committed inputs pass every new check (`tests/test_review_fixes.py`).
- **38 confirmed, 3 plausible, 0 rejected, 1 duplicate** (A6-03 repeats A4-01).
- **Fixed in code, with a test that failed before the fix:** 19 findings. The scripts now refuse inputs they used to accept, and pass/fail limits are exact at the boundary. No recorded value changes.
- **Fixed in wording:** 18 findings in the READMEs, ADRs, specs, upstream drafts and one docstring. No measured number was added or changed; one fix corrects a commit count in the provenance README.
- **Left for the owner** because the fix changes a committed artifact or a published number: 6 items (last section). The owner approved three, now applied; the other three stay as listed limitations.

Verdicts: `confirmed` (demonstrated by a test or a concrete input), `plausible` (real but not demonstrated on this data, or a matter of definition), `rejected` (wrong). "Sol severity" is the reviewer's. "Ours" is the severity after triage: `high` means a published statement misleads as written; `medium` means a check could accept a bad input, or a statement lacks a caveat its evidence carries; `low` means a negligible effect. No finding changes a committed result, so none is rated above `high`.

## Area 1: metrics and calibration math

| ID | Sol severity | Ours | Verdict | Reason | Action |
|---|---|---|---|---|---|
| A1-01 | critical | medium | plausible | The upstream fitter selects temperatures and the threshold on the same FIT data, so its 95% level is nominal. The counterexample is constructed (identical scores within a bucket); not shown on this data, and `val_eval` errors are reported independently. | Caveat in the B3 spec, Method 1 |
| A1-02 | critical | low | confirmed | (a) `certified_on` names the CERT part, but the bound test runs on FIT; CERT reports and can veto. (b) The spec said "lowest qualifying cutoff"; upstream runs a fixed-sequence test that stops at the first failure (`basal/calibrate.py`, `threshold`). | (b) spec text fixed; (a) owner: the label is in the six committed calibration files |
| A1-03 | critical | medium | confirmed | Percentile bootstrap gives `[0, 0]` for a zero-error accepted set, which is false precision. These intervals are in the JSON files only; no README quotes them. | Owner: an exact Clopper–Pearson bound beside them changes the B3/B4 scoring files |
| A1-04 | critical | high | confirmed | ADR-0004 said the refit lowers ECE within each type. For score, uniform ECE rises on 5 of 6 rows (E0 0.101 → 0.117). | ADR-0004 reworded; correction appended to the B3 decision log |
| A1-05 | high | medium | confirmed | The scorer checked a refit file's hash against its record, but not that the record belongs to the row. Copying E2-ple-int8's pair under E2's names passed. | Fixed: `b3_rows.refit_record` binds row, split, `cal_fit` digest and stock file |
| A1-06 | high | medium | confirmed | A failed B2-archive match was recorded but did not stop scoring. | Fixed: `b3_rows.require_reproduced` |
| A1-07 | high | low | confirmed | `594/800 − 602/800` in pp is `−0.99999999999998`, so an exact 1 pp loss passed the strict `> −1` test (same for B4's 1.5 pp). Committed values are far from the limits. | Fixed: `guards.above` / `at_most` round to 9 digits |
| A1-08 | medium | low | plausible | Ties in confidence are broken by input order in adaptive ECE and risk–coverage, so row order inside a tie moves adaptive ECE slightly. This is the usual convention; the frozen order makes every value reproducible. | None (changing tie handling would change numbers) |

## Area 2: data separation

| ID | Sol severity | Ours | Verdict | Reason | Action |
|---|---|---|---|---|---|
| A2-01 | critical | low | plausible | ADR-0004 chose stock calibration for serving after both schemes were scored on `val_eval`. That choice is between two fixed schemes; nothing was fitted or tuned on `val_eval`, and both results are published. | Disclosure added to ADR-0004 |
| A2-02 | critical | low | confirmed | The B3 log said calibration files were frozen "before `val_eval` was first read". The E1 `val_eval` collection (inference, no scoring) ran at 10:31, before the E1 refit at 10:46; scoring started after every refit. | Correction appended to the B3 decision log |
| A2-03 | high | medium | confirmed | `--model/CALIBRATION.json` was used as the stock file without checking it against the pinned snapshot. | Fixed: `guards.pinned_file` in the refit and scoring scripts |
| A2-04 | high | medium | confirmed | Score sources were checked by archive hash and order, not by the lockfile and split digests they record. A `cal_fit` record carrying the `val_eval` digest passed. | Fixed: `b3_rows.frozen_provenance`; every committed source passes |
| A2-05 | high | medium | confirmed | Recipe selection read the current selection manifest without tying it to the served checkpoint's GPTQ inputs. | Fixed: `guards.selection_matches_build`; the committed pair passes |

## Area 3: parity and comparisons

| ID | Sol severity | Ours | Verdict | Reason | Action |
|---|---|---|---|---|---|
| A3-01 | critical | low | confirmed | `max_abs_raw` / `rmse_raw` between logits and log-probabilities include each sample's normalization constant. The B0 spec asks for them; no README quotes them, and no verdict uses them. | Documented in `metrics.parity`; JSON fields unchanged |
| A3-02 | critical | medium | confirmed | The B4 parity table's KL uses temperature 1, while B2's KL uses the stock temperatures. The table's own comparisons are like for like. | Caveat added to the B4 README |
| A3-03 | high | medium | confirmed | The Jetson batch comparison skipped the option-ID check for its baseline collection. Reversed IDs gave KL 0. | Fixed: `guards.same_option_ids` |
| A3-04 | high | medium | confirmed | The tokenization check takes the image-token count from the reference. The timing harness checks the runtime's own counts. | B4 README states what each check covers |
| A3-05 | high | medium | confirmed | `compare_b2.py` loaded the stock file from `--model` unchecked; a substitute temperature could flip the KL verdict. | Fixed: `guards.pinned_file` |
| A3-06 | high | medium | confirmed | The W4A16 runner did not check that the quantized checkpoint was built from the pinned base snapshot. | Fixed: `guards.same_base_snapshot`; the committed build passes |
| A3-07 | medium | low | confirmed | An exact −1 pp lower bound computes as `−0.010000000000000009` and failed the inclusive B2 rule. No committed bound is near it. | Fixed: `parity_rule.judge` uses `at_least` / `at_most` |

## Area 4: summary and reproducibility

| ID | Sol severity | Ours | Verdict | Reason | Action |
|---|---|---|---|---|---|
| A4-01 (= A6-03) | critical | medium | confirmed | vLLM rows take memory from the C = 32 run with a 2 GiB KV pool (B2's definition: vLLM otherwise reserves 90% of the GPU), but only E1's row note says so, and the definition reads "during the timed run". | Owner approved: note on every vLLM row and in the memory definition; summary regenerated, no value changed |
| A4-02 | critical | low | confirmed | The commit map has 111 changed IDs and 20 unchanged ones; the first 20 commits were made under a different address. | `docs/provenance/README.md` corrected |
| A4-03 | high | medium | confirmed | A deleted JSON field counted as "structural". | Fixed: only an added field is structural |
| A4-04 | high | medium | confirmed | The text check compared digits only (sign lost), and any backticked hex-looking token, all-digit numbers included, counted as a checksum. | Fixed: signed decimal tokens; a checksum must contain a hex letter |
| A4-05 | high | medium | confirmed | Every `sources.*.sha256` was exempt, including inputs the clone did not regenerate. | Fixed: exempt only when the clone regenerated that file |
| A4-06 | high | medium | confirmed | `git diff --name-only` misses staged changes. | Fixed: diff against `HEAD` |
| A4-07 | high | medium | confirmed | The command test searched whole sibling modules, so `score_b3.py --phase` passed. | Fixed: only definitions imported by name count; all 91 commands still pass |
| A4-08 | medium | low | confirmed | Refits record the served folder's path, so regeneration elsewhere differs in `fitted_on.model`. | Documented in the B5 README |
| A4-09 | medium | low | confirmed | `basal-opt report --root` took Git provenance from the working directory. | Fixed: Git runs in `--root` |

The committed B5 regeneration verdict was re-checked under the stricter comparator: every recorded difference classifies the same (`test_the_committed_b5_verdict_holds_under_the_fixed_rules`).

## Area 5: Triton image-prep kernel

| ID | Sol severity | Ours | Verdict | Reason | Action |
|---|---|---|---|---|---|
| A5-01 | critical | low | confirmed | Images so thin that the aspect-preserving grid rounds a side to zero are refused with an error (documented in `target_size`); the processor accepts them. It fails loudly, never silently, but the upstream note claimed an unqualified replacement. | Caveat in the upstream note |
| A5-02 | high | medium | confirmed | `max(0.0, nan)` is `0.0`, so a NaN pixel could pass with maximum error 0. The committed run has 0 mismatches. | Fixed: `guards.worst` |
| A5-03 | high | low | confirmed | BF16 position IDs and token counts were not compared; the kernel computes them with the same code for both dtypes. | Fixed in the script and the GPU test; B2 README reworded |
| A5-04 | high | medium | confirmed | The benchmark read image files without checking their bytes; the GPU test passed on an empty split. | Fixed: `guards.verified_bytes`; the test requires 800 rows |

The tightened GPU test (`tests/test_triton_prep_parity.py`) passed on the RTX 3090 after the owner approved the run: all 800 `val_eval` images, both outputs, with position IDs and token counts checked for both calls.

## Area 6: claims

| ID | Sol severity | Ours | Verdict | Reason | Action |
|---|---|---|---|---|---|
| A6-01 | critical | high | confirmed | "Unchanged answers": the default server has the same Top-1 (609/800) as E0 but 8 flips. | README reworded |
| A6-02 | critical | high | confirmed | The stock 5% rule holds pooled over types only. Yes/no alone accepts 143 at 11.2% error (E2, Jetson) and 155 at 16.1% (E0, BF16). | Caveat in README, B3, B4, ADR-0004 and the upstream note; per-type numbers in prose: owner |
| A6-03 | — | — | duplicate | Same as A4-01. | Owner |
| A6-04 | critical | high | confirmed | The layer probe does not show both kernels on the same BF16 rounding: BF16 memory-efficient max error 0.0193 vs 0.0156 for rounded float64. | Upstream note and ADR-0002 reworded |
| A6-05 | critical | high | confirmed | 73.13 GB is the whole vision stage; the named math-attention kernels move 56.7 GB. | Owner approved: about 57 GB of the stage's 73 GB (61 ms, not 78 ms) in the B1 README, ADR-0002 and the upstream note |
| A6-06 | critical | medium | confirmed | The note said every speed number used `TCP_NODELAY`; section 6's HTTP comparison ran on the original listener. | Caveat reworded |
| A6-07 | critical | low | confirmed | "256 soft tokens per image" is one decision's count; the benchmark ranges 256–266. | Owner approved: corrected in the note |
| A6-08 | high | medium | confirmed | The notes test checks that a number appears in its cited evidence, not that it belongs to the stated metric. The PLE reproduction needs the checkpoint and is not run by the test. | README claim reworded; the test is unchanged |
| A6-09 | medium | medium | confirmed | "Combined effect" compares pre-fix scores against BF16 with post-fix scores against W4A16 on vLLM. | Note states the change of reference; adding the post-fix BF16 figures: owner |

## Left for the owner

Owner decision (2026-12-01): the first three rows are applied; the last three are not, and stand as known limitations.

| Item | Findings | Proposed fix | What changes |
|---|---|---|---|
| Memory note for every vLLM row in the summary | A4-01, A6-03 | Note on E2, E2 PLE offload and E2 INT8 PLE rows, as on E1; definition text names the B2 memory run | Regenerate `artifacts/summary/` (CPU); no value changes |
| B1 DRAM attribution | A6-05 | "The vision stage moves about 73 GB per image; these kernels about 57 GB of it" | Number in the B1 README and the upstream note |
| Image-token count in the PLE note | A6-07 | "256–266 soft tokens per image" | Number in the TensorRT-Edge-LLM note |
| `certified_on` label | A1-02 (a) | "FIT part (bound test), CERT part (report and veto)" | Text field in six calibration files; regenerate refits (CPU) |
| Exact bounds for zero-error accepted sets | A1-03 | Add a one-sided Clopper–Pearson upper bound beside the bootstrap interval | New fields in the B3/B4 scoring files; regenerate (CPU) |
| Per-type numbers for the stock 5% rule, post-fix BF16 figures | A6-02, A6-09 | Quote yes/no's per-type error and the post-fix KL against BF16 in prose | Numbers in the README, notes and ADR text |

## Not acted on

- A1-08: tie handling is a definition choice; changing it would change published ECE values.
- A6-08: binding each note number to a metric would need a structured claim format; the README now states what the test checks.
- Style, refactoring and performance remarks: the reviewer made none.
