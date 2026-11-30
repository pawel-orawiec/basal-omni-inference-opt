# Spec B0 — Upstream Audit, Frozen Multimodal Eval Suite & BF16 Baseline

**Status:** ready for implementation (2026-11-30)  
**Parent:** [`docs/roadmap.md`](../roadmap.md) gate `B0`; [`docs/IMPLEMENTATION_PLAN.md`](../IMPLEMENTATION_PLAN.md) section 2.  
**Target Platform:** `rtx3090_server` (NVIDIA GeForce RTX 3090, 24 GB GDDR6X, Ampere SM 8.6; no native FP8).

---

## 1. Problem & Scope

Before profiling (`B1`), quantizing (`B2`), writing Triton kernels (`B2`), or deploying on Jetson (`B4`), we need a verified, leak-free measurement foundation for **`basal-omni-mini`** (Google **Gemma 4 E4B** backbone):

1. Ground truth on what upstream `rkinas/basal` and Hugging Face `Remek/basal-omni-{1.0,2.0}-mini*` actually do today (modes, attention masks, prompt/option formatting, `CALIBRATION.json` format, licences).
2. A frozen, permissively licensed, two-split multimodal typed-decision benchmark (`cal_fit` / `val_eval`) with zero data leakage and non-saturated difficulty so probability calibration (`ECE`, Brier, certified triage thresholds) is genuinely measurable.
3. A unit-tested calibration & logit-parity evaluation library.
4. Golden `BF16` option logits and Rule-1 synchronized latency/throughput/VRAM baselines on RTX 3090.

---

## 2. Part A — Upstream Reconnaissance & Checkpoint Pin (`ADR-0001`)

### Inputs
- Upstream repository/package: `rkinas/basal` (`basal[media]`).
- Candidate checkpoints on Hugging Face:
  - `Remek/basal-omni-1.0-mini` (Gemma 4 E4B)
  - `Remek/basal-omni-2.0-mini-preview` (Gemma 4 E4B + *two-way reading*)

### Required Checks
1. **Licence verification:** Inspect the exact model card and `LICENSE` / `config.json` on Hugging Face for every candidate checkpoint. Confirm permissive licence (Apache-2.0). Record exact HF commit revision SHA.
2. **Engine & `--media on` behavior:** Inspect installed `basal-serve` code and CLI:
   - Which modes (`eager`, `fast`, `vllm`, `sglang`) actually run with `--media on` on Ampere SM 8.6?
   - How does `basal` format multimodal inputs, encode options (token IDs), extract single-pass logits, and apply `CALIBRATION.json`?
   - Does `CALIBRATION.json` ship per-type / per-option-count-bucket temperatures and certified thresholds (`max_error` 1% / 5%)? Record the exact JSON schema and field names.
3. **Gemma 4 E4B architecture inventory:** From `config.json` and weight keys, record exact parameter counts and `BF16` byte sizes broken down by component:
   - Vision encoder (~150M ViT: patch size, resolution policy, layer count, head dim),
   - Multimodal projector,
   - Per-Layer Embeddings (PLE: table shapes and total GB in `BF16`),
   - Main transformer linear layers (sliding-window vs global attention layers, shared KV layers),
   - Token embeddings and `lm_head` (exact vocabulary size, weight tying status).
4. **1.0-mini vs 2.0-mini-preview decision (Agent Discretion):**
   - Check whether `2.0-mini-preview`'s *two-way reading* uses custom bidirectional attention masks over the state tokens and whether `vLLM` and `TensorRT-Edge-LLM` support it natively without invasive patching.
   - Pin one **primary target checkpoint** (and optional secondary comparison checkpoint if helpful) in `docs/adr/0001-target-model-and-upstream-pin.md`.

### Output
- `docs/adr/0001-target-model-and-upstream-pin.md`
- `artifacts/b0/model_inventory.json` (parameter/memory breakdown + exact pinned versions & SHAs)

---

## 3. Part B — Frozen Two-Split Multimodal Benchmark (`basal-mm-v1`)

### Hard Invariants
1. **Two strictly disjoint splits:**
   - `cal_fit`: **≥ 500 samples** — used *exclusively* for quantization activation calibration (AWQ/GPTQ) and fitting `CALIBRATION.<backend>.json` temperatures/thresholds in Gate `B3`/`B4`.
   - `val_eval`: **≥ 800 samples** — strictly held-out test set for reporting accuracy, ECE, Brier, NLL, and certified-threshold error rates. **Never tune anything on `val_eval`.**
2. **Zero leakage (enforced by `tests/test_split_integrity.py`):**
   - Zero shared `sample_id` between `cal_fit` and `val_eval`.
   - Zero shared `image_sha256` between `cal_fit` and `val_eval`.
   - Zero shared `source_group_id` (e.g., same physical object / document / scene cropped twice) across splits.
3. **Permissive data provenance:** Every sample must come from a permissive public dataset (CC0, CC-BY, MIT, Apache-2.0, BSD) or a deterministic synthetic visual generator inside `benchmarks/scripts/`. Document all sources, URLs, licences, and seeds in `benchmarks/PROVENANCE.md`. No private, NDA, or restrictive non-commercial datasets.
4. **Non-saturated difficulty (Calibration Informativeness Check):**
   - Calibration metrics (`ECE`, certified error rate at 1% / 5%) are degenerate if the `BF16` baseline scores 99% accuracy.
   - Target `BF16` baseline Top-1 accuracy on `val_eval` in the **75%–90%** range (acceptable band: **70%–93%** overall, with at least ≥ 50 total errors on `val_eval` so error-rate confidence intervals are meaningful).
   - If the initial draft benchmark produces `BF16` accuracy > 93%, harden it (more fine-grained classes, harder distractors, subtle visual defects/degradations, higher option counts) *before* freezing `basal-mm-v1.lock.json`, and log the adjustment in the Decision Log.

### Diversity Requirements (Agent Discretion on Exact Sources)
GPT 6.2 Sol may assemble the benchmark from clean, easily downloadable permissive sources and/or deterministic synthetic renders, ensuring coverage of:
- **Decision types & option counts:**
  - `yes/no` (binary, 2 options; balanced positives + hard negatives) — ≥ 25% of samples
  - `choice` (4-way and 8-to-16-way closed-set classification/inspection) — ≥ 45% of samples
  - `score` (ordinal 1–5 visual quality / severity / legibility rating) — ≥ 20% of samples
  - *(Optional)* `multi` (multi-label subset selection) — up to 10% of samples if cleanly supported by the pinned checkpoint
- **Visual domains & resolutions:**
  - Mix of compact edge-style ROI crops (`224×224` to `512×384`, mimicking industrial/robotics crops) and higher-resolution images (`768×512` to `1280×720`, mimicking document/scene inspection), across both JPEG and PNG encodings so Gate `B1`/`B2b` measures realistic decode & preprocessing behavior.

### Record Schema (`benchmarks/data/{cal_fit,val_eval}.jsonl`)
Each line is a JSON object validated by schema:

```json
{
  "sample_id": "mm-v1-000123",
  "split": "val_eval",
  "source_group_id": "grp-00042",
  "decision_type": "choice",
  "state_text": "Inspect the part on the belt and classify its condition.",
  "question": "Which defect or state is visible?",
  "options": ["ok_intact", "dent", "torn_label", "foreign_object"],
  "ground_truth_index": 1,
  "image_relpath": "images/val_eval/mm-v1-000123.jpg",
  "image_sha256": "<64-hex>",
  "image_width": 640,
  "image_height": 480,
  "image_format": "JPEG",
  "source_name": "<dataset_or_generator_id>",
  "source_license": "CC0-1.0"
}
```

### Lockfile (`benchmarks/frozen/basal-mm-v1.lock.json`)
Records dataset version, generator seed, split counts, decision-type distribution, SHA-256 of `cal_fit.jsonl` and `val_eval.jsonl`, and per-image SHA-256 manifest (or manifest hash). Committed to git; raw images stay in `benchmarks/data/` (git-ignored) and are 100% reproducible via `benchmarks/scripts/build_dataset.py`.

---

## 4. Part C — Calibration & Logit-Parity Evaluator (`src/basal_opt/eval/`)

### Exact Metric Definitions

Let $N$ be the number of evaluated samples in `val_eval`. For sample $i \in \{1,\dots,N\}$ with $K_i$ allowed options, raw option logits $z_i \in \mathbb{R}^{K_i}$, calibrated probability vector $p_i = \text{softmax}(z_i / T_{t_i, b_i}) \in \Delta^{K_i - 1}$ (using the exact calibration transform from `basal`), predicted class $\hat{y}_i = \arg\max_k p_{i,k}$, top confidence $c_i = \max_k p_{i,k}$, and correctness $a_i = \mathbb{I}[\hat{y}_i = y_i]$:

1. **Top-1 Accuracy & Macro-F1:** Overall and stratified by `decision_type` and option-count bucket.
2. **Uniform ECE ($M = 15$):** Partition $[0, 1]$ into $M = 15$ equal-width bins $B_m = (\frac{m-1}{M}, \frac{m}{M}]$ (with $0$ included in $B_1$):
   $$\text{ECE}_{\text{unif}} = \sum_{m=1}^{M} \frac{|B_m|}{N} \left| \text{acc}(B_m) - \text{conf}(B_m) \right|$$
3. **Adaptive ECE ($M = 15$):** Sort samples by $c_i$ and partition into $M = 15$ equal-mass bins $Q_m$ (sizes differing by at most 1):
   $$\text{ECE}_{\text{adapt}} = \sum_{m=1}^{M} \frac{|Q_m|}{N} \left| \text{acc}(Q_m) - \text{conf}(Q_m) \right|$$
4. **Multi-Class Brier Score:**
   $$\text{Brier} = \frac{1}{N} \sum_{i=1}^{N} \sum_{k=1}^{K_i} \left(p_{i,k} - \mathbb{I}[k = y_i]\right)^2$$
   *(Also report binary top-confidence Brier $\frac{1}{N}\sum_i (c_i - a_i)^2$ as a secondary field for diagnostic clarity.)*
5. **Negative Log-Likelihood (NLL):**
   $$\text{NLL} = -\frac{1}{N} \sum_{i=1}^{N} \log\!\left(\max(p_{i, y_i}, 10^{-12})\right)$$
6. **Certified-Threshold Triage Metrics ($\alpha \in \{0.01, 0.05\}$):**
   Given a confidence threshold $\tau_\alpha$ (from `CALIBRATION.json` or fitted on `cal_fit`), let $S(\tau_\alpha) = \{i : c_i \ge \tau_\alpha\}$:
   - $\text{Coverage}(\tau_\alpha) = |S(\tau_\alpha)| / N$
   - $\text{EmpiricalError}(\tau_\alpha) = 1 - \frac{1}{|S(\tau_\alpha)|}\sum_{i \in S(\tau_\alpha)} a_i$ (report `null` if $|S(\tau_\alpha)| = 0$)
   - $\text{Violation}(\tau_\alpha) = \max(0, \text{EmpiricalError}(\tau_\alpha) - \alpha)$
   - **AURC (Area Under Risk-Coverage Curve):** Sort all samples by descending $c_i$ and integrate cumulative error rate across coverages $1/N, 2/N, \dots, 1$.
7. **Logit & Distribution Parity (against `BF16` golden reference $z^{\text{ref}}_i, p^{\text{ref}}_i$):**
   - Max absolute logit error $\max_{i,k} |z_{i,k} - z^{\text{ref}}_{i,k}|$ (after optional mean-centering per sample, since softmax is shift-invariant — report both raw and shift-invariant centered max abs error & RMSE!)
   - Mean and `p99` KL divergence $D_{\text{KL}}(p^{\text{ref}}_i \| p_i)$
   - Argmax flip rate $\frac{1}{N}\sum_i \mathbb{I}[\hat{y}_i \neq \hat{y}^{\text{ref}}_i]$
8. **Paired Bootstrap 95% CIs:** $B = 1000$ resamples (deterministic `seed = 42`) for every primary metric and every paired delta (`candidate - bf16_ref`).

### Required Unit Tests (`tests/test_calibration_math.py`)
- Synthetic perfectly calibrated distribution → `ECE_unif < 1e-12`, `ECE_adapt < 1e-12`.
- Known synthetic overconfident predictions (e.g., all $c_i = 0.9$, 50% accurate) → `ECE_unif == 0.4`, `ECE_adapt == 0.4` within `1e-9`.
- Variable option cardinality ($K_i \in \{2, 4, 16\}$) Brier & NLL exact analytical values.
- AURC oracle test: perfect confidence ranking beats random ranking; known analytical AURC on small 4-sample vector.
- Shift-invariance test: adding constant $+10.0$ to all logits of a sample yields identical probabilities and `0.0` centered logit error.
- `tests/test_platform_guard.py`: verifies `"platform": "jetson_edge_verified"` raises a hard error if invoked on `x86_64`.

---

## 5. Part D — BF16 Reference Runner & Rule-1 Timing (`artifacts/b0/`)

### Runner Contract (`src/basal_opt/runners/base.py`)
Define a clean abstract interface (`DecisionRunner`) shared by all future gates (`B0`–`B4`):
- Input: batch or stream of `DecisionSample` records (with loaded or path-referenced images).
- Output per sample: raw option logits (`float32` array of shape `[K_i]`), option token IDs used, applied calibration probabilities, and synchronized timing breakdown where available.

### Configurations to Measure in Gate B0 (`rtx3090_server`)
1. **`E0` (`bf16_eager`):** Upstream `basal-serve --media on --mode eager` (and/or direct PyTorch `BF16` single-pass runner matching `basal`'s exact prompt/logit extraction — verify byte/logit equivalence between direct runner and `basal-serve` on ≥ 20 samples!).
2. **`E1` (`bf16_vllm` / `bf16_fast`):** Only if upstream `rkinas/basal` or `vLLM` already supports `--media on` for Gemma 4 E4B in `BF16` out of the box. Recording `E1` here gives a crystal-clear baseline separating *engine overhead* from *W4A16 quantization* in Gate `B2`.

### Benchmark Protocol (Hard Rule 1)
- **Accuracy & Calibration Pass:** Run full `cal_fit` and `val_eval` in `BF16`; store golden raw logits locally (`build/b0/bf16_{cal_fit,val_eval}_logits.npz`, SHA-256 recorded in `artifacts/b0/baseline_eval.json`) and commit full metric JSON + Markdown summary to `artifacts/b0/`.
- **Latency & Throughput Pass:**
  - Concurrencies: **`C ∈ {1, 8, 32}`** for server mode (plus batch sizes **`B ∈ {1, 8, 32}`** for direct synchronized GPU forward pass).
  - Fixed deterministic request sequence drawn from `val_eval` (preserving the resolution/decision-type distribution).
  - **Warmup:** ≥ 20 requests/iterations (excluded from stats).
  - **Timed steady-state:** ≥ 200 requests/iterations using `torch.cuda.Event(enable_timing=True)` / `torch.cuda.synchronize()` (for direct runner) and synchronized end-to-end client/server timers (for HTTP serving).
  - **Metrics:** `p50`, `p95`, `p99` latency (ms), throughput (**decisions/s**), peak GPU VRAM (MB via `torch.cuda.max_memory_allocated` and NVML process memory).

### Required Artifact Provenance Header
Every JSON file written to `artifacts/b0/` must contain:

```json
{
  "schema_version": "1.0",
  "gate": "B0",
  "platform": "rtx3090_server",
  "git_commit": "<sha>",
  "timestamp_utc": "<iso8601>",
  "hardware": {
    "gpu_name": "NVIDIA GeForce RTX 3090",
    "compute_capability": "8.6",
    "vram_total_mb": 24576,
    "driver_version": "<str>",
    "cuda_version": "<str>"
  },
  "software": {
    "python": "<str>",
    "torch": "<str>",
    "transformers": "<str>",
    "vllm": "<str_or_null>",
    "basal_version": "<str>"
  },
  "model": {
    "repo_id": "<str>",
    "revision": "<hf_sha>",
    "license": "Apache-2.0",
    "dtype": "bfloat16"
  },
  "dataset": {
    "name": "basal-mm-v1",
    "lockfile_sha256": "<sha>"
  },
  "command": "<exact cli invocation>"
}
```

---

## 6. Failure Behavior & Stop Rules

- **Checkpoint licence is not permissive:** Stop immediately and report to the owner before downloading or using weights.
- **Direct runner logits diverge from `basal-serve` by `> 1e-2` max centered error in `BF16`:** Stop and fix tokenization / image-processor / special-token alignment before recording `B0` baselines. Never benchmark a subtly wrong prompt format.
- **Baseline `BF16` accuracy > 93% (too easy) or < 55% (broken prompt/task):** Diagnose and adjust the dataset *before* freezing `basal-mm-v1.lock.json`; log the change in the Decision Log.
- **`vLLM` does not yet support Gemma 4 E4B multimodal single-pass out of the box:** Document the exact error/limitation in `ADR-0001`, complete `E0` (`BF16` eager) cleanly, and plan the `B2` server path accordingly (`torch.compile` + Marlin or updated `vLLM`).

---

## 7. Acceptance Checklist (Gate B0)

- [ ] `pyproject.toml` + `uv.lock` initialized; `uv run ruff format --check .`, `uv run ruff check .`, `uv run mypy`, `uv run pytest` all pass.
- [ ] `docs/adr/0001-target-model-and-upstream-pin.md` and `artifacts/b0/model_inventory.json` committed with exact HF SHA, licence check, and Gemma 4 E4B component breakdown (ViT, PLE, transformer, `lm_head`).
- [ ] `benchmarks/PROVENANCE.md` and `benchmarks/frozen/basal-mm-v1.lock.json` committed (`cal_fit ≥ 500`, `val_eval ≥ 800`, zero leakage verified by `tests/test_split_integrity.py`).
- [ ] `src/basal_opt/eval/` implemented and verified by synthetic oracle tests (`tests/test_calibration_math.py`) and platform guard tests (`tests/test_platform_guard.py`).
- [ ] Direct runner vs `basal-serve` logit equivalence verified on ≥ 20 multimodal samples.
- [ ] `artifacts/b0/baseline_eval.json` (full `val_eval` metrics + bootstrap CIs, accuracy in informative band) and `artifacts/b0/baseline_timing.json` (Rule-1 `C ∈ {1, 8, 32}`, `p50`/`p95`/`p99`, decisions/s, peak VRAM) generated on `rtx3090_server`.

---

## 8. Out of Scope for Gate B0

- `nsys` / `ncu` traces (Gate `B1`).
- Any quantization (`W4A16`, `INT8`, `INT4`) or custom Triton kernels (Gate `B2`).
- Fitting new `CALIBRATION.<backend>.json` files (Gate `B3`, though the stock `CALIBRATION.json` parser is implemented and validated here).
- Any Jetson Orin NX execution (Gate `B4`).

---

## Decision log

- 2026-11-30 decision: Authored Gate `B0` specification with strict `cal_fit` (≥ 500) vs `val_eval` (≥ 800) split isolation, non-saturated accuracy band (70%–93%) to ensure meaningful `ECE` and certified-threshold evaluation, and exact mathematical definitions for all calibration and parity metrics.
- 2026-11-30 decision: Pin basal 2.8.1 and 1.0-mini in ADR-0001 (causal text path and Apache-2.0 revision metadata).
- 2026-11-30 finding: The pinned upstream admits eager and vLLM media routes, but rejects vLLM for two-way 2.0-mini and rejects media in the fast modes (source inspection, RTX 3090 runtime still to verify).
- 2026-11-30 decision: Use B0 difficulty pilots disjoint from both production splits to select the draft generator settings, then freeze before scoring `val_eval` (preserves the no-tuning invariant; any held-out miss is reported with its measured accuracy).
- 2026-11-30 decision: For macro-F1, scope class identities to primitive plus option label to avoid merging unrelated option positions; bootstrap resamples whole aligned decisions and can report undefined intervals for metrics with no finite resamples (zero-coverage triage).
- 2026-11-30 finding: The pinned 1.0-mini header enumerates 7,941,101,802 stored BF16 elements, 928 more than Hugging Face API metadata (ADR-0001 records the header-based component inventory and distinguishes storage from runtime VRAM).
- 2026-11-30 decision: Start the dataset pilot with three procedural inspection tasks: a pointer classification, marked-pad verification, and ordinal active-light count (known ground truth, with 4/8/16-way choices and both ROI and scene-size JPEG/PNG inputs). Generate draft manifests until a disjoint pilot establishes informativeness.
- 2026-11-30 finding: The local RTX 3090 reports x86_64, SM 8.6, 24,576 MiB and driver 580.178.04. Started downloading the 15,882,477,500-byte checkpoint and the locked PyTorch CUDA 12.8 environment on a volume with room for both. GPU inference and latency remain unmeasured.
- 2026-11-30 decision: Run the independent pilot through upstream's loopback media endpoint after checksum verification (validates request formatting and checks difficulty before committing a frozen manifest). The pilot reports Top-1 only and produces no baseline timing evidence.
- 2026-11-30 finding: The pinned snapshot passed SHA-256 verification and loaded in eager BF16 on the RTX 3090. The independent pilot scored 71/100 overall (4-way 12/15, 8-way 16/20, 16-way 7/15, score 15/20, yes/no 21/30). Froze the unchanged production manifest before running held-out data because pilot accuracy was inside the specified 70%–93% band.
- 2026-11-30 decision: Capture FP32 capped eager logits at the upstream readout and verify direct-path option IDs, byte-serialized model inputs, centered logits and calibrated probabilities against the pinned server's HTTP route before collecting golden logits.
- 2026-11-30 finding: On 20 independent pilot images, direct eager matched the pinned HTTP app exactly in processor tensor bytes, code token IDs, FP32 option logits and returned calibrated probabilities.
- 2026-11-30 decision: Test B = 8 and B = 32 in a direct path with batched vision and decoder execution, using the pinned Basal readout and the same 1e-2 max centered logit parity limit before timing. Use a separate vLLM 0.31.0 / CUDA 13.0 probe environment because that release requires PyTorch 2.13.0 and eager is locked to PyTorch 2.11.0 / CUDA 12.8.
- 2026-11-30 finding: Frozen v1 missed the informativeness floor: eager BF16 Top-1 was 63.50% (508/800, 292 errors; bootstrap 95% CI 60.13%–66.50%). The independent 100-sample pilot's 71% point estimate was an imprecise preview (Wilson 95% CI approximately 61.46%–79.00%). Exact direct/HTTP parity rules out a difference between the two runners on the 20 parity images. Preserve v1 and its evidence and leave the threshold at 70%–93%.
- 2026-11-30 finding: On frozen v1, stock 1% triage accepted zero items, and stock 5% triage accepted 246/800 with 19 errors (7.72%). The shipped thresholds need to be evaluated as empirical results on this dataset because they were certified elsewhere.
- 2026-11-30 decision: Draft a separate [B0 follow-up pilot](b0-followup-pilot.md) with a 500-sample preflight and fresh seeds (v1 remains frozen and failed; the successor's design inputs are confined to independent pilots).
- 2026-11-30 finding: Eager HTTP ran 32 warmup and 224 timed decisions for each of C = 1, 8, 32 at B = 1. It sustained 4.45, 5.57 and 5.50 decisions/s respectively, with p95 234.67, 1,473.87 and 5,838.11 ms. Peak sampled process use was 16,266 MiB for all cases.
- 2026-11-30 finding: Direct B = 1 ran 20 warmup and 200 timed iterations at 5.52 decisions/s and p95 187.49 ms. The B = 8 true batching probe missed the 0.01 centered logit parity limit (0.13085 on 32 pilot inputs). B = 32 exhausted VRAM in the batched forward. The harness emitted statuses without timing the failing configurations.
- 2026-11-30 finding: vLLM 0.31.0 with PyTorch 2.13.0/CUDA 13.0 ran all 800 frozen multimodal decisions on the RTX 3090 with the same option-code sets as eager. It scored 511/800 (63.88%) with 30 Top-1 flips and mean KL 0.001239. The first timing attempt stopped before timed requests because vLLM disallows serializing callable RPC arguments by default.
- 2026-11-30 decision: Measure vLLM CUDA worker memory using a named worker extension, keeping its normal RPC serialization and the same engine, prompts and timing sequence.
- 2026-11-30 decision: The fresh 500-sample pilot cleared preflight with a 73.53%–80.85% Wilson interval. Freeze the separately seeded successor using the documented [v2 production contract](b0-followup-pilot.md) and run the unchanged B0 acceptance checks on it.
- 2026-11-30 finding: Injecting the metrics extension into Basal's model options misclassified E4B as Gemma 4 Unified because the pinned backend treats any media worker extension as the Unified marker. Inject the measurement extension in vLLM's constructor after model-path selection to preserve the verified E4B route.
- 2026-11-30 finding: Frozen v2 eager BF16 scored 76.125% (609/800, 191 errors) and cleared the unchanged informativeness criterion. Uniform/adaptive ECE were 0.05567/0.04873. At the stock 1% target, 119/800 were accepted with no observed errors. At 5%, 449/800 were accepted with 28 errors (6.24%). These are held-out empirical rates.
- 2026-11-30 finding: v2 eager HTTP completed C = 1, 8, 32 at B = 1 with 32 warmups and 224 synchronized timed requests each. Throughput was 4.46, 5.58 and 5.52 decisions/s, and p95 was 230.97, 1,452.68 and 5,817.60 ms. NVML sampled peak process memory was 16,266 MiB in each case at the observed 420 W server power limit.
- 2026-11-30 finding: The v1 vLLM timing retry succeeded at C = 1, 8, 32 with the identical eager B = 1 request sequence (32 warmups and 224 timed requests). It sustained 7.13, 11.36 and 11.27 decisions/s and peaked at 21,566 MiB sampled process memory. The named worker calls reset and collect CUDA allocator peaks without callable serialization.
- 2026-11-30 finding: Read-only profiler preflight reports Nsight Systems 2025.3.2 and `RmProfilingAdminOnly=0` on the workstation. Nsight Compute is absent from PATH. No profiling or host changes were made in B0.
- 2026-11-30 finding: Frozen v2 vLLM BF16 scored 611/800 (76.375%) with seven Top-1 flips and mean KL 0.000709 vs eager. Its synchronized HTTP throughput was 8.09, 11.41 and 11.36 decisions/s at C = 1, 8, 32 (B = 1, shared 32-warmup and 224-timed sequence). vLLM peaked at 21,566 MiB sampled process memory versus eager's 16,266 MiB.
- 2026-11-30 finding: The v2 paired 1,000-resample confidence interval for vLLM minus eager Top-1 was −0.375 to +0.875 percentage points, with an observed +0.25 point delta. All timing sample IDs and request counts matched across the two engines.
- 2026-11-30 finding: v2 direct eager B = 1 measured 5.55 decisions/s (p95 186.70 ms, 20 warmups, 200 timed iterations). B = 8 again missed parity (0.19172 centered max vs 0.01); B = 32 again exhausted VRAM. These direct-batch requirements remain open.
- 2026-11-30 finding: A v2 pilot diagnostic located the B = 32 OOM in vision SDPA. At B = 8, serial vision left 0.13451 max centered error; serial decoder blocks alone left 0.19201; serial vision and decoder blocks with batched token/PLE projection left 0.06603. This isolates a memory bottleneck and shapes the numerical follow-up without timing an out-of-parity path.
- 2026-11-30 decision: Localize the batch-8 drift by replaying vision, token/PLE embedding and decoder separately. Probe grouped vision at batch 32 and precision/backend settings only in process on the independent pilot. Retain the upstream singleton as the reference, apply the 0.01 centered-logit limit, and keep requested versus executed stage batch sizes explicit.
- 2026-11-30 finding: On the same 32 independent v2 pilot decisions, serial vision, per-layer projection and decoder blocks reproduced singleton logits exactly. Keeping both vision and token/PLE embedding serial while batching the decoder still gave 0.13451 max centered error at B = 8 and 0.09184 at B = 32. Disabling reduced-precision BF16 reductions in the candidate alone left batch-8 error at 0.12177 with serial vision/embedding and 0.17247 fully batched. The 0.01 gate remains unchanged.
- 2026-11-30 finding: Four-image vision groups fit with the full 32-item decoder batch in the diagnostic (18,228 MiB peak PyTorch allocation, 0.17621 max centered error). All 32 images in a single vision group still OOM with the original math SDPA priority. Add a reproducible grouped-vision pilot mode that records actual stage batch sizes, peak allocation and parity before any benchmark.
- 2026-11-30 finding: Nsight Compute 2025.3.1 is installed under the CUDA 13.0 toolkit even though it is absent from PATH (read-only tool discovery).
- 2026-11-30 finding: The committed grouped-vision harness reproduced both misses. With four-image groups and decoder B = 8 / 32, max centered error was 0.19172 / 0.17621 and PyTorch pilot peak was 17.66 / 17.70 GiB. Both had zero Top-1 flips on 32 pilot decisions. Neither was timed.
- 2026-11-30 finding: Keeping batched attention while running vision, embedding and decoder linear layers one row at a time still gave 0.04454 max centered error on the B = 8 mixed-length pilot. A single identical-input, equal-length B = 8 case reached 0.00792 with serial vision/embedding. This is a shape-sensitive diagnostic, not a basis for replacing the mixed-length acceptance set.
- 2026-11-30 decision: Test exact-length full decoder batches of distinct inputs from the independent v2 pilot and replay the original 32-input mixed-length set in stable length order (isolate padding effects without changing inputs, parity limit, or counted batch widths). Use vision groups of four and keep the existing frozen production evidence.
- 2026-11-30 decision: Record true direct B = 8 and B = 32 as missed for the pinned eager path after grouped vision and zero-padding pilot batches exceeded 0.01. Preserve B0 direct-batch acceptance as open and leave its tolerance and missing timing cells intact. Start B1 on the independently verified HTTP B = 1 reference at C = 1 and C = 32 because that trace uses single-image forwards and does not depend on the failed direct batch configurations.
- 2026-11-30 finding: On distinct v2 pilot images, 58 zero-padding B = 8 batches reached 0.37496 max centered error and nine zero-padding B = 32 batches reached 0.65101. On the original 32 images, length sorting reduced B = 8 padding from 1,316 to 468 tokens with no change in its 0.19172 max centered error. B = 32 remained a single mixed batch (2,420 padding tokens, 0.17621 error). The evidence rules out padding as a sufficient explanation; both direct timing cells remain missing.
- 2026-11-30 question: B1 evidence (`artifacts/b1/vision_layer_sdpa_probe.json`, `vision_sdpa_probe.json`) shows that single-ulp BF16 differences in one stage move centered option logits by about 0.2 at the end of the model. That is the same scale as the direct B = 8 and B = 32 misses (0.09–0.19). The 0.01 centered-logit limit therefore sits below the model's BF16 rounding sensitivity, and any non-bit-identical batched path will miss it. The limit is unchanged and the batch cells stay missed. Whether to judge batched paths by the Rule 2 and Rule 3 full `val_eval` metrics instead needs an owner decision and a formal spec update.
- 2026-11-30 decision: The owner approved the B2 parity rule for equivalent BF16 paths (full `val_eval`: centered RMSE ≤ 0.08, mean KL ≤ 1e-3, p99 KL ≤ 1e-2, Top-1 change CI lower bound ≥ −1 pp, adaptive ECE increase ≤ 0.01). The 0.01 max centered limit stays a reported diagnostic. The B0 direct-batch item is closed in B2 phase 2: on E0v, B = 8 and B = 32 pass that rule and are timed (`artifacts/b2/e0v_direct_batches.json`). The B0 direct-batch artifacts, measured on the math vision kernel, keep their recorded `missed_parity` / `out_of_memory` statuses.
