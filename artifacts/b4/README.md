# Gate B4 evidence — the 4-bit model on the physical Jetson

Plain summary of the generated files in this folder. The JSON files are the evidence; this page is not. Spec and decision log: [`docs/specs/b4-jetson-edge.md`](../../docs/specs/b4-jetson-edge.md). Runtime choice and patches: [ADR-0003](../../docs/adr/0003-jetson-edge-runtime.md).

**Platform:** Jetson Orin NX 16 GB (SM 8.7), JetPack 6.2 (L4T 36.4.3), CUDA 12.6, TensorRT 10.3, **40W (`nvpmodel` id 4)**, checked and recorded before every run. Every file measured on the board records `"platform": "jetson_edge_verified"`. The scoring and comparison files (`*_parity.json`, `jetson_int4_val_eval.json`, `jetson_int4_refit.json`) are computed on the workstation from the board's scores and record `rtx3090_server`, with `scores_platform: jetson_edge_verified` where applicable.

**Model:** `Remek/basal-omni-1.0-mini`, the B2 W4A16 GPTQ weights (fitted on `cal_fit` only), repacked losslessly to the runtime's AutoGPTQ layout. Runtime: TensorRT-Edge-LLM 0.10.0 with four patches in [`patches/trt-edgellm-0.10.0/`](../../patches/trt-edgellm-0.10.0/). FP16 activations.

## Verdict

| Exit criterion | Result | Status |
|---|---|---|
| Top-1 drop < 1.5 pp against the BF16 server (E0) on `val_eval` | 76.00% vs 76.12%: −0.12 pp, 95% interval [−1.25, +1.00] | **met** |
| Option scores from one pass at B = 1 and B = 4 | both; B = 4 matches B = 1 (KL 1.5e-6, 0 of 500 flips) | **met** |
| nsys shows the copy-free path removes the extra image copies; CPU change recorded | 1 host-to-device copy per image removed (~1.8 MB); CPU unchanged | **met** (no speed gain) |
| Rule-1 latency at B = 1 and B = 4 | B = 1: p50 409 ms, 2.40 decisions/s; B = 4: p50 1765 ms, 2.22 decisions/s | **met** (measured) |
| Model footprint ≤ 4.5 GB | 11.10 GB (meminfo, benchmark images excluded); tegrastats rise 10.16 GB | **missed** |
| 30-minute soak: no throttling | clock at the 1173 MHz cap in every busy sample, but 33,143 over-current throttle events | **missed** |
| 30-minute soak: no memory growth | slope 0.57 MB/min (limit 1), growth 23.3 MB (limit 30) | **met** |
| 30-minute soak: steady tail latency | p99 479.4 → 480.1 ms, +0.15% (limit 10%) | **met** |
| Duty-cycled 30-minute soak (1 decision/s, owner-added) | 348 over-current events; 873 busy samples below the cap, all within 0.2 s of a request start (frequency governor ramp-up); memory and p99 stable | **missed** (no-throttling); memory and latency **met** |
| B3 result holds on the Jetson | stock ECE 0.039 (E0 0.056); stock 5% rule error 4.38%; refit ECE within +0.007 of E0 refit | **holds** |

## Runtime check and full-split parity

The Jetson's option scores against the same 4-bit weights on vLLM (E2) and against the BF16 server (E0). Before patches 0002 (tokenizer) and 0003 (per-layer embedding at image tokens), the board agreed with neither (KL 0.54 against E0 on 20 decisions).

| Split | Comparison | Mean KL | p99 KL | Top-1 flips | Centered logit RMSE | Max centered error |
|---|---|---:|---:|---:|---:|---:|
| `cal_fit` (500) | Jetson vs E2 | 0.0010 | 0.0086 | 11 (2.2%) | 0.062 | 0.49 |
| | Jetson vs E0 | 0.0073 | 0.090 | 21 (4.2%) | 0.162 | 1.65 |
| | E2 vs E0 | 0.0076 | 0.096 | 17 (3.4%) | 0.169 | 1.16 |
| `val_eval` (800) | Jetson vs E2 | 0.0010 | 0.011 | 15 (1.9%) | 0.062 | 0.29 |
| | Jetson vs E0 | 0.0081 | 0.115 | 27 (3.4%) | 0.160 | 1.15 |
| | E2 vs E0 | 0.0089 | 0.131 | 36 (4.5%) | 0.170 | 1.29 |
| `cal_fit`, B = 4 | vs B = 1 on the board | 1.5e-6 | 2.3e-5 | 0 | 0.0027 | 0.017 |

The Jetson is about 8× closer to E2 than either is to E0: the board adds FP16-activation noise on top of the 4-bit weights, an order of magnitude below quantization's own. KL and flips in this table use the softmax of the option scores at temperature 1 for every row; B2's KL figures use the stock temperatures, so the two are not directly comparable. The runtime's text tokenization and image-token layout equal the reference processor on all 1,300 prompts (`tokenization_check.json`); that check takes the number of image tokens from the reference, and the timing harness compares the runtime's own prompt-token counts with the reference on every timed request. Files: `jetson_int4_*_parity.json`, `jetson_int4_*_collection.json`.

## Calibration: the Jetson row in the B3 tables (`val_eval`, 800 decisions)

Stock calibration (the snapshot's `CALIBRATION.json`):

| Row | Top-1 | ECE uniform | ECE adaptive | Brier | NLL | 5% accepted | 5% error |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| E0 eager BF16 (B3) | 76.12% | 0.0557 | 0.0487 | 0.3132 | 0.5845 | 449 (56.1%) | 6.24% |
| E2 vLLM W4A16 (B3) | 75.88% | 0.0406 | 0.0404 | 0.3152 | 0.5899 | 433 (54.1%) | 4.62% |
| **Jetson W4A16** | 76.00% | 0.0393 | 0.0419 | 0.3127 | 0.5857 | 434 (54.2%) | 4.38% |

Refit calibration (`calibration/CALIBRATION.jetson_int4.json`, fitted on the Jetson's 500 `cal_fit` scores with the B3 tool; `val_eval` not read):

| Row | Top-1 | ECE uniform | ECE adaptive | Brier | NLL | 5% accepted | 5% error |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| E0 eager BF16 (B3) | 76.12% | 0.0663 | 0.0692 | 0.3005 | 0.5373 | 213 (26.6%) | 0.00% |
| E2 vLLM W4A16 (B3) | 75.88% | 0.0675 | 0.0765 | 0.3061 | 0.5490 | 228 (28.5%) | 0.00% |
| **Jetson W4A16** | 76.00% | 0.0732 | 0.0714 | 0.3022 | 0.5423 | 222 (27.8%) | 0.00% |

Paired differences against E0 under the same scheme (1,000 resamples, seed 42):

| Scheme | ΔTop-1 (pp) | ΔECE uniform | ΔECE adaptive | ΔNLL |
| --- | --- | --- | --- | --- |
| stock | −0.12 [−1.25, +1.00] | −0.0164 [−0.0309, +0.0125] | −0.0069 [−0.0272, +0.0169] | +0.0013 [−0.0062, +0.0092] |
| refit | −0.12 [−1.25, +1.00] | +0.0069 [−0.0106, +0.0223] | +0.0022 [−0.0132, +0.0194] | +0.0050 [−0.0030, +0.0132] |

The B3 findings hold on the board:
- 4-bit weights do not damage stock calibration: ECE 0.039 against 0.056 for BF16, and the stock 5% rule holds at 4.38% error, pooled over types (not for yes/no on its own, as on every B3 row).
- Refit certifies only `choice` at 5% (threshold 0.940) and nothing at 1%, as on every B3 row.
- Refit lowers NLL and Brier but raises pooled ECE, as in B3.
- Every interval spans zero. Unlike E2's, the Jetson's refit NLL interval includes zero.

The paired Top-1 interval reaches −1.25 pp, inside the 1.5 pp limit.

Plots with the Jetson row beside the B3 rows are in `plots/`: reliability, risk-coverage and score drift (Jetson centered RMSE 0.160 against E2's 0.170).

## Speed (Rule 1)

≥ 20 warmup and 200 timed requests, timed around `LLMRuntime.handle_request`, which ends with `cudaStreamSynchronize`. C = 1. The first 100 `cal_fit` decisions are cycled, with images pre-decoded into pinned memory. Idle board before every run (load average ≤ 1.15).

| B | Image path | p50 (ms) | p95 (ms) | p99 (ms) | Decisions/s | CPU ms per decision |
|---:|---|---:|---:|---:|---:|---:|
| 1 | device copy (runtime default) | 409.4 | 473.7 | 478.6 | 2.400 | 51.2 |
| 1 | copy-free (patch 0004) | 409.7 | 474.8 | 479.5 | 2.397 | 50.9 |
| 4 | device copy | 1764.6 | 1964.1 | 1966.1 | 2.223 | 80.2 |
| 4 | copy-free | 1769.1 | 1966.8 | 1971.2 | 2.219 | 80.5 |

- **B = 4 does not raise throughput.** At B = 1, tegrastats already shows the GPU at 99% load: one decision is a compute-bound prefill of 331–433 tokens (median 351), 256–266 of them image tokens, plus the vision encoder. B = 4 is 7% slower per decision.
- **The copy-free path works but buys nothing measurable.** nsys over the timed loop (`jetson_copy_trace_b1.json`, `_b4.json`):
  - it removes exactly one host-to-device copy per image: 8 → 7 per request at B = 1 (1.85 MB → 39 KB), 11 → 7 at B = 4 (7.4 MB → 157 KB);
  - copy time drops from 74 to 12 µs per request at B = 1, about 0.015% of a decision;
  - the normalize kernel is not slower reading pinned host memory (223 µs per image either way);
  - CPU time does not change.

## Memory

`jetson_memory.json`, over the four latency runs. Idle before the engines load: tegrastats shows 2,844–2,860 MiB used, and MemAvailable is 14.2–14.3 GB.

| B | Image path | Peak used over idle (meminfo) | Minus pinned benchmark images | tegrastats RAM rise |
|---:|---|---:|---:|---:|
| 1 | device copy | 11.23 GB | 11.05 GB | 10.16 GB |
| 1 | copy-free | 11.22 GB | 11.04 GB | 10.14 GB |
| 4 | device copy | 11.28 GB | 11.10 GB | 10.16 GB |
| 4 | copy-free | 11.27 GB | 11.09 GB | 10.15 GB |

**The 4.5 GB footprint target is missed: 11.10 GB.** GB = 10⁹ bytes. The meminfo figure is larger than tegrastats' because MemAvailable also counts page cache that the engine load evicts.

The engine files alone are 9.57 GB (`w4a16_engine_build.json`):
- the per-layer embedding table (PLE, 262144 × 10752) in FP16: 5.6 GB;
- the token embedding table in FP16: 1.3 GB;
- the 4-bit LLM engine: 2.2 GB;
- the vision engine.

The runtime loads all of it into unified memory. Reaching 4.5 GB needs the PLE table stored in 8 or 4 bits, or read from storage on demand. Neither is in TensorRT-Edge-LLM 0.10.0 (its `--fp8-embedding` covers only the token table, and FP8 is not native on SM 8.7). On the Jetson, moving the table to "host memory" saves nothing, because it is the same physical memory. The board already had about 1.3 GiB in swap before these runs (tegrastats `SWAP 1319/7828MB` at idle).

## 30-minute soak

`jetson_int4_soak_b1.json` and its verdict `jetson_int4_soak_b1_analysis.json`. Thresholds and their exact evaluation were fixed in the spec before the run.

- **Setup:** B = 1, runtime default image path, back to back: the highest sustained rate measured (B = 4 is slower per decision). 40W.
- **Start:** an idle board (load average 0.06), after cooling to a junction temperature of 60 °C.
- **Run:** 1800 s, 4,261 requests, **2.367 decisions/s sustained**. p50 414.8 ms, p99 479.8 ms. CPU 54 ms per decision (0.13 cores).

| Threshold | Measured | Result |
|---|---|---|
| GPU clock never below the 40W cap while busy | 8,875 of 8,875 samples at 0.2 s busy (load ≥ 50%, mean 98.6%); all at 1173 MHz | met |
| No throttle event | `oc3_event_cnt` 12,566 → 45,715: **33,143 over-current events**, new events in 1,491 of 1,800 s; throttling is enabled on all OC channels | **missed** |
| Memory slope ≤ 1 MB/min (minute 2 to end) | 0.57 MB/min | met |
| Memory growth ≤ 30 MB | 23.3 MB (12,738.5 → 12,761.9 MB used) | met |
| p99, last 5 min within 10% of first 5 min | 479.4 → 480.1 ms (+0.15%) | met |

**The no-throttling criterion is missed.** The soctherm over-current alarm OC3 fires about 18 times per second under this load. Throttling is enabled for it (`oc3_throt_en = 1`), so each event is a brief hardware throttle. This run does not establish which power rail drives OC3. Junction temperature reached 94.0 °C, with 30.7 W mean input power.
- The devfreq GPU clock never left 1173 MHz, so the throttling acts below what devfreq reports (sub-second hardware clock slowdown).
- Its cost shows in the median, not the tail: p50 rose from 410.1 ms in the first 5 minutes to 423.5 ms in the last 5 (+3.3%), while p99 stayed flat.
- The board has no fan: it is passively cooled (owner; `pwm_tach` reads 0 rpm while `pwmfan` duty is 255). OC3 is a current alarm, not a temperature limit; this run does not establish whether the passive cooling contributes.
- No fan, power-mode or clock setting was changed (owner rule). Over-current events were also counted during the latency runs, so the Rule-1 numbers above were measured under the same throttling.
- The owner accepted this as the board's behaviour at 40W under full GPU load, and added a duty-cycled soak beside it.

### Duty-cycled soak (1 decision/s)

`jetson_int4_soak_b1_rate1.json` and its verdict `jetson_int4_soak_b1_rate1_analysis.json`. The rate, the unchanged analysis and the thresholds were fixed in the spec before the run.

- **Setup:** B = 1, runtime default image path, request k starting at t0 + k s (`--rate 1`). 40W, fan state recorded (PWM 255, 0 rpm).
- **Start:** an idle board (load average 0.76 after the sync), junction temperature 61.2 °C.
- **Rate:** 1,801 requests in 1800.4 s, 1.000 decisions/s; mean GPU load 45.7%.

| Threshold | Measured | Result |
|---|---|---|
| GPU clock never below the 40W cap while busy | 873 of 4,076 busy samples below 1173 MHz (lowest 510 MHz) | **missed** |
| No throttle event | `oc3_event_cnt` 45,720 → 46,071: **348 over-current events** in the loop, in 232 of 1,800 s | **missed** |
| Memory slope ≤ 1 MB/min (minute 2 to end) | 0.54 MB/min | met |
| Memory growth ≤ 30 MB | 15.4 MB | met |
| p99, last 5 min within 10% of first 5 min | 527.8 → 528.5 ms (+0.13%) | met |

- **Over-current events drop about 95-fold** (348 against 33,143), the junction temperature peaks at 74.1 °C (back to back: 94.0 °C), and mean input power is 15.8 W (30.7 W). At this duty cycle OC3 still fires, in 13% of the seconds.
- **The below-cap busy samples are the frequency governor, not throttling** (`clock.below_cap_diagnostic`, which does not change the verdict). All 873 fall within 0.2 s of a request start (median 69 ms after it), and none shares a sample with a new over-current event. Between requests the GPU idles about 0.55 s, and the governor lowers the clock. As declared before the run, these samples still count against the clock check.
- **Per-request latency is higher than back to back** (p50 454 ms against 409 ms), consistent with each request starting below the cap.

## Files

| File | What it is |
|---|---|
| `jetson_inputs.json`, `vocab_map.json` | frozen board inputs (processor token IDs, pre-resized images) and the 255-code output vocabulary |
| `w4a16_repack_autogptq.json`, `w4a16_export.json`, `w4a16_engine_build.json` | 4-bit repack, ONNX export (x86), engine build on the board (9.57 GB of engine files) |
| `tokenization_check.json` | runtime tokenizer vs reference processor, all 1,300 prompts |
| `jetson_int4_{cal_fit,val_eval,cal_fit_b4,cal_fit_smoke20}_collection.json` | board option scores (archives under `build/b4/`, git-ignored, SHA-256 recorded) |
| `jetson_int4_*_parity.json` | parity against E0, E2 and (B = 4) the B = 1 run |
| `calibration/CALIBRATION.jetson_int4.json`, `jetson_int4_refit.json` | `cal_fit`-only refit and its record |
| `jetson_int4_val_eval.json` | B3-table scoring with intervals and the B4 criterion |
| `jetson_int4_latency_b{1,4}_{device_copy,zero_copy}.json` | Rule-1 latency, CPU and memory |
| `jetson_copy_trace_b{1,4}.json` | nsys copy counts per request, both image paths |
| `jetson_memory.json` | footprint verdict over the four latency runs |
| `jetson_int4_soak_b1.json`, `jetson_int4_soak_b1_analysis.json` | 30-minute soak and its verdict |
| `jetson_int4_soak_b1_rate1.json`, `jetson_int4_soak_b1_rate1_analysis.json` | duty-cycled (1 decision/s) 30-minute soak and its verdict |
| `plots/` | B3 plots with the Jetson row |

## Reproduce

On the board, from `~/basal-b4/repo`, with `RT=~/basal-b4/trt-edgellm-0.10.0/build EN=~/basal-b4/engines-w4a16 IN=~/basal-b4/inputs` and `PY="env PYTHONPATH=src ../venv/bin/python"` (the runtime build with all four patches; see `benchmarks/jetson/README.md`):

```bash
for s in cal_fit val_eval; do
  $PY benchmarks/scripts/run_jetson.py --inputs $IN --split $s --runtime $RT --engines $EN \
    --output build/b4/jetson_int4_${s}_logits.npz --artifact artifacts/b4/jetson_int4_${s}_collection.json
done
$PY benchmarks/scripts/run_jetson.py --inputs $IN --split cal_fit --batch-size 4 --runtime $RT --engines $EN \
  --output build/b4/jetson_int4_cal_fit_b4_logits.npz --artifact artifacts/b4/jetson_int4_cal_fit_b4_collection.json
for b in 1 4; do for p in device_copy zero_copy; do
  $PY benchmarks/scripts/bench_jetson.py --runtime $RT --engines $EN --inputs $IN --batch-size $b --mode latency \
    $([ $p = zero_copy ] && echo --zero-copy) --tegrastats build/b4/tegrastats/latency_b${b}_$p.log \
    --artifact artifacts/b4/jetson_int4_latency_b${b}_$p.json
done; bash profiling/jetson_copy_trace.sh $RT $EN $IN $b; done
$PY benchmarks/scripts/summarize_jetson_memory.py --bench artifacts/b4/jetson_int4_latency_b*.json \
  --artifact artifacts/b4/jetson_memory.json
$PY benchmarks/scripts/bench_jetson.py --runtime $RT --engines $EN --inputs $IN --batch-size 1 --mode soak \
  --seconds 1800 --tegrastats build/b4/tegrastats/soak_b1.log --artifact artifacts/b4/jetson_int4_soak_b1.json
$PY benchmarks/scripts/analyze_jetson_soak.py --soak artifacts/b4/jetson_int4_soak_b1.json \
  --artifact artifacts/b4/jetson_int4_soak_b1_analysis.json
$PY benchmarks/scripts/bench_jetson.py --runtime $RT --engines $EN --inputs $IN --batch-size 1 --mode soak --rate 1 \
  --seconds 1800 --tegrastats build/b4/tegrastats/soak_b1_rate1.log --artifact artifacts/b4/jetson_int4_soak_b1_rate1.json
$PY benchmarks/scripts/analyze_jetson_soak.py --soak artifacts/b4/jetson_int4_soak_b1_rate1.json \
  --artifact artifacts/b4/jetson_int4_soak_b1_rate1_analysis.json
```

On the workstation, with the board's collections and archives copied back (`M` = the verified snapshot):

```bash
for s in cal_fit val_eval; do
  /path/to/server/python benchmarks/scripts/compare_jetson.py --collection artifacts/b4/jetson_int4_${s}_collection.json \
    --output artifacts/b4/jetson_int4_${s}_parity.json
done
/path/to/server/python benchmarks/scripts/compare_jetson.py --collection artifacts/b4/jetson_int4_cal_fit_b4_collection.json \
  --baseline artifacts/b4/jetson_int4_cal_fit_collection.json --output artifacts/b4/jetson_int4_cal_fit_b4_parity.json
/path/to/server/python benchmarks/scripts/refit_calibration.py --row jetson_int4 --model $M
/path/to/server/python benchmarks/scripts/score_b3.py --model $M --rows jetson_int4
/path/to/server/python benchmarks/scripts/plot_b3.py --model $M --add-row jetson_int4 --plots artifacts/b4/plots
```
