# B1 eager HTTP profiling

Both RTX 3090 BF16 captures used one image and one decision per request, with 32 warmups and the same 64 request IDs from the frozen v2 benchmark. CUDA activity was attributed to NVTX stages by runtime correlation ID. CUDA activity shares use summed GPU durations. Host medians measure elapsed NVTX ranges and can include GPU waits. These are profiler captures. The [B0 timing results](../b0/v2/README.md) give the synchronized latency and throughput baselines.

| Eager stage | C = 1 host median per range (ms) | C = 32 host median per range (ms) | C = 1 CUDA activity share | C = 32 CUDA activity share |
| --- | ---: | ---: | ---: | ---: |
| Image decode | 2.367 | 3.301 | 0% | 0% |
| Image processing | 3.865 | 5.171 | 0% | 0% |
| Vision input transfer | 0.297 | 0.349 | 0.135% | 0.139% |
| Vision encoder | 117.874 | 118.346 | 68.840% | 68.837% |
| Image projection | 0.152 | 0.153 | 0.027% | 0.027% |
| Token and PLE embedding | 0.622 | 0.631 | 0.438% | 0.438% |
| Decoder prefill | 68.441 | 68.407 | 30.536% | 30.535% |
| Option readout | 0.183 | 0.184 | 0.006% | 0.007% |
| Temperature scaling | 0.050 | 0.115 | 0% | 0% |
| Unattributed | — | — | 0.018% | 0.018% |

The fraction of capture wall time without recorded CUDA kernel, copy or memset activity fell from 30.33% at C = 1 to 15.53% at C = 32. The vision encoder remained the largest GPU stage at both concurrency levels. Option readout used below 0.01% of recorded CUDA activity in each capture. [C = 1 trace summary](eager-c1.json) · [C = 32 trace summary](eager-c32.json)

## Vision softmax kernel sample

Nsight Compute replayed the first two matching FP32 vision softmax launches at each concurrency. Both used a 30,240-block grid with 1,024 threads per block. Clock and cache controls were disabled for the replays.

| Concurrency | Combined read and write rate per launch | Share of 936 GB/s nominal peak | Measured SM throughput |
| ---: | ---: | ---: | ---: |
| 1 | 675.04–675.05 GB/s | 72.1% | 35.03–35.07% |
| 32 | 670.31–673.39 GB/s | 71.6–71.9% | 35.10–35.13% |

Each sampled launch read and wrote roughly 305 MB apiece. This measures one kernel family under replay. The vLLM trace, the rest of the kernel counter matrix, and the B2 optimization ADR remain open. [C = 1 counters](eager-softmax-c1-ncu.json) · [C = 32 counters](eager-softmax-c32-ncu.json)

## Counters for one full request

Nsight Compute recorded every kernel of the first timed request (`mm-v2-val_eval-0730`) after the 32 B0 warmups: 6,748 launches and 164.52 ms of summed kernel time. Application replay ran the process 11 times and matched the same 6,748 kernels in every pass. Clocks and caches were left uncontrolled. The eager server runs one request at a time, and the two Nsight Systems traces had identical kernel counts, so these per-kernel counters stand for both concurrency levels.

Each launch is placed on a roofline against the nominal RTX 3090 peaks: 936 GB/s DRAM, 35.6 FP32 TFLOPS and 71 BF16 tensor TFLOPS with FP32 accumulation. A launch is compute- or memory-bound when the larger utilization reaches 0.6, and latency-bound otherwise. Nsight Compute's own SM and tensor-pipe percentages read about 41% for the large BF16 GEMMs, while their counted FLOPs reach 95–100% of the FP32-accumulate peak. That is consistent with GeForce Ampere's half-rate FP32-accumulate tensor path, so the roofline uses counted FLOPs and bytes.

| Stage | Kernel ms | Share | Tensor GFLOP | FP32 GFLOP | DRAM GB | Compute / memory utilization | Time compute / memory / latency-bound |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Vision encoder | 113.76 | 69.14% | 776 | 531 | 73.13 | 0.23 / 0.69 | 21.7% / 73.5% / 4.8% |
| Token and PLE embedding | 0.75 | 0.45% | 21 | 0 | 0.35 | 0.40 / 0.50 | 48.4% / 45.9% / 5.7% |
| Decoder prefill | 49.93 | 30.35% | 1,888 | 37 | 16.31 | 0.55 / 0.35 | 47.0% / 21.2% / 31.9% |
| Image projection, readout, other | 0.09 | 0.06% | 2 | 0 | 0.01 | — | — |

In the vision encoder, the FP32 softmax, mask add, both FP32 `sgemm` products, `where`, `isneginf` and most BF16 casts take about 70% of kernel time. These kernels belong to the math attention fallback. Together they move about 73 GB of DRAM traffic per image, which alone needs about 78 ms at the nominal 936 GB/s peak. In the decoder, the large BF16 GEMMs run at the tensor ceiling (utilization 0.95–1.01) and take about half of decoder kernel time. Decoder attention through `sgemm` takes about 2–3%, and many small elementwise and copy kernels take most of the rest. [Per-stage and per-kernel counters](eager-request-c1-ncu.json)

## Why the vision encoder runs in FP32

The vision tower holds BF16 weights and computes BF16 Q, K and V. The pinned eager backend disables the flash, memory-efficient and cuDNN SDPA kernels for every Gemma 4 model, which works around an upstream PyTorch issue with expanded KV heads. The vision tower's masked attention then falls back to the math kernel. In PyTorch 2.11, that kernel upcasts BF16 to FP32 and materializes a 12 × 2520 × 2520 FP32 score matrix in each of the 16 layers. This accounts for the FP32 `sgemm`, mask-add, `where`/`isneginf` and softmax kernels at the top of the eager trace. The vision tower has as many KV heads as query heads (12), so it never passes the expanded view the upstream workaround targets.

The eager readout multiplies the final hidden state by the option-code rows only. The full 262,144-entry vocabulary head is never computed, and the readout stays below 0.01% of CUDA activity.

## Vision SDPA kernel probe

This probe changes only the vision tower's attention kernel. It used 64 calibration-split v2 inputs at B = 1, with 20 warmups and 200 timed iterations per row. Vision timings use CUDA events on pre-uploaded processor outputs. Request timings are synchronized wall time for the full direct eager request. Parity is measured against the upstream math kernel in the same process.

| Vision attention | Vision p50 ms | Request p50 / p95 / p99 ms | Decisions/s | Extra vision allocation | Centered logit max / RMSE | Mean KL | Top-1 flips |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Math, FP32 upcast (upstream) | 116.50 | 179.23 / 186.92 / 187.65 | 5.55 | 729 MB | — | — | — |
| Memory-efficient, FP32 | 75.40 | 138.25 / 144.62 / 148.15 | 7.20 | 80 MB | 0.207 / 0.040 | 5.8e-4 | 0/64 |
| Memory-efficient, BF16 | 41.85 | 104.42 / 110.87 / 111.14 | 9.52 | 62 MB | 0.218 / 0.037 | 4.0e-4 | 1/64 |

The reference row reproduces the B0 direct B = 1 latency (179.56 ms p50). Both alternative kernels change option logits by about the same amount. To locate that drift, the [layer probe](vision_layer_sdpa_probe.json) compared the first vision attention call against float64. The math kernel and the FP32 memory-efficient kernel both land on float64 rounded to BF16 (max 1.56e-2, mean 8.77e-4) and differ in 0.008% of elements. The BF16 kernel reaches a max of 1.93e-2 with the same mean. The end-to-end difference is BF16 rounding amplified through the model, not a kernel error. These are calibration-split probe results. The quality of any adopted kernel must be measured on the full held-out split in B2. [Probe artifact](vision_sdpa_probe.json)

## Reproduce

```bash
profiling/rtx3090_nsys.sh /path/to/server/python /path/to/verified/snapshot
profiling/rtx3090_ncu.sh /path/to/server/python /path/to/verified/snapshot
for c in 1 32; do
  uv run python profiling/parsers/eager_nsys.py \
    "build/b1/eager-c$c.sqlite" "build/b1/eager-c$c.metadata.json" "artifacts/b1/eager-c$c.json"
  uv run python profiling/parsers/vision_softmax_ncu.py \
    "build/b1/eager-softmax-c$c.csv" "build/b1/eager-softmax-c$c.metadata.json" \
    "artifacts/b1/eager-softmax-c$c-ncu.json"
done
profiling/rtx3090_ncu_request.sh /path/to/server/python /path/to/verified/snapshot
uv run python profiling/parsers/request_ncu.py build/b1/eager-request-c1.csv \
  build/b1/eager-request-c1.metadata.json artifacts/b1/eager-request-c1-ncu.json
/path/to/server/python profiling/probe_vision_sdpa.py --model /path/to/verified/snapshot
/path/to/server/python profiling/probe_vision_layer_sdpa.py --model /path/to/verified/snapshot
```
