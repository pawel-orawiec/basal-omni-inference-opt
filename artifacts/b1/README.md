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
```
