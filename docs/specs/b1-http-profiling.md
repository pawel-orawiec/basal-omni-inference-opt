# B1 HTTP profiling

Profile the verified B0 v2 eager BF16 HTTP route at concurrency 1 and 32, with one image, one decision and one option order per request. If B0 direct batching misses parity, retain that miss and profile the independent HTTP route under the sequencing decision in the B0 log. Keep direct-batch results out of the HTTP reference.

Use the first 32 warmup and 64 timed-request IDs from the B0 v2 HTTP timing manifest. These are profiler captures and do not replace the B0 latency measurements. Open the profiler capture window at the CUDA profiler API after warmup. Capture the same input order and stage instrumentation at both concurrency levels.

Use nested NVTX ranges to identify decode, processor, host-to-device input transfer, vision tower, image projection and PLE, decoder forward, option readout and temperature scaling. Preserve the upstream request and forward implementation. Count CPU range wall time separately from CUDA activity duration. Attribute CUDA activity by runtime correlation ID, device-wide GPU idle by the union of recorded CUDA intervals in the capture window, and report unattributed work explicitly. Report tracing coverage and concurrency overlap without interpreting overlapping stage sums as an end-to-end latency decomposition.

The first slice captures and parses the eager route. The B1 exit criteria still include the vLLM comparison, Nsight Compute counters and the evidence-based B2 ADR.

## Decision log

- 2026-11-30 decision: Define the eager capture first using the existing BF16 HTTP fixture and request sequence (keeps profiling comparable with B0 and allows stage attribution to be checked before instrumenting vLLM).
- 2026-11-30 decision: Start the verified B = 1 HTTP capture after the B0 batch-width probes missed (the mixed-length and exact-length direct results remain separate misses and are not inputs to B1).
- 2026-11-30 finding: Nsight Systems preflight reports unavailable Linux CPU sampling at perf_event_paranoid 4 (capture CUDA activity and NVTX with sampling and context-switch tracing disabled).
- 2026-11-30 decision: Use Nsight Compute to sample the top eager vision softmax symbol at each concurrency from the same CUDA capture range (two kernel invocations per case, replay cache and clock controls disabled). Treat these as representative kernel counters, with the remaining kernel families and vLLM coverage still open.
- 2026-11-30 finding: The two eager captures covered 64 requests apiece. Vision encoder took 68.84% of CUDA activity at both concurrency levels and decoder prefill about 30.54%. GPU time without a recorded kernel, copy or memset was 30.33% at C = 1 and 15.53% at C = 32. Unattributed CUDA activity was about 0.018% at both.
- 2026-11-30 finding: Nsight Compute succeeded without host changes. The first two matching launches in both Nsight Systems traces belong to vision. Counter replay recorded about 305 MB read and 305 MB written per launch at 670–675 GB/s combined and about 35% of peak sustained SM throughput. These are two launches per concurrency and cover only the sampled softmax family.
