# ADR 0005 — Default RTX 3090 server configuration

**Status:** Accepted by the owner on 2026-12-01, after Gate B2. Numbers 0003 and 0004 are reserved for the Jetson runtime and the post-quantization calibration recipe ([implementation plan](../IMPLEMENTATION_PLAN.md)).

## Decision

The default way to serve the pinned checkpoint on the RTX 3090 is row **E0v+compile+ple-offload** from [Gate B2](../../artifacts/b2/README.md), started with:

```bash
python -m basal_opt.serve --model /path/to/verified/snapshot [--host ...] [--port ...]
```

The launcher runs the pinned `basal.server` with every one of its own flags available. It fixes the configuration measured in B2:

- the eager engine with `--mode eager --eager-forward basal --orders 1 --dtype bfloat16 --media on`, which keeps BF16 weights with no quantization;
- upstream's `--ple-offload on`, which keeps the 5.64 GB per-layer embedding table in pinned host memory;
- memory-efficient BF16 attention in the vision tower only (ADR-0002 Decision 1);
- `torch.compile` (mode `default`) of the vision stage (ADR-0002 Decision 4).

A conflicting value for any of those flags is refused. Other configurations run `basal.server` directly.

## Why

- **Gate B2a is met by this row**, judged on medians of 3 fresh-process runs without the harness's TCP stall (owner decision). Against E0 it is 2.000× / 2.038× / 2.031× throughput and 2.012× / 2.041× / 2.031× p50 latency at C = 1 / 8 / 32, with 37.8% less peak PyTorch allocation (10,368,597,504 bytes).
- **Quality is unchanged.** It passes the B2 parity rule against E0 on all 800 `val_eval` decisions: mean KL 6.5e-4, Top-1 76.125% (the same as E0), adaptive ECE 0.0384 against 0.0487. Its logits are bit-identical to E0v+compile.
- **No new artifact to maintain.** It uses the pinned checkpoint and upstream basal with two in-process patches. The W4A16 rows save more memory (up to 52.1%) but stay just below 2.0× and need a quantized checkpoint. They remain the low-memory option.

## Consequences

- **The first request compiles the vision stage**, which takes about 24 s on the RTX 3090 (`artifacts/b2/serve_smoke.json`). Later requests run at about 91 ms each, measured sequentially and unsynchronized in the smoke check; the Rule 1 numbers are in the B2 timing artifacts. A deployment that cannot pay that on its first request should send one warm-up request before taking traffic.
- **The host-side row gather is CPU- and memory-sensitive.** One B2 timing run ran 5–11% slower while other work used the workstation's CPU and GPU. Timings of this row belong on an otherwise idle machine.
- **Host memory:** the pinned table needs about 5.6 GB of RAM in addition to the process.
- **Parity:** the smoke check (`benchmarks/scripts/check_serve.py`) starts the launcher as its own process. It confirmed that the served probabilities match the recorded row on 64 `val_eval` requests, with a maximum difference of 1.1e-7 and the same Top-1 answer every time.
- **Gate B3 uses this row** as its BF16 server reference, beside E0. Later B2-style harness timings default to the TCP_NODELAY listener.
- Upgrading basal, PyTorch or the checkpoint invalidates this decision until B2's parity and timing are re-run.
