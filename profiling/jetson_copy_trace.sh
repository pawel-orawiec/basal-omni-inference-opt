#!/bin/bash
# B4: nsys traces of the timed loop for the device-copy and copy-free image paths, on the Jetson.
# Run from the repository root on the board:
#   bash profiling/jetson_copy_trace.sh <runtime build dir> <engine root> <inputs dir> [batch size]
set -euo pipefail
RUNTIME=$1 ENGINES=$2 INPUTS=$3 BATCH=${4:-1}
OUT=build/b4/nsys
mkdir -p "$OUT"
for path in device_copy zero_copy; do
  flag=""; [ "$path" = zero_copy ] && flag="--zero-copy"
  nsys profile --trace=cuda --sample=none --cpuctxsw=none --capture-range=cudaProfilerApi \
    --capture-range-end=stop --force-overwrite=true --output="$OUT/${path}_b$BATCH" \
    env PYTHONPATH=src ../venv/bin/python benchmarks/scripts/bench_jetson.py \
      --runtime "$RUNTIME" --engines "$ENGINES" --inputs "$INPUTS" --batch-size "$BATCH" \
      --mode latency --profile-window $flag \
      --tegrastats "$OUT/${path}_b$BATCH.tegrastats.log" --artifact "$OUT/${path}_b$BATCH.bench.json"
  nsys export --type=sqlite --force-overwrite=true --output="$OUT/${path}_b$BATCH.sqlite" \
    "$OUT/${path}_b$BATCH.nsys-rep"
done
PYTHONPATH=src ../venv/bin/python benchmarks/scripts/jetson_copy_trace.py \
  --device-copy "$OUT/device_copy_b$BATCH.sqlite" "$OUT/device_copy_b$BATCH.bench.json" \
  --zero-copy "$OUT/zero_copy_b$BATCH.sqlite" "$OUT/zero_copy_b$BATCH.bench.json" \
  --artifact "artifacts/b4/jetson_copy_trace_b$BATCH.json"
