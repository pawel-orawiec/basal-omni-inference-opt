#!/usr/bin/env bash
# Nsight Compute DRAM counters for one batch of 8 images through each image-prep path (B2 item 3).
# Caches are flushed before every kernel, so each kernel's DRAM bytes are its own traffic.
set -euo pipefail

if [[ $# != 2 ]]; then
    echo "Usage: $0 /path/to/server/python /path/to/verified/model" >&2
    exit 2
fi

ncu_bin="${BASAL_NCU_BIN:-/usr/local/cuda-13.0/bin/ncu}"
metrics=gpu__time_duration.sum,dram__bytes_read.sum,dram__bytes_write.sum
mkdir -p build/b2
for path in reference fused; do
    output="build/b2/image-prep-${path}-b8"
    "$ncu_bin" --profile-from-start off --clock-control none --cache-control all \
        --kernel-name-base demangled --metrics "$metrics" --force-overwrite --export "$output" \
        "$1" profiling/probe_image_prep.py --model "$2" --path "$path" \
        --metadata "$output.metadata.json"
    "$ncu_bin" --import "$output.ncu-rep" --page raw --csv --print-units base > "$output.csv"
done
