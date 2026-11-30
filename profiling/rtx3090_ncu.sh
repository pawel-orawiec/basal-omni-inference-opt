#!/usr/bin/env bash
set -euo pipefail

if [[ $# != 2 ]]; then
    echo "Usage: $0 /path/to/server/python /path/to/verified/model" >&2
    exit 2
fi

ncu_bin="${BASAL_NCU_BIN:-/usr/local/cuda-13.0/bin/ncu}"
metrics='gpu__time_duration.sum,dram__bytes_read.sum,dram__bytes_write.sum,sm__throughput.avg.pct_of_peak_sustained_elapsed'
mkdir -p build/b1
for concurrency in 1 32; do
    output="build/b1/eager-softmax-c${concurrency}"
    "$ncu_bin" --profile-from-start off --clock-control none --cache-control none \
        --kernel-name-base demangled --kernel-name 'regex:cunn_SoftMaxForwardReg' \
        --launch-count 2 --metrics "$metrics" --force-overwrite --export "$output" \
        "$1" profiling/profile_eager.py --model "$2" --concurrency "$concurrency" \
        --metadata "$output.metadata.json"
    "$ncu_bin" --import "$output.ncu-rep" --page raw --csv > "$output.csv"
done
