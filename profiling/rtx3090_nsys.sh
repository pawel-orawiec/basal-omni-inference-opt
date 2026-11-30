#!/usr/bin/env bash
set -euo pipefail

if [[ $# != 2 ]]; then
    echo "Usage: $0 /path/to/server/python /path/to/verified/model" >&2
    exit 2
fi

mkdir -p build/b1
for concurrency in 1 32; do
    output="build/b1/eager-c${concurrency}"
    nsys profile --capture-range=cudaProfilerApi --capture-range-end=stop \
        --trace=cuda,nvtx --sample=none --cpuctxsw=none --force-overwrite=true \
        --output="$output" "$1" profiling/profile_eager.py --model "$2" \
        --concurrency "$concurrency" --metadata "$output.metadata.json"
    nsys export --type=sqlite --force-overwrite=true --output="$output.sqlite" "$output.nsys-rep"
done
