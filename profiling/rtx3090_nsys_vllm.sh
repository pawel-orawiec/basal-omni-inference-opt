#!/usr/bin/env bash
# Nsight Systems capture of the B0 vLLM BF16 HTTP path; the vLLM worker opens the capture range.
set -euo pipefail

if [[ $# != 2 ]]; then
    echo "Usage: $0 /path/to/vllm/python /path/to/verified/model" >&2
    exit 2
fi

mkdir -p build/b1
for concurrency in 1 32; do
    output="build/b1/vllm-c${concurrency}"
    nsys profile --capture-range=cudaProfilerApi --capture-range-end=stop \
        --trace=cuda,nvtx --cuda-graph-trace=node --sample=none --cpuctxsw=none \
        --force-overwrite=true --output="$output" "$1" profiling/profile_vllm.py \
        --model "$2" --concurrency "$concurrency" --metadata "$output.metadata.json"
    nsys export --type=sqlite --force-overwrite=true --output="$output.sqlite" "$output.nsys-rep"
done
