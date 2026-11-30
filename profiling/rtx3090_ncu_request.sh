#!/usr/bin/env bash
# Nsight Compute counters for every kernel of one steady-state eager request (after the B0 warmup),
# with the NVTX stage stack recorded per launch for stage attribution and roofline classification.
set -euo pipefail

if [[ $# != 2 ]]; then
    echo "Usage: $0 /path/to/server/python /path/to/verified/model" >&2
    exit 2
fi

ncu_bin="${BASAL_NCU_BIN:-/usr/local/cuda-13.0/bin/ncu}"
metrics=(
    gpu__time_duration.sum
    dram__bytes_read.sum
    dram__bytes_write.sum
    dram__throughput.avg.pct_of_peak_sustained_elapsed
    gpu__compute_memory_throughput.avg.pct_of_peak_sustained_elapsed
    sm__throughput.avg.pct_of_peak_sustained_elapsed
    sm__pipe_tensor_op_hmma_cycles_active.avg.pct_of_peak_sustained_elapsed
    sm__ops_path_tensor_src_bf16_dst_fp32.sum
    sm__ops_path_tensor_src_fp16_dst_fp32.sum
    sm__ops_path_tensor_src_fp16_dst_fp16.sum
    sm__sass_thread_inst_executed_op_ffma_pred_on.sum
    sm__sass_thread_inst_executed_op_fadd_pred_on.sum
    sm__sass_thread_inst_executed_op_fmul_pred_on.sum
)
mkdir -p build/b1
output="build/b1/eager-request-c1"
"$ncu_bin" --profile-from-start off --clock-control none --cache-control none \
    --replay-mode application --app-replay-match all \
    --nvtx --kernel-name-base demangled --metrics "$(IFS=,; echo "${metrics[*]}")" \
    --force-overwrite --export "$output" \
    "$1" profiling/profile_eager.py --model "$2" --concurrency 1 --requests 1 --http-timeout 3600 \
    --metadata "$output.metadata.json"
"$ncu_bin" --import "$output.ncu-rep" --page raw --csv --print-units base > "$output.csv"
