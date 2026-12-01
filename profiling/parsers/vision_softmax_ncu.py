"""Convert the eager vision softmax Nsight Compute CSV to a provenance-bearing artifact."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import subprocess
from pathlib import Path

from basal_opt.common.provenance import command_line

READ = "dram__bytes_read.sum"
WRITE = "dram__bytes_write.sum"
TIME = "gpu__time_duration.sum"
SM = "sm__throughput.avg.pct_of_peak_sustained_elapsed"
BYTE_SCALE = {"byte": 1, "Kbyte": 1e3, "Mbyte": 1e6, "Gbyte": 1e9}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path)
    parser.add_argument("metadata", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--ncu", default="/usr/local/cuda-13.0/bin/ncu")
    args = parser.parse_args()
    metadata = json.loads(args.metadata.read_text())
    with args.csv.open(newline="") as stream:
        rows = csv.DictReader(stream)
        units = next(rows)
        profiles = list(rows)
    if len(profiles) != 2 or not all(
        "cunn_SoftMaxForwardReg" in r["Kernel Name"] for r in profiles
    ):
        raise ValueError("expected two vision softmax kernel invocations")
    if units[SM] != "%" or units[TIME] != "us":
        raise ValueError("unexpected Nsight Compute duration or throughput units")
    kernels = []
    for row in profiles:
        duration = float(row[TIME])
        reads = round(float(row[READ]) * BYTE_SCALE[units[READ]])
        writes = round(float(row[WRITE]) * BYTE_SCALE[units[WRITE]])
        bandwidth = (reads + writes) / (duration * 1000)
        kernels.append(
            {
                "profile_id": row["ID"],
                "kernel": row["Kernel Name"],
                "block_size": row["Block Size"],
                "grid_size": row["Grid Size"],
                "duration_us": duration,
                "dram_read_bytes": reads,
                "dram_write_bytes": writes,
                "dram_total_gb_per_s": bandwidth,
                "nominal_dram_peak_fraction": bandwidth / 936,
                "sm_percent_of_peak_sustained_elapsed": float(row[SM]),
            }
        )
    metadata.update(
        ncu=subprocess.check_output([args.ncu, "--version"], text=True).strip(),
        parse_command=command_line(),
        capture_wrapper="profiling/rtx3090_ncu.sh",
        source_csv_sha256=hashlib.sha256(args.csv.read_bytes()).hexdigest(),
        clock_control="none",
        cache_control="none",
        replay_mode="kernel",
        nominal_dram_peak_gb_per_s=936,
        profiles=kernels,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(metadata, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
