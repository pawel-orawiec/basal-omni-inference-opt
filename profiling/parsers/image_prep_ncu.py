"""Compare GPU memory traffic of the image-prep paths for one batch of 8 images (B2 item 3).

Traffic is kernel DRAM reads and writes from `ncu` (caches flushed per kernel), plus copies that
kernel counters do not see, measured by `nsys`: host-to-device bytes are written once into VRAM,
and device-to-device bytes are read and written. A path with no kernels (the served reference)
has no `ncu` export and counts zero kernel bytes.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import subprocess
from pathlib import Path
from typing import Any

from basal_opt.common.provenance import command_line

TIME = "gpu__time_duration.sum"
READ = "dram__bytes_read.sum"
WRITE = "dram__bytes_write.sum"
UNITS = {TIME: "ns", READ: "byte", WRITE: "byte"}


def number(value: str) -> float:
    return float(value.replace(",", "")) if value else 0.0


def read(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as stream:
        records = csv.DictReader(line for line in stream if not line.startswith("=="))
        units = next(records)
        for name, unit in UNITS.items():
            if units[name] != unit:
                raise ValueError(f"{name}: expected unit {unit!r}, got {units[name]!r}")
        rows = list(records)
    if not rows:
        raise ValueError(f"no profiled kernels in {path}")
    return rows


def copies(path: Path) -> dict[str, float]:
    """`nsys stats` cuda_gpu_mem_size_sum: bytes per copy kind (nsys MB are 10^6 bytes)."""
    with path.open(newline="") as stream:
        records = list(csv.DictReader(stream))
    totals = {"host_to_device_bytes": 0.0, "device_to_device_bytes": 0.0}
    for record in records:
        kind = record["Operation"]
        if "Host-to-Device" in kind:
            totals["host_to_device_bytes"] += number(record["Total (MB)"]) * 1e6
        elif "Device-to-Device" in kind:
            totals["device_to_device_bytes"] += number(record["Total (MB)"]) * 1e6
        else:
            raise ValueError(f"unexpected copy {kind!r} in {path}")
    return totals


def summarize(build: Path, name: str) -> dict[str, Any]:
    stem = build / f"image-prep-{name}-b8"
    metadata = json.loads(stem.with_name(stem.name + ".metadata.json").read_text())
    csv_path = stem.with_suffix(".csv")
    rows = read(csv_path) if csv_path.exists() else []
    copy = copies(stem.with_name(stem.name + "_cuda_gpu_mem_size_sum.csv"))
    kernels: list[dict[str, Any]] = [
        {
            "kernel": row["Kernel Name"],
            "time_ns": number(row[TIME]),
            "dram_read_bytes": number(row[READ]),
            "dram_write_bytes": number(row[WRITE]),
        }
        for row in rows
    ]
    dram = sum(number(row[READ]) + number(row[WRITE]) for row in rows)
    return {
        "path": metadata["path"],
        "metadata": metadata,
        "source_csv_sha256": (hashlib.sha256(csv_path.read_bytes()).hexdigest() if rows else None),
        "kernels": kernels,
        "kernel_time_ns": sum(number(row[TIME]) for row in rows),
        "kernel_dram_bytes": dram,
        "counted_host_to_device_bytes": metadata["host_to_device_bytes"],
        **{f"nsys_{key}": value for key, value in copy.items()},
        "gpu_memory_traffic_bytes": (
            dram + copy["host_to_device_bytes"] + 2 * copy["device_to_device_bytes"]
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("build", type=Path, help="directory holding the image-prep-*-b8 exports")
    parser.add_argument("output", type=Path)
    parser.add_argument("--ncu", default="/usr/local/cuda-13.0/bin/ncu")
    args = parser.parse_args()
    paths = {name: summarize(args.build, name) for name in ("reference", "fused", "unfused_gpu")}
    reference, fused, unfused = paths["reference"], paths["fused"], paths["unfused_gpu"]
    traffic = "gpu_memory_traffic_bytes"
    result = {
        "ncu": subprocess.check_output([args.ncu, "--version"], text=True).strip(),
        "parse_command": command_line(),
        "capture_wrapper": "profiling/rtx3090_ncu_image_prep.sh",
        "clock_control": "none",
        "cache_control": "all",
        "traffic_definition": "kernel DRAM read+write + host-to-device + 2 x device-to-device",
        "paths": paths,
        "versus_served_reference": {
            "kernel_dram_lower": fused["kernel_dram_bytes"] < reference["kernel_dram_bytes"],
            "host_to_device_ratio_reference_over_fused": (
                reference["nsys_host_to_device_bytes"] / fused["nsys_host_to_device_bytes"]
            ),
            "traffic_ratio_reference_over_fused": reference[traffic] / fused[traffic],
        },
        "versus_unfused_gpu_diagnostic": {
            "kernel_dram_ratio_unfused_over_fused": (
                unfused["kernel_dram_bytes"] / fused["kernel_dram_bytes"]
            ),
            "traffic_ratio_unfused_over_fused": unfused[traffic] / fused[traffic],
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
