"""Compare GPU DRAM traffic of the reference and fused image-prep paths (B2 item 3)."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import subprocess
import sys
from pathlib import Path
from shlex import join
from typing import Any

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


def summarize(csv_path: Path, metadata_path: Path) -> dict[str, Any]:
    metadata = json.loads(metadata_path.read_text())
    rows = read(csv_path)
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
        "source_csv_sha256": hashlib.sha256(csv_path.read_bytes()).hexdigest(),
        "kernels": kernels,
        "kernel_time_ns": sum(number(row[TIME]) for row in rows),
        "dram_bytes": dram,
        "host_to_device_bytes": metadata["host_to_device_bytes"],
        "dram_plus_host_to_device_bytes": dram + metadata["host_to_device_bytes"],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("build", type=Path, help="directory holding image-prep-*-b8.{csv,...}")
    parser.add_argument("output", type=Path)
    parser.add_argument("--ncu", default="/usr/local/cuda-13.0/bin/ncu")
    args = parser.parse_args()
    paths = {
        name: summarize(
            args.build / f"image-prep-{name}-b8.csv",
            args.build / f"image-prep-{name}-b8.metadata.json",
        )
        for name in ("reference", "fused")
    }
    reference, fused = paths["reference"], paths["fused"]
    result = {
        "ncu": subprocess.check_output([args.ncu, "--version"], text=True).strip(),
        "parse_command": join([sys.executable, *sys.argv]),
        "capture_wrapper": "profiling/rtx3090_ncu_image_prep.sh",
        "clock_control": "none",
        "cache_control": "all",
        "paths": paths,
        "dram_ratio_reference_over_fused": reference["dram_bytes"] / fused["dram_bytes"],
        "total_ratio_reference_over_fused": (
            reference["dram_plus_host_to_device_bytes"] / fused["dram_plus_host_to_device_bytes"]
        ),
        "lower_dram_traffic": fused["dram_bytes"] < reference["dram_bytes"],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
