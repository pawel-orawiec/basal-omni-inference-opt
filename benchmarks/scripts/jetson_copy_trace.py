"""B4: host-to-GPU copies per request on the image path, from nsys traces of `bench_jetson.py`.

Reads two nsys SQLite exports of the timed loop only (`--profile-window`, nsys
`--capture-range=cudaProfilerApi`): one with the runtime's device-copy image path and one with
the copy-free path (`--zero-copy`, runtime patch 0004). For each, counts the memcopies by
direction and size, per timed request, and lists the kernels that read the image. It also
carries over the process CPU time of each run. Those runs are profiled; Rule-1 latency comes from
the separate unprofiled runs. Runs on the Jetson (Python 3.10, standard library only).
"""

from __future__ import annotations

import argparse
import json
import sqlite3
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from run_jetson import board, run, sha256

from basal_opt.common.platform import require_platform_architecture
from basal_opt.common.provenance import command_line


def copies(database: Path) -> dict[str, Any]:
    """Memcopies in the capture, grouped by direction and byte size."""
    with sqlite3.connect(database) as db:
        kinds = dict(db.execute("SELECT id, label FROM ENUM_CUDA_MEMCPY_OPER").fetchall())
        rows = db.execute(
            "SELECT copyKind, bytes, end - start FROM CUPTI_ACTIVITY_KIND_MEMCPY"
        ).fetchall()
        kernels = db.execute(
            "SELECT s.value, COUNT(*), SUM(k.end - k.start) FROM CUPTI_ACTIVITY_KIND_KERNEL k "
            "JOIN StringIds s ON s.id = k.shortName GROUP BY s.value"
        ).fetchall()
    by_kind: dict[str, dict[str, Any]] = {}
    for kind, size, duration in rows:
        entry = by_kind.setdefault(
            kinds.get(kind, str(kind)), {"count": 0, "bytes": 0, "ns": 0, "sizes": Counter()}
        )
        entry["count"] += 1
        entry["bytes"] += size
        entry["ns"] += duration
        entry["sizes"][size] += 1
    for entry in by_kind.values():
        entry["sizes"] = {str(k): v for k, v in sorted(entry["sizes"].items(), reverse=True)}
    image_kernels = {
        name: {"count": count, "ns": ns}
        for name, count, ns in kernels
        if "normalize" in name.lower() or "patch" in name.lower()
    }
    return {"by_kind": by_kind, "image_kernels": image_kernels}


def per_request(summary: dict[str, Any], requests: int) -> dict[str, Any]:
    return {
        kind: {
            "count": v["count"] / requests,
            "bytes": v["bytes"] / requests,
            "us": v["ns"] / requests / 1000.0,
        }
        for kind, v in summary["by_kind"].items()
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device-copy", required=True, nargs=2, metavar=("SQLITE", "BENCH_JSON"))
    parser.add_argument("--zero-copy", required=True, nargs=2, metavar=("SQLITE", "BENCH_JSON"))
    parser.add_argument("--artifact", required=True, type=Path)
    args = parser.parse_args()
    require_platform_architecture("jetson_edge_verified")
    paths: dict[str, Any] = {}
    for name, (database, bench_file) in (
        ("device_copy", args.device_copy),
        ("zero_copy", args.zero_copy),
    ):
        bench = json.loads(Path(bench_file).read_text())
        if bench["image_path"] != name or not bench["profile_window"]:
            raise ValueError(f"{bench_file} is not a profiled {name} run")
        summary = copies(Path(database))
        requests = bench["timed_requests"]
        paths[name] = {
            "trace": {"path": str(database), "sha256": sha256(Path(database))},
            "bench": {"path": str(bench_file), "git_commit": bench["git_commit"]},
            "power": bench["power"],
            "batch_size": bench["batch_size"],
            "timed_requests": requests,
            "copies_total": summary["by_kind"],
            "copies_per_request": per_request(summary, requests),
            "image_kernels": summary["image_kernels"],
            "process_cpu": bench["process_cpu"],
            "latency_ms_per_request_profiled": bench["latency_ms_per_request"],
        }
    host_to_device = {
        name: p["copies_per_request"].get("Host-to-Device", {"count": 0, "bytes": 0})
        for name, p in paths.items()
    }
    record = {
        "schema_version": "1.0",
        "gate": "B4",
        "platform": "jetson_edge_verified",
        "git_commit": run(["git", "rev-parse", "HEAD"]),
        "git_dirty": bool(run(["git", "status", "--porcelain", "--untracked-files=no"])),
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "command": command_line(),
        "hardware": board(),
        "paths": paths,
        "host_to_device_per_request": {
            "device_copy": host_to_device["device_copy"],
            "zero_copy": host_to_device["zero_copy"],
            "removed_count": host_to_device["device_copy"]["count"]
            - host_to_device["zero_copy"]["count"],
            "removed_bytes": host_to_device["device_copy"]["bytes"]
            - host_to_device["zero_copy"]["bytes"],
        },
    }
    args.artifact.parent.mkdir(parents=True, exist_ok=True)
    args.artifact.write_text(json.dumps(record, indent=2) + "\n")
    print(json.dumps(record["host_to_device_per_request"], indent=1))


if __name__ == "__main__":
    main()
