"""Summarize B1 eager Nsight Systems SQLite exports and their capture provenance."""

from __future__ import annotations

import argparse
import json
import sqlite3
from bisect import bisect_right
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from shlex import join
from statistics import median
from typing import Any


@dataclass(frozen=True)
class Range:
    start: int
    end: int
    name: str


def union_duration(intervals: list[tuple[int, int]]) -> int:
    end = 0
    total = 0
    for start, stop in sorted(intervals):
        total += max(0, stop - max(end, start))
        end = max(end, stop)
    return total


EAGER_STAGES = frozenset(
    {
        "S1_image_decode",
        "S2_image_prep",
        "S3_vision_input_h2d",
        "S4_vision_encoder",
        "S5a_image_projection",
        "S5b_token_and_ple",
        "S6_llm_prefill",
        "S7a_option_readout",
        "S7b_temperature",
    }
)
VLLM_STAGES = frozenset({"S4_vision_encoder", "S5a_image_projection"})
ENGINES = {
    # expected stage ranges, the range that occurs once per request, label outside every range
    "eager": (EAGER_STAGES, "eager_media_backend", "unattributed"),
    "vllm": (VLLM_STAGES, "S4_vision_encoder", "outside_vision_ranges"),
}


def summarize(db: sqlite3.Connection, count: int, engine: str = "eager") -> dict[str, Any]:
    expected, per_request, outside = ENGINES[engine]
    ranges: dict[int, list[Range]] = defaultdict(list)
    cpu: dict[str, list[int]] = defaultdict(list)
    windows = []
    for tid, start, end, name in db.execute(
        "SELECT n.globalTid,n.start,n.end,COALESCE(n.text,s.value) "
        "FROM NVTX_EVENTS n LEFT JOIN StringIds s ON n.textId=s.id WHERE n.end IS NOT NULL"
    ):
        if name == "b1_http_capture":
            windows.append((start, end))
        elif name and (name.startswith("S") or name == per_request):
            cpu[name].append(end - start)
            if name.startswith("S"):
                ranges[tid].append(Range(start, end, name))
    ((start, end),) = windows
    missing = expected - cpu.keys()
    if missing or len(cpu[per_request]) != count:
        raise ValueError(f"capture coverage mismatch, missing stages {sorted(missing)}")

    lookup = {}
    for tid, row in ranges.items():
        row.sort(key=lambda interval: interval.start)
        lookup[tid] = ([r.start for r in row], row)

    launch_stage = {}
    for correlation, tid, at in db.execute(
        "SELECT correlationId,globalTid,start FROM CUPTI_ACTIVITY_KIND_RUNTIME"
    ):
        if tid not in lookup:
            continue
        starts, row = lookup[tid]
        index = bisect_right(starts, at) - 1
        if index >= 0 and at < row[index].end:
            launch_stage[correlation] = row[index].name

    gpu_ns: Counter[str] = Counter()
    gpu_count: Counter[str] = Counter()
    kernels: Counter[str] = Counter()
    kernel_calls: Counter[str] = Counter()
    copy_bytes: Counter[str] = Counter()
    stage_kernels: dict[str, Counter[str]] = defaultdict(Counter)
    spans = []

    def activity(left: int, right: int, correlation: int) -> tuple[str, int]:
        left, right = max(start, left), min(end, right)
        if right <= left:
            return "outside_capture", 0
        stage = launch_stage.get(correlation, outside)
        duration = right - left
        gpu_ns[stage] += duration
        gpu_count[stage] += 1
        spans.append((left, right))
        return stage, duration

    for left, right, correlation, name in db.execute(
        "SELECT k.start,k.end,k.correlationId,s.value FROM CUPTI_ACTIVITY_KIND_KERNEL k "
        "JOIN StringIds s ON s.id=k.demangledName"
    ):
        stage, duration = activity(left, right, correlation)
        if duration:
            stage_kernels[stage][name] += duration
            kernels[name] += duration
            kernel_calls[name] += 1
    for left, right, correlation, size in db.execute(
        "SELECT start,end,correlationId,bytes FROM CUPTI_ACTIVITY_KIND_MEMCPY"
    ):
        stage, duration = activity(left, right, correlation)
        if duration:
            copy_bytes[stage] += size
    tables = {r[0] for r in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    if "CUPTI_ACTIVITY_KIND_MEMSET" in tables:
        for left, right, correlation in db.execute(
            "SELECT start,end,correlationId FROM CUPTI_ACTIVITY_KIND_MEMSET"
        ):
            activity(left, right, correlation)

    if not spans or not kernels:
        raise ValueError("CUDA activity missing from capture")
    ms = 1e6
    total = sum(gpu_ns.values())
    return {
        "capture_wall_ms": (end - start) / ms,
        "gpu_activity_union_ms": union_duration(spans) / ms,
        "gpu_idle_fraction": 1 - union_duration(spans) / (end - start),
        "sum_cuda_activity_ms": total / ms,
        "stages": {
            name: {
                "host_range_count": len(cpu[name]),
                "host_wall_sum_ms": sum(cpu[name]) / ms,
                "host_wall_median_ms": median(cpu[name]) / ms if cpu[name] else None,
                "cuda_activity_count": gpu_count[name],
                "cuda_duration_sum_ms": gpu_ns[name] / ms,
                "cuda_duration_fraction": gpu_ns[name] / total,
                "cuda_copy_bytes": copy_bytes[name],
            }
            for name in sorted(cpu.keys() | gpu_ns.keys())
        },
        "top_cuda_kernels_by_stage": {
            stage: [
                {"kernel": name, "duration_sum_ms": duration / ms}
                for name, duration in ranking.most_common(5)
            ]
            for stage, ranking in sorted(stage_kernels.items())
        },
        "top_cuda_kernels": [
            {"kernel": name, "count": kernel_calls[name], "duration_sum_ms": duration / ms}
            for name, duration in kernels.most_common(15)
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path)
    parser.add_argument("metadata", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--engine", choices=sorted(ENGINES), default="eager")
    args = parser.parse_args()
    evidence = json.loads(args.metadata.read_text())
    with sqlite3.connect(f"{args.trace.resolve().as_uri()}?mode=ro", uri=True) as db:
        result = summarize(db, len(evidence["capture_sample_ids"]), args.engine)
    import sys

    evidence["parse_command"] = join([sys.executable, *sys.argv])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps({**evidence, **result}, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
