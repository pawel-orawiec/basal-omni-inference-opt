"""Summarize Nsight Compute counters for every kernel of one eager request by stage and kernel."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import subprocess
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from basal_opt.common.provenance import command_line

TIME = "gpu__time_duration.sum"
READ = "dram__bytes_read.sum"
WRITE = "dram__bytes_write.sum"
DRAM_PCT = "dram__throughput.avg.pct_of_peak_sustained_elapsed"
MEMORY_PCT = "gpu__compute_memory_throughput.avg.pct_of_peak_sustained_elapsed"
SM_PCT = "sm__throughput.avg.pct_of_peak_sustained_elapsed"
TENSOR_PCT = "sm__pipe_tensor_op_hmma_cycles_active.avg.pct_of_peak_sustained_elapsed"
TENSOR_OPS = (
    "sm__ops_path_tensor_src_bf16_dst_fp32.sum",
    "sm__ops_path_tensor_src_fp16_dst_fp32.sum",
    "sm__ops_path_tensor_src_fp16_dst_fp16.sum",
)
FFMA = "sm__sass_thread_inst_executed_op_ffma_pred_on.sum"
FADD = "sm__sass_thread_inst_executed_op_fadd_pred_on.sum"
FMUL = "sm__sass_thread_inst_executed_op_fmul_pred_on.sum"
NVTX = "thread Domain:Push/Pop_Range:PL_Type:PL_Value:CLR_Type:Color:Msg_Type:Msg"
UNITS = {TIME: "ns", READ: "byte", WRITE: "byte"}
PERCENT = (DRAM_PCT, MEMORY_PCT, SM_PCT, TENSOR_PCT)
STAGES = (
    "S3_vision_input_h2d",
    "S4_vision_encoder",
    "S5a_image_projection",
    "S5b_token_and_ple",
    "S6_llm_prefill",
    "S7a_option_readout",
    "S7b_temperature",
)
# Nominal GA102 GeForce RTX 3090 figures at boost clock (NVIDIA Ampere GA102 whitepaper). GeForce
# Ampere runs FP32-accumulate tensor math at half the FP16-accumulate rate, so ncu's tensor-pipe and
# SM percentages understate how close BF16 GEMMs are to their ceiling; the roofline uses these.
NOMINAL = {
    "dram_gb_per_s": 936.0,
    "fp32_tflops": 35.6,
    "bf16_tensor_fp32_accumulate_tflops": 71.0,
}
RULE = (
    "Roofline utilization against the nominal peaks: compute = tensor FLOP / (peak tensor rate x "
    "duration) + FP32 FLOP / (peak FP32 rate x duration); memory = DRAM bytes / (peak DRAM rate x "
    "duration). The label is the larger of the two when it reaches 0.6, otherwise 'latency'. Each "
    "launch is labelled alone for stage shares; kernel rows use their summed counters."
)


@dataclass
class Totals:
    launches: int = 0
    duration_ns: float = 0.0
    read: float = 0.0
    write: float = 0.0
    tensor_flop: float = 0.0
    fp32_flop: float = 0.0
    weighted: dict[str, float] | None = None

    def add(self, row: dict[str, str]) -> None:
        duration = number(row[TIME])
        self.launches += 1
        self.duration_ns += duration
        self.read += number(row[READ])
        self.write += number(row[WRITE])
        self.tensor_flop += sum(number(row[name]) for name in TENSOR_OPS)
        self.fp32_flop += 2 * number(row[FFMA]) + number(row[FADD]) + number(row[FMUL])
        weighted = self.weighted if self.weighted is not None else dict.fromkeys(PERCENT, 0.0)
        for name in PERCENT:
            weighted[name] += number(row[name]) * duration
        self.weighted = weighted

    def percent(self, name: str) -> float:
        assert self.weighted is not None
        return self.weighted[name] / self.duration_ns

    def utilization(self) -> tuple[float, float]:
        seconds = self.duration_ns / 1e9
        compute = (
            self.tensor_flop / (NOMINAL["bf16_tensor_fp32_accumulate_tflops"] * 1e12)
            + self.fp32_flop / (NOMINAL["fp32_tflops"] * 1e12)
        ) / seconds
        memory = (self.read + self.write) / (NOMINAL["dram_gb_per_s"] * 1e9) / seconds
        return compute, memory

    def bound(self) -> str:
        compute, memory = self.utilization()
        if max(compute, memory) < 0.6:
            return "latency"
        return "compute" if compute > memory else "memory"

    def summary(self, total_ns: float) -> dict[str, Any]:
        moved = self.read + self.write
        flop = self.tensor_flop + self.fp32_flop
        seconds = self.duration_ns / 1e9
        return {
            "launches": self.launches,
            "duration_us": self.duration_ns / 1e3,
            "duration_fraction": self.duration_ns / total_ns,
            "dram_read_bytes": round(self.read),
            "dram_write_bytes": round(self.write),
            "dram_gb_per_s": moved / seconds / 1e9,
            "nominal_dram_peak_fraction": moved / seconds / 1e9 / NOMINAL["dram_gb_per_s"],
            "dram_throughput_pct": self.percent(DRAM_PCT),
            "memory_throughput_pct": self.percent(MEMORY_PCT),
            "sm_throughput_pct": self.percent(SM_PCT),
            "tensor_pipe_active_pct": self.percent(TENSOR_PCT),
            "tensor_flop": round(self.tensor_flop),
            "fp32_flop": round(self.fp32_flop),
            "achieved_tflops": flop / seconds / 1e12,
            "flop_per_dram_byte": flop / moved if moved else None,
            "roofline_compute_utilization": self.utilization()[0],
            "roofline_memory_utilization": self.utilization()[1],
            "bound": self.bound(),
        }


def number(value: str) -> float:
    return float(value.replace(",", "")) if value else 0.0


def stage(stack: str) -> str:
    names = re.findall(r"<default domain>:([^:]+):", stack)
    return next((name for name in reversed(names) if name in STAGES), "unattributed")


def summarize(rows: list[dict[str, str]], top: int) -> dict[str, Any]:
    total_ns = sum(number(row[TIME]) for row in rows)
    stages: dict[str, Totals] = defaultdict(Totals)
    kernels: dict[str, Totals] = defaultdict(Totals)
    kernel_stages: dict[str, set[str]] = defaultdict(set)
    stage_kernels: dict[str, dict[str, Totals]] = defaultdict(lambda: defaultdict(Totals))
    bound_ns: dict[str, dict[str, float]] = defaultdict(lambda: defaultdict(float))
    for row in rows:
        name, where = row["Kernel Name"], stage(row[NVTX])
        stages[where].add(row)
        kernels[name].add(row)
        kernel_stages[name].add(where)
        stage_kernels[where][name].add(row)
        launch = Totals()
        launch.add(row)
        bound_ns[where][launch.bound()] += launch.duration_ns
    ranked = sorted(kernels.items(), key=lambda item: item[1].duration_ns, reverse=True)
    rest = [totals for _, totals in ranked[top:]]
    return {
        "kernel_launches": len(rows),
        "kernel_duration_sum_us": total_ns / 1e3,
        "stages": {
            name: {
                **totals.summary(total_ns),
                "duration_fraction_by_bound": {
                    label: value / totals.duration_ns
                    for label, value in sorted(bound_ns[name].items())
                },
            }
            for name, totals in sorted(stages.items())
        },
        "top_kernels_by_stage": {
            where: [
                {
                    "kernel": name,
                    "stage_duration_fraction": totals.duration_ns / stages[where].duration_ns,
                    **totals.summary(total_ns),
                }
                for name, totals in sorted(
                    by_name.items(), key=lambda item: item[1].duration_ns, reverse=True
                )[:10]
            ]
            for where, by_name in sorted(stage_kernels.items())
        },
        "top_kernels": [
            {"kernel": name, "stages": sorted(kernel_stages[name]), **totals.summary(total_ns)}
            for name, totals in ranked[:top]
        ],
        "remaining_kernels": {
            "distinct_kernels": len(rest),
            "launches": sum(totals.launches for totals in rest),
            "duration_fraction": sum(totals.duration_ns for totals in rest) / total_ns,
        },
    }


def read(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as stream:
        lines = [line for line in stream if not line.startswith("==")]
    records = csv.DictReader(lines)
    units = next(records)
    for name, unit in {**UNITS, **dict.fromkeys(PERCENT, "%")}.items():
        if units[name] != unit:
            raise ValueError(f"{name}: expected unit {unit!r}, got {units[name]!r}")
    rows = list(records)
    if not rows:
        raise ValueError("no profiled kernels in the export")
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path)
    parser.add_argument("metadata", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--top", type=int, default=25)
    parser.add_argument("--ncu", default="/usr/local/cuda-13.0/bin/ncu")
    args = parser.parse_args()
    metadata = json.loads(args.metadata.read_text())
    if len(metadata["capture_sample_ids"]) != 1:
        raise ValueError("expected a capture of exactly one request")
    rows = read(args.csv)
    metadata.update(
        ncu=subprocess.check_output([args.ncu, "--version"], text=True).strip(),
        parse_command=command_line(),
        capture_wrapper="profiling/rtx3090_ncu_request.sh",
        source_csv_sha256=hashlib.sha256(args.csv.read_bytes()).hexdigest(),
        clock_control="none",
        cache_control="none",
        replay_mode="application",
        nominal_peaks=NOMINAL,
        nominal_peaks_source="NVIDIA Ampere GA102 whitepaper, GeForce RTX 3090 at boost clock",
        bound_rule=RULE,
        flop_counting=(
            "tensor: sm__ops_path_tensor_src_{bf16,fp16}_dst_* (counts 2 per FMA; checked "
            "against a 1024^3 BF16 GEMM = 2^31); fp32: 2 * FFMA + FADD + FMUL thread instructions"
        ),
        **summarize(rows, args.top),
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(metadata, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
