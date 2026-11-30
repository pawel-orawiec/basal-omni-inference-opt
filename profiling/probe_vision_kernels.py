"""Kernel-time breakdown of the eager vision tower under each vision SDPA kernel on the RTX 3090.

Runs the vision tower alone on pre-uploaded `cal_fit` v2 processor outputs, after warmup, under
the PyTorch profiler, and sums GPU kernel durations by kernel name and category. It shows how much
vision time the attention kernel itself would leave for a custom kernel to win once the upstream
math fallback is replaced. Kernel sums are profiler durations, not Rule 1 latencies; the vision
SDPA probe holds those.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any
from unittest.mock import patch

import torch
from probe_vision_sdpa import VARIANTS
from torch.autograd import DeviceType
from torch.profiler import ProfilerActivity, profile

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks" / "scripts"))
from profile_eager import eager_server  # noqa: E402
from run_bf16 import benchmark_paths, direct, header, read_split, save_json  # noqa: E402
from run_pilot import request_for  # noqa: E402

PROFILED = ("math_fp32_reference", "efficient_bf16")
# Ordered: the first matching pattern names the category.
CATEGORIES = (
    ("fused_attention", re.compile(r"fmha|attention_kernel|flash", re.I)),
    ("fp32_gemm", re.compile(r"sgemm", re.I)),
    ("bf16_gemm", re.compile(r"gemm|cutlass", re.I)),
    ("softmax", re.compile(r"softmax", re.I)),
    ("copy_or_cast", re.compile(r"copy", re.I)),
)


def category(name: str) -> str:
    return next((label for label, pattern in CATEGORIES if pattern.search(name)), "other")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--data", default=Path("benchmarks/data"), type=Path)
    parser.add_argument("--samples", default=8, type=int)
    parser.add_argument("--warmup", default=20, type=int)
    parser.add_argument("--profiled", default=24, type=int, help="profiled vision calls")
    parser.add_argument(
        "--output", default=Path("artifacts/b1/vision_kernel_breakdown.json"), type=Path
    )
    args = parser.parse_args()
    if args.warmup < 20:
        raise ValueError("at least 20 warmup iterations are required")

    paths = benchmark_paths(args.data, "v2")
    metadata = header(args.model, paths.lock)
    lock = json.loads(paths.lock.read_text())
    samples = read_split(paths.production, "cal_fit", lock["splits"]["cal_fit"])[: args.samples]
    srv, _ = eager_server(args.model)
    gemma = srv.backend.g4
    model = srv.backend.model.model
    dtype = srv.backend.model.dtype
    vision = model.vision_tower.config

    inputs: list[tuple[torch.Tensor, torch.Tensor]] = []
    original_features = gemma.media_features

    def media_features(enc: Any) -> Any:
        inputs.append((enc["pixel_values"].clone(), enc["image_position_ids"].clone()))
        return original_features(enc)

    with patch.object(gemma, "media_features", media_features):
        for sample in samples:
            direct(srv, request_for(sample, paths.production)[0])
    device = [(pv.to("cuda").to(dtype), pos.to("cuda")) for pv, pos in inputs]

    results: dict[str, Any] = {}
    for name in PROFILED:
        with torch.no_grad(), VARIANTS[name]():
            for step in range(args.warmup):
                model.get_image_features(*device[step % len(device)], return_dict=True)
            torch.cuda.synchronize()
            with profile(activities=[ProfilerActivity.CUDA]) as prof:
                for step in range(args.profiled):
                    model.get_image_features(*device[step % len(device)], return_dict=True)
                torch.cuda.synchronize()
        by_kernel: dict[str, list[float]] = defaultdict(lambda: [0.0, 0])
        for event in prof.events():
            if event.device_type == DeviceType.CUDA:
                by_kernel[event.name][0] += event.device_time_total
                by_kernel[event.name][1] += 1
        total_us = sum(us for us, _ in by_kernel.values())
        by_category: dict[str, float] = defaultdict(float)
        for kernel, (us, _) in by_kernel.items():
            by_category[category(kernel)] += us
        top = sorted(by_kernel.items(), key=lambda item: item[1][0], reverse=True)[:15]
        results[name] = {
            "kernel_ms_per_call": total_us / args.profiled / 1e3,
            "category_ms_per_call": {
                label: us / args.profiled / 1e3 for label, us in sorted(by_category.items())
            },
            "category_fraction": {
                label: us / total_us for label, us in sorted(by_category.items())
            },
            "top_kernels": [
                {
                    "kernel": kernel,
                    "category": category(kernel),
                    "launches_per_call": count / args.profiled,
                    "ms_per_call": us / args.profiled / 1e3,
                    "fraction": us / total_us,
                }
                for kernel, (us, count) in top
            ],
        }
        print(name, results[name]["kernel_ms_per_call"], dict(by_category), flush=True)

    tokens = int(inputs[0][1].shape[1])
    heads, head_dim = vision.num_attention_heads, vision.head_dim
    layers = vision.num_hidden_layers
    metadata.update(
        gate="B1",
        probe="vision_kernel_breakdown",
        split="cal_fit",
        sample_ids=[s["sample_id"] for s in samples],
        batch_size=1,
        warmup_iterations=args.warmup,
        profiled_vision_calls=args.profiled,
        timing_source="torch.profiler CUDA kernel durations (CUPTI); not a Rule 1 latency",
        category_rule=[label for label, _ in CATEGORIES] + ["other"],
        vision_tokens_per_image=tokens,
        vision_layers=layers,
        vision_heads=heads,
        vision_head_dim=head_dim,
        attention_matmul_flop_per_image=4 * layers * heads * tokens * tokens * head_dim,
        results=results,
    )
    save_json(args.output, metadata)


if __name__ == "__main__":
    main()
