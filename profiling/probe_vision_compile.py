"""B2 work item 5: `torch.compile` of the E0v vision stage as the reference for a second kernel.

ADR-0002 allows a hand-written Triton kernel for the vision RMSNorm, clamp, residual and cast
chain only if it predicts at least a further 1.25x on the vision stage over the stock compiler.
This probe measures that reference on the E0v path (vision SDPA on the memory-efficient BF16
kernel) for each compile mode:

- Rule 1 timing of the vision stage (`get_image_features`: tower and projector) on pre-uploaded
  `cal_fit` processor outputs with CUDA events, and of the full direct B = 1 request;
- vision-feature error and option-logit parity against eager E0v on the same samples;
- a profiler kernel split, from which the best case for a fused hand kernel is bounded: every
  non-GEMM, non-attention kernel is assumed to collapse to the ADR's lowest DRAM-floor estimate.

It uses `cal_fit` inputs only; it is a go/no-go measurement, not a `val_eval` result.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from collections import defaultdict
from collections.abc import Callable
from pathlib import Path
from typing import Any
from unittest.mock import patch

import numpy as np
import torch
from probe_vision_sdpa import decision, percentiles
from torch.autograd import DeviceType
from torch.profiler import ProfilerActivity, profile

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks" / "scripts"))
from profile_eager import eager_server  # noqa: E402
from run_bf16 import (  # noqa: E402
    BasalDirectRunner,
    benchmark_paths,
    direct,
    header,
    read_split,
    save_json,
)
from run_pilot import request_for  # noqa: E402

from basal_opt.eval.metrics import parity  # noqa: E402
from basal_opt.runners.vision_attention import vision_attention  # noqa: E402

REFERENCE = "e0v_eager"
MODES = {REFERENCE: None, "e0v_compile_default": "default"}
AUTOTUNE = "e0v_compile_max_autotune"
FLOOR_MS = 2.0  # ADR-0002: lowest DRAM-floor estimate for the fused chain, per image
TARGET = 1.25
CATEGORIES = (
    ("fused_attention", re.compile(r"fmha|attention_kernel|flash", re.I)),
    # Inductor's Triton GEMM templates (max-autotune) are named `triton_tem_*`.
    ("gemm", re.compile(r"gemm|cutlass|ampere_.*_tn|sm80_xmma|triton_tem_", re.I)),
)


def category(name: str) -> str:
    return next((label for label, pattern in CATEGORIES if pattern.search(name)), "elementwise")


def kernel_split(stage: Callable[[], Any], calls: int) -> dict[str, Any]:
    torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        for _ in range(calls):
            stage()
        torch.cuda.synchronize()
    by_kernel: dict[str, list[float]] = defaultdict(lambda: [0.0, 0])
    for event in prof.events():
        if event.device_type == DeviceType.CUDA:
            by_kernel[event.name][0] += event.device_time_total
            by_kernel[event.name][1] += 1
    by_category: dict[str, float] = defaultdict(float)
    for kernel, (us, _) in by_kernel.items():
        by_category[category(kernel)] += us
    top = sorted(by_kernel.items(), key=lambda item: item[1][0], reverse=True)[:12]
    return {
        "kernel_ms_per_call": sum(us for us, _ in by_kernel.values()) / calls / 1e3,
        "launches_per_call": sum(n for _, n in by_kernel.values()) / calls,
        "category_ms_per_call": {k: v / calls / 1e3 for k, v in sorted(by_category.items())},
        "top_kernels": [
            {
                "kernel": kernel[:160],
                "category": category(kernel),
                "launches_per_call": n / calls,
                "ms_per_call": us / calls / 1e3,
            }
            for kernel, (us, n) in top
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--data", default=Path("benchmarks/data"), type=Path)
    parser.add_argument("--samples", default=64, type=int)
    parser.add_argument("--warmup", default=20, type=int)
    parser.add_argument("--timed", default=200, type=int)
    parser.add_argument("--autotune", action="store_true", help="also max-autotune-no-cudagraphs")
    parser.add_argument("--output", default=Path("artifacts/b2/vision_compile.json"), type=Path)
    args = parser.parse_args()
    if args.warmup < 20 or args.timed < 200:
        raise ValueError("Rule 1 requires at least 20 warmup and 200 timed iterations")
    modes: dict[str, str | None] = dict(MODES)
    if args.autotune:
        modes[AUTOTUNE] = "max-autotune-no-cudagraphs"

    paths = benchmark_paths(args.data, "v2")
    metadata = header(args.model, paths.lock)
    lock = json.loads(paths.lock.read_text())
    samples = read_split(paths.production, "cal_fit", lock["splits"]["cal_fit"])[: args.samples]
    srv, _ = eager_server(args.model)
    model = srv.backend.model.model
    dtype = srv.backend.model.dtype
    gemma = srv.backend.g4
    eager_features = model.get_image_features

    stage: list[Callable[..., Any]] = [eager_features]
    features: list[torch.Tensor] = []
    inputs: list[tuple[torch.Tensor, torch.Tensor]] = []
    original_media = gemma.media_features

    def media_features(enc: Any) -> Any:
        out = original_media(enc)
        features.append(out["image"].float().cpu())
        if len(inputs) < len(samples):
            inputs.append((enc["pixel_values"].clone(), enc["image_position_ids"].clone()))
        return out

    def get_image_features(*a: Any, **k: Any) -> Any:
        return stage[0](*a, **k)

    runner = BasalDirectRunner(srv, paths.production)
    bodies = [request_for(sample, paths.production)[0] for sample in samples]
    results: dict[str, Any] = {}
    reference: list[Any] = []
    reference_features: list[torch.Tensor] = []
    with (
        vision_attention(model.vision_tower, "efficient_bf16"),
        patch.object(model, "get_image_features", get_image_features),
        patch.object(gemma, "media_features", media_features),
    ):
        for name, mode in modes.items():
            torch._dynamo.reset()
            stage[0] = eager_features if mode is None else torch.compile(eager_features, mode=mode)
            row: dict[str, Any] = {"compile_mode": mode}
            row["first_call_s"] = None
            if inputs:  # compile time, measured on the first saved input
                begin = time.perf_counter()
                with torch.no_grad():
                    stage[0](
                        inputs[0][0].to("cuda").to(dtype), inputs[0][1].to("cuda"), return_dict=True
                    )
                torch.cuda.synchronize()
                row["first_call_s"] = time.perf_counter() - begin
            features.clear()
            outputs = list(runner.run(samples))
            if name == REFERENCE:
                reference = [decision(s, o) for s, o in zip(samples, outputs, strict=True)]
                reference_features = list(features)
            else:
                candidate = [decision(s, o) for s, o in zip(samples, outputs, strict=True)]
                row["option_logit_parity_vs_eager"] = parity(reference, candidate)
                row["vision_feature_max_abs_error_vs_eager"] = max(
                    float((test - ref).abs().max())
                    for ref, test in zip(reference_features, features, strict=True)
                )
            device = [(pv.to("cuda").to(dtype), pos.to("cuda")) for pv, pos in inputs]
            vision_ms: list[float] = []
            with torch.no_grad():
                for step in range(args.warmup + args.timed):
                    pv, pos = device[step % len(device)]
                    start = torch.cuda.Event(enable_timing=True)
                    end = torch.cuda.Event(enable_timing=True)
                    start.record()
                    stage[0](pv, pos, return_dict=True)
                    end.record()
                    end.synchronize()
                    if step >= args.warmup:
                        vision_ms.append(start.elapsed_time(end))
                row["vision_stage_timing"] = percentiles(vision_ms)
                calls = [0]

                def one() -> Any:
                    pv, pos = device[calls[0] % len(device)]
                    calls[0] += 1
                    return stage[0](pv, pos, return_dict=True)

                row["kernel_split"] = kernel_split(one, 24)
            request_ms: list[float] = []
            for step in range(args.warmup + args.timed):
                torch.cuda.synchronize()
                begin = time.perf_counter()
                direct(srv, bodies[step % len(bodies)])
                torch.cuda.synchronize()
                if step >= args.warmup:
                    request_ms.append((time.perf_counter() - begin) * 1e3)
            row["direct_request_timing"] = percentiles(request_ms)
            row["direct_decisions_per_s"] = 1e3 / float(np.mean(request_ms))
            results[name] = row
            print(name, json.dumps({k: v for k, v in row.items() if k != "kernel_split"}))

    eager = results[REFERENCE]
    best = min(
        (n for n in results if n != REFERENCE),
        key=lambda n: results[n]["vision_stage_timing"]["p50_ms"],
    )
    for row in results.values():
        for key in ("vision_stage_timing", "direct_request_timing"):
            row[f"{key}_p50_speedup_vs_eager"] = eager[key]["p50_ms"] / row[key]["p50_ms"]
    compiled = results[best]
    stage_ms = compiled["vision_stage_timing"]["p50_ms"]
    split = compiled["kernel_split"]["category_ms_per_call"]
    elementwise = split.get("elementwise", 0.0)
    best_case = stage_ms / max(stage_ms - max(elementwise - FLOOR_MS, 0.0), 1e-9)
    metadata.update(
        gate="B2",
        probe="vision_compile",
        split="cal_fit",
        sample_ids=[s["sample_id"] for s in samples],
        batch_size=1,
        concurrency=1,
        vision_attention="efficient_bf16 (E0v)",
        warmup_iterations=args.warmup,
        timed_iterations=args.timed,
        torch_compile_reference=best,
        results=results,
        second_kernel_prediction={
            "rule": "fused hand kernel kept only if predicted vision-stage speedup over the "
            "best torch.compile mode is >= 1.25x",
            "compiled_vision_stage_p50_ms": stage_ms,
            "compiled_elementwise_kernel_ms": elementwise,
            "assumed_fused_floor_ms": FLOOR_MS,
            "best_case_speedup_over_compile": best_case,
            "meets_target": best_case >= TARGET,
        },
    )
    save_json(args.output, metadata)
    print(json.dumps(metadata["second_kernel_prediction"], indent=1))


if __name__ == "__main__":
    main()
