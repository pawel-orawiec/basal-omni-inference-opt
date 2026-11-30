"""Probe vision-tower SDPA kernels against the pinned eager math reference on the RTX 3090.

The pinned eager backend disables the flash, memory-efficient and cuDNN SDPA kernels process-wide
for Gemma 4, so the vision tower's masked attention runs on the math kernel, which upcasts BF16 to
FP32 and materializes the full score matrix. This probe swaps the kernel inside the vision tower
only and measures option-logit parity, vision-feature error and Rule 1 timing. It is B1 evidence
for ADR-0002, not a B2 result: it uses `cal_fit` inputs and does not evaluate `val_eval` quality.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections.abc import Callable, Iterator, Sequence
from contextlib import AbstractContextManager, ExitStack, contextmanager, nullcontext
from pathlib import Path
from typing import Any
from unittest.mock import patch

import numpy as np
import torch
from torch.nn.attention import SDPBackend, sdpa_kernel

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

from basal_opt.eval.metrics import Decision, parity  # noqa: E402
from basal_opt.runners.base import DecisionOutput  # noqa: E402
from basal_opt.runners.base import DecisionSample as Sample  # noqa: E402

REFERENCE = "math_fp32_reference"
Variant = Callable[[], AbstractContextManager[Any]]


@contextmanager
def efficient(dtype: torch.dtype | None) -> Iterator[None]:
    """The memory-efficient SDPA kernel, optionally computing in `dtype` and casting back."""
    original = torch.nn.functional.scaled_dot_product_attention

    def attention(query: Any, key: Any, value: Any, *args: Any, **kwargs: Any) -> Any:
        if dtype is None:
            return original(query, key, value, *args, **kwargs)
        out = original(query.to(dtype), key.to(dtype), value.to(dtype), *args, **kwargs)
        return out.to(query.dtype)

    with (
        sdpa_kernel([SDPBackend.EFFICIENT_ATTENTION]),
        patch.object(torch.nn.functional, "scaled_dot_product_attention", attention),
    ):
        yield


VARIANTS: dict[str, Variant] = {
    REFERENCE: nullcontext,
    "efficient_fp32": lambda: efficient(torch.float32),
    "efficient_bf16": lambda: efficient(None),
}


def percentiles(values: Sequence[float]) -> dict[str, float]:
    p50, p95, p99 = np.percentile(values, [50, 95, 99])
    return {
        "p50_ms": float(p50),
        "p95_ms": float(p95),
        "p99_ms": float(p99),
        "mean_ms": float(np.mean(values)),
    }


def decision(sample: Sample, output: DecisionOutput) -> Decision:
    return Decision(
        sample["decision_type"],
        tuple(sample["options"]),
        sample["ground_truth_index"],
        output.option_logits,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--data", default=Path("benchmarks/data"), type=Path)
    parser.add_argument("--samples", default=64, type=int)
    parser.add_argument("--warmup", default=20, type=int)
    parser.add_argument("--timed", default=200, type=int)
    parser.add_argument("--output", default=Path("artifacts/b1/vision_sdpa_probe.json"), type=Path)
    args = parser.parse_args()
    if args.warmup < 20 or args.timed < 200:
        raise ValueError("Rule 1 requires at least 20 warmup and 200 timed iterations")

    paths = benchmark_paths(args.data, "v2")
    metadata = header(args.model, paths.lock)
    lock = json.loads(paths.lock.read_text())
    samples = read_split(paths.production, "cal_fit", lock["splits"]["cal_fit"])[: args.samples]
    srv, _ = eager_server(args.model)
    tower = srv.backend.model.model.vision_tower
    gemma = srv.backend.g4
    if (
        tower.config._attn_implementation != "sdpa"
        or torch.backends.cuda.mem_efficient_sdp_enabled()
    ):
        raise RuntimeError(
            "expected vision SDPA with the memory-efficient kernel disabled upstream"
        )

    active: list[Variant] = [nullcontext]
    original_forward = tower.forward

    def vision_forward(*a: Any, **k: Any) -> Any:
        with active[0]():
            return original_forward(*a, **k)

    recording = [True]
    features: list[torch.Tensor] = []
    inputs: list[tuple[torch.Tensor, torch.Tensor]] = []
    original_features = gemma.media_features

    def media_features(enc: Any) -> Any:
        out = original_features(enc)
        if not recording[0]:
            return out
        features.append(out["image"].float().cpu())
        if len(inputs) < len(samples):
            inputs.append((enc["pixel_values"].clone(), enc["image_position_ids"].clone()))
        return out

    results: dict[str, Any] = {}
    reference: list[Decision] = []
    reference_features: list[torch.Tensor] = []
    runner = BasalDirectRunner(srv, paths.production)
    bodies = [request_for(sample, paths.production)[0] for sample in samples]
    with ExitStack() as stack:
        stack.enter_context(patch.object(tower, "forward", vision_forward))
        stack.enter_context(patch.object(gemma, "media_features", media_features))
        for name, variant in VARIANTS.items():
            active[0] = variant
            recording[0] = True
            features.clear()
            outputs = list(runner.run(samples))
            row: dict[str, Any] = {}
            finite = all(np.all(np.isfinite(o.option_logits)) for o in outputs)
            row["finite_logits"] = bool(finite)
            if name == REFERENCE:
                reference = [decision(s, o) for s, o in zip(samples, outputs, strict=True)]
                reference_features = list(features)
            elif finite:
                candidate = [decision(s, o) for s, o in zip(samples, outputs, strict=True)]
                row["option_logit_parity"] = parity(reference, candidate)
                errors = [
                    float((test - ref).abs().max())
                    for ref, test in zip(reference_features, features, strict=True)
                ]
                scale = max(float(ref.abs().max()) for ref in reference_features)
                row["vision_feature_max_abs_error"] = max(errors)
                row["vision_feature_reference_max_abs"] = scale
            recording[0] = False

            # Rule 1: vision tower alone on pre-uploaded processor outputs, CUDA events.
            device = [(pv.to("cuda"), pos.to("cuda")) for pv, pos in inputs]
            model = srv.backend.model.model
            dtype = srv.backend.model.dtype
            vision_ms: list[float] = []
            torch.cuda.synchronize()
            base = torch.cuda.memory_allocated()
            torch.cuda.reset_peak_memory_stats()
            with torch.no_grad():  # the patched tower forward applies the active variant
                for step in range(args.warmup + args.timed):
                    pv, pos = device[step % len(device)]
                    start = torch.cuda.Event(enable_timing=True)
                    end = torch.cuda.Event(enable_timing=True)
                    start.record()
                    model.get_image_features(pv.to(dtype), pos, return_dict=True)
                    end.record()
                    end.synchronize()
                    if step >= args.warmup:
                        vision_ms.append(start.elapsed_time(end))
            row["vision_tower_timing"] = percentiles(vision_ms)
            row["vision_peak_extra_allocated_mb"] = (
                torch.cuda.max_memory_allocated() - base
            ) / 2**20

            # Rule 1: full direct B = 1 request (prepare, vision, decoder, readout), synchronized.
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
            print(name, json.dumps(row), flush=True)

    reference_timing = results[REFERENCE]
    for row in results.values():
        for key in ("vision_tower_timing", "direct_request_timing"):
            row[f"{key}_p50_speedup_vs_reference"] = (
                reference_timing[key]["p50_ms"] / row[key]["p50_ms"]
            )
    valid = [int((pos != -1).all(-1).sum()) for _, pos in inputs]
    metadata.update(
        gate="B1",
        probe="vision_sdpa",
        split="cal_fit",
        sample_ids=[s["sample_id"] for s in samples],
        batch_size=1,
        concurrency=1,
        warmup_iterations=args.warmup,
        timed_iterations=args.timed,
        vision_tokens_per_image=int(inputs[0][1].shape[1]),
        valid_vision_patches={"min": min(valid), "max": max(valid)},
        variant_order=list(VARIANTS),
        variants_scope="vision tower SDPA only; decoder, projection and readout unchanged",
        reference=REFERENCE,
        results=results,
    )
    save_json(args.output, metadata)


if __name__ == "__main__":
    main()
