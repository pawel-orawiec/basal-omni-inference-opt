"""B2 work item 3: the fused Triton image-prep kernel against the pinned processor.

Parity: every frozen v2 `val_eval` image, in frozen order and batches of 8, is prepared both by the
pinned `Gemma4ImageProcessor` (280 soft tokens) and by the kernel. The kernel's float32 output is
compared with the processor's float32 `pixel_values`. Its BF16 output is compared with those values
after the server's own BF16 cast, which is the tensor the model actually receives. Patch and grid
shapes, position IDs and soft-token counts must be identical.

Timing (Rule 1: 20 warmup and 200 timed batches, synchronized) runs at B = 8 and B = 32 over the
B0 shuffled request sequence. Both paths start from the same in-memory encoded image bytes and
decode them serially on the CPU with the server's own decoder, so decode is identical:

- reference: decode, processor, then the server's `.to(cuda, bfloat16)` upload and cast;
- fused: decode, one pinned upload of `uint8` pixels and weight tables, then the two kernels.

The gate speedup is the full path (decode, prep and host-to-device). Prep alone (from decoded
images) and decode alone are reported so the split is visible.
"""

from __future__ import annotations

import argparse
import json
import random
import time
from collections.abc import Callable
from itertools import cycle, islice
from pathlib import Path
from typing import Any, TypeVar

import numpy as np
import torch
import triton
from basal.media import _image
from PIL import Image
from run_bf16 import benchmark_paths, header, read_split, save_json
from transformers import AutoProcessor

from basal_opt.eval.guards import verified_bytes, worst
from basal_opt.kernels.gemma4_image_prep import Gemma4ImagePrep

ARTIFACTS = Path("artifacts/b2")
BATCHES = (8, 32)
WARMUP = 20
TIMED = 200
Item = TypeVar("Item")


def decode(raw: list[bytes]) -> list[Image.Image]:
    return [_image(data, n) for n, data in enumerate(raw)]


class Reference:
    def __init__(self, processor: Any):
        self.processor = processor

    def __call__(self, images: list[Image.Image]) -> tuple[torch.Tensor, torch.Tensor, list[int]]:
        enc = self.processor(images=images, max_soft_tokens=280, return_tensors="pt")
        return (
            enc["pixel_values"].to("cuda", torch.bfloat16),
            enc["image_position_ids"].to("cuda"),
            list(enc["num_soft_tokens_per_image"]),
        )


class Fused:
    def __init__(self) -> None:
        self.prep = Gemma4ImagePrep("cuda", torch.bfloat16)

    def __call__(self, images: list[Image.Image]) -> tuple[torch.Tensor, torch.Tensor, list[int]]:
        out = self.prep([np.asarray(image) for image in images])
        return out.pixel_values, out.position_ids, out.num_soft_tokens


def parity(processor: Any, raw: list[bytes]) -> dict[str, Any]:
    exact = Gemma4ImagePrep("cuda", torch.float32)
    served = Gemma4ImagePrep("cuda", torch.bfloat16)
    worst_f32 = worst_bf16 = worst_bf16_vs_f32 = 0.0
    mismatched_f32 = mismatched_bf16 = mismatched_positions = mismatched_tokens = 0
    shapes_equal = True
    for start in range(0, len(raw), 8):
        images = decode(raw[start : start + 8])
        enc = processor(images=images, max_soft_tokens=280, return_tensors="pt")
        reference = enc["pixel_values"].cuda()
        cast = reference.to(torch.bfloat16)
        a = exact([np.asarray(image) for image in images])
        b = served([np.asarray(image) for image in images])
        shapes_equal &= a.pixel_values.shape == reference.shape == b.pixel_values.shape
        shapes_equal &= a.position_ids.shape == enc["image_position_ids"].shape
        shapes_equal &= b.position_ids.shape == enc["image_position_ids"].shape
        worst_f32 = worst(worst_f32, float((a.pixel_values - reference).abs().max()))
        worst_bf16 = worst(worst_bf16, float((b.pixel_values.float() - cast.float()).abs().max()))
        worst_bf16_vs_f32 = worst(
            worst_bf16_vs_f32, float((b.pixel_values.float() - reference).abs().max())
        )
        mismatched_f32 += int((a.pixel_values != reference).sum())
        mismatched_bf16 += int((b.pixel_values != cast).sum())
        expected = [int(n) for n in enc["num_soft_tokens_per_image"]]
        for out in (a, b):  # float32 and BF16 calls
            mismatched_positions += int((out.position_ids.cpu() != enc["image_position_ids"]).sum())
            mismatched_tokens += sum(
                x != y for x, y in zip(out.num_soft_tokens, expected, strict=True)
            )
    passed = (
        shapes_equal
        and worst_f32 <= 1e-3
        and worst_bf16 <= 1e-3
        and mismatched_positions == 0
        and mismatched_tokens == 0
    )
    return {
        "images": len(raw),
        "batch_size": 8,
        "limit_max_abs_error": 1e-3,
        "float32_vs_processor_max_abs_error": worst_f32,
        "float32_mismatched_values": mismatched_f32,
        "bfloat16_vs_served_bfloat16_max_abs_error": worst_bf16,
        "bfloat16_mismatched_values": mismatched_bf16,
        "bfloat16_vs_processor_float32_max_abs_error_diagnostic": worst_bf16_vs_f32,
        "shapes_identical": shapes_equal,
        "position_id_mismatches": mismatched_positions,
        "soft_token_count_mismatches": mismatched_tokens,
        "status": "passed" if passed else "missed",
    }


def timed(step: Callable[[list[Item]], object], items: list[Item], batch: int) -> dict[str, Any]:
    work = cycle(items)
    for _ in range(WARMUP):
        step(list(islice(work, batch)))
    torch.cuda.synchronize()
    latencies = []
    for _ in range(TIMED):
        data = list(islice(work, batch))
        start = time.perf_counter()
        step(data)
        torch.cuda.synchronize()
        latencies.append(time.perf_counter() - start)
    p50, p95, p99 = np.percentile(latencies, [50, 95, 99]) * 1_000
    return {
        "batch_size": batch,
        "warmup_iterations": WARMUP,
        "timed_iterations": len(latencies),
        "p50_ms": float(p50),
        "p95_ms": float(p95),
        "p99_ms": float(p99),
        "mean_ms": float(np.mean(latencies) * 1_000),
        "images_per_second": batch * len(latencies) / sum(latencies),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--data", default=Path("benchmarks/data"), type=Path)
    args = parser.parse_args()
    paths = benchmark_paths(args.data, "v2")
    provenance = header(args.model, paths.lock)
    provenance.update(gate="B2", work_item="image-prep kernel", triton=triton.__version__)
    frozen = json.loads(paths.lock.read_text())
    rows = read_split(paths.production, "val_eval", frozen["splits"]["val_eval"])
    processor = AutoProcessor.from_pretrained(args.model).image_processor
    raw = [verified_bytes(paths.production / r["image_relpath"], r["image_sha256"]) for r in rows]
    result: dict[str, Any] = {**provenance, "parity": parity(processor, raw)}
    print(result["parity"], flush=True)
    sequence = list(range(len(rows)))
    random.Random(42).shuffle(sequence)
    shuffled = [raw[i] for i in sequence]
    reference, fused = Reference(processor), Fused()
    cases = []
    for batch in BATCHES:
        case: dict[str, Any] = {"batch_size": batch}
        case["decode"] = timed(decode, shuffled, batch)
        case["reference_full"] = timed(lambda r: reference(decode(r)), shuffled, batch)
        case["fused_full"] = timed(lambda r: fused(decode(r)), shuffled, batch)
        # Prep alone: decoded images held in memory, so only processing and upload are timed.
        held = decode(shuffled[: max(BATCHES) * 4])
        case["reference_prep"] = timed(reference, held, batch)
        case["fused_prep"] = timed(fused, held, batch)
        for kind in ("full", "prep"):
            ref, new = case[f"reference_{kind}"], case[f"fused_{kind}"]
            case[f"speedup_{kind}_p50"] = ref["p50_ms"] / new["p50_ms"]
            case[f"speedup_{kind}_throughput"] = new["images_per_second"] / ref["images_per_second"]
        cases.append(case)
        print({k: v for k, v in case.items() if k.startswith("speedup")}, flush=True)
    gate = next(case for case in cases if case["batch_size"] == 8)["speedup_full_p50"]
    result.update(
        timing=cases,
        timing_sequence_seed=42,
        decode="serial CPU decode with basal.media._image in both paths (identical)",
        torch_cpu_threads=torch.get_num_threads(),
        speedup_target_b8=3.0,
        speedup_status_b8="passed" if gate >= 3.0 else "missed",
    )
    save_json(ARTIFACTS / "image_prep.json", result)


if __name__ == "__main__":
    main()
