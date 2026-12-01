"""One batch of 8 `val_eval` images through one image-prep path, inside a profiler capture window.

Run under Nsight Compute by `profiling/rtx3090_ncu_image_prep.sh`, once per path. Both paths are
warmed up first. The capture window holds exactly one batch: decode stays outside it, because it
is CPU work and identical in both paths. The metadata records the host-to-device bytes each path
copies, which `ncu` kernel counters do not see.

The served reference launches no kernels: for a CPU float32 tensor, `.to("cuda", torch.bfloat16)`
converts on the CPU and copies BF16. `unfused_gpu` is a diagnostic only, not the gate reference.
It runs the same contract as separate PyTorch GPU ops (upload `uint8`, torchvision resize, rescale,
patch permute, pad, cast), which is the traffic a GPU port without fusion would pay.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torchvision.transforms.v2 import functional as tvF

sys.path.insert(0, "benchmarks/scripts")
from run_b2_image_prep import Fused, Reference, decode  # noqa: E402
from run_bf16 import benchmark_paths, header, read_split  # noqa: E402
from transformers import AutoProcessor  # noqa: E402

from basal_opt.common.provenance import command_line
from basal_opt.kernels.resample_weights import target_size  # noqa: E402

BATCH = 8


class UnfusedGpu:
    def __call__(self, images: list[Any]) -> tuple[torch.Tensor, torch.Tensor]:
        values, positions = [], []
        for image in images:
            x = torch.from_numpy(np.asarray(image)).to("cuda").permute(2, 0, 1)
            height, width = target_size(image.height, image.width)
            x = tvF.resize(x, [height, width], tvF.InterpolationMode.BICUBIC, antialias=True)
            x = x.float() * 0.00392156862745098
            rows, columns = height // 16, width // 16
            x = x.reshape(3, rows, 16, columns, 16).permute(1, 3, 2, 4, 0).reshape(-1, 768)
            x = torch.nn.functional.pad(x, (0, 0, 0, 2520 - x.shape[0]))
            values.append(x.to(torch.bfloat16))
            grid = torch.stack(
                torch.meshgrid(
                    torch.arange(columns, device="cuda"),
                    torch.arange(rows, device="cuda"),
                    indexing="xy",
                ),
                dim=-1,
            ).reshape(-1, 2)
            positions.append(
                torch.nn.functional.pad(grid, (0, 0, 0, 2520 - grid.shape[0]), value=-1)
            )
        return torch.stack(values), torch.stack(positions)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--data", default=Path("benchmarks/data"), type=Path)
    parser.add_argument("--path", required=True, choices=("reference", "fused", "unfused_gpu"))
    parser.add_argument("--metadata", required=True, type=Path)
    args = parser.parse_args()
    paths = benchmark_paths(args.data, "v2")
    provenance = header(args.model, paths.lock)
    frozen = json.loads(paths.lock.read_text())
    rows = read_split(paths.production, "val_eval", frozen["splits"]["val_eval"])[:BATCH]
    images = decode([(paths.production / row["image_relpath"]).read_bytes() for row in rows])
    processor = AutoProcessor.from_pretrained(args.model).image_processor
    step: Reference | Fused | UnfusedGpu
    if args.path == "reference":
        step = Reference(processor)
        enc = processor(images=images, max_soft_tokens=280, return_tensors="pt")
        # The BF16 conversion happens on the CPU, so BF16 values cross the bus.
        host_to_device = enc["pixel_values"].numel() * 2 + enc["image_position_ids"].nbytes
    elif args.path == "unfused_gpu":
        step = UnfusedGpu()
        host_to_device = sum(image.width * image.height * 3 for image in images)
    else:
        fused = Fused()
        fused(images)
        pixels = sum(image.width * image.height * 3 for image in images)
        host_to_device = pixels + fused.prep.last_table_bytes
        step = fused
    for _ in range(20):
        step(images)
    torch.cuda.synchronize()
    torch.cuda.cudart().cudaProfilerStart()
    step(images)
    torch.cuda.synchronize()
    torch.cuda.cudart().cudaProfilerStop()
    args.metadata.parent.mkdir(parents=True, exist_ok=True)
    args.metadata.write_text(
        json.dumps(
            {
                **provenance,
                "path": args.path,
                "batch_size": BATCH,
                "sample_ids": [row["sample_id"] for row in rows],
                "image_sizes": [[image.width, image.height] for image in images],
                "host_to_device_bytes": host_to_device,
                "command": command_line(),
            },
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
