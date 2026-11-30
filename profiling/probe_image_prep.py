"""One batch of 8 `val_eval` images through one image-prep path, inside a profiler capture window.

Run under Nsight Compute by `profiling/rtx3090_ncu_image_prep.sh`, once per path. Both paths are
warmed up first. The capture window holds exactly one batch: decode stays outside it, because it
is CPU work and identical in both paths. The metadata records the host-to-device bytes each path
copies, which `ncu` kernel counters do not see.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from shlex import join

import torch

sys.path.insert(0, "benchmarks/scripts")
from run_b2_image_prep import Fused, Reference, decode  # noqa: E402
from run_bf16 import benchmark_paths, header, read_split  # noqa: E402
from transformers import AutoProcessor  # noqa: E402

BATCH = 8


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--data", default=Path("benchmarks/data"), type=Path)
    parser.add_argument("--path", required=True, choices=("reference", "fused"))
    parser.add_argument("--metadata", required=True, type=Path)
    args = parser.parse_args()
    paths = benchmark_paths(args.data, "v2")
    provenance = header(args.model, paths.lock)
    frozen = json.loads(paths.lock.read_text())
    rows = read_split(paths.production, "val_eval", frozen["splits"]["val_eval"])[:BATCH]
    images = decode([(paths.production / row["image_relpath"]).read_bytes() for row in rows])
    processor = AutoProcessor.from_pretrained(args.model).image_processor
    step: Reference | Fused
    if args.path == "reference":
        step = Reference(processor)
        enc = processor(images=images, max_soft_tokens=280, return_tensors="pt")
        host_to_device = enc["pixel_values"].nbytes + enc["image_position_ids"].nbytes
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
                "command": join([sys.executable, *sys.argv]),
            },
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
