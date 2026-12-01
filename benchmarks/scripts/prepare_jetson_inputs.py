"""B4: freeze the exact model inputs of every decision for the Jetson runner.

Each decision goes through the pinned eager server's own path (`run_bf16.direct`: basal's
`media_messages`, the chat template, the answer prefill and the processor at the request's
`max_soft_tokens`). The processor call is captured, and for every decision this script stores:

- the rendered prompt, split at its single image placeholder;
- the processor's resized image, reassembled from its patches as uint8 RGB. It is checked by
  re-patchifying it with the processor's own image processor (no resize), which must reproduce
  `pixel_values` and `image_position_ids` exactly;
- the processor's `input_ids` (reference for the runtime's tokenization) and the option IDs.

The Jetson runner feeds the image with `do_resize: false`, so both platforms see the same
pixels. Labels are not written. Outputs go to a local directory outside git.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any
from unittest.mock import patch

import numpy as np
import torch
from basal import server
from build_dataset import sha256
from PIL import Image
from run_bf16 import benchmark_paths, direct, header, read_split, save_json
from run_pilot import request_for

PLACEHOLDER = "<|image|>"
SPLITS = ("cal_fit", "val_eval")


def reassemble(pixel_values: torch.Tensor, positions: torch.Tensor, patch: int) -> np.ndarray:
    """Processor patches [max_patches, patch*patch*3] → uint8 image [H, W, 3]."""
    valid = (positions >= 0).all(-1)
    count = int(valid.sum())
    if not bool(valid[:count].all()):
        raise RuntimeError("padding patches are not all at the end")
    grid = positions[:count]
    cols, rows = int(grid[:, 0].max()) + 1, int(grid[:, 1].max()) + 1
    if cols * rows != count:
        raise RuntimeError("patch grid is not a full rectangle")
    scaled = pixel_values[:count].double() * 255.0
    values = scaled.round()
    if float((scaled - values).abs().max()) > 1e-3:
        raise RuntimeError("pixel values are not uint8 levels")
    image = values.to(torch.uint8).reshape(rows, cols, patch, patch, 3).permute(0, 2, 1, 3, 4)
    result: np.ndarray = image.reshape(rows * patch, cols * patch, 3).numpy()
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--data", default=Path("benchmarks/data"), type=Path)
    parser.add_argument("--output", required=True, type=Path, help="local directory")
    parser.add_argument("--splits", nargs="+", default=list(SPLITS), choices=SPLITS)
    parser.add_argument("--limit", type=int, help="first N decisions per split (smoke test)")
    parser.add_argument("--artifact", type=Path, help="manifest JSON to write")
    args = parser.parse_args()
    paths = benchmark_paths(args.data, "v2")
    provenance = header(args.model, paths.lock)
    frozen = json.loads(paths.lock.read_text())
    flags = server.parser().parse_args(
        [
            "--model",
            str(args.model),
            "--mode",
            "eager",
            "--eager-forward",
            "basal",
            "--media",
            "on",
            "--orders",
            "1",
            "--dtype",
            "bfloat16",
            "--device",
            "cuda",
        ]
    )
    srv = server.Server(flags)
    proc = srv.backend.proc
    images_proc = proc.image_processor
    patch_size = int(images_proc.patch_size)
    processor = type(proc)
    original_call = processor.__call__
    original_media = srv.backend.run_media
    captured: list[tuple[dict[str, Any], dict[str, torch.Tensor]]] = []
    option_ids: list[list[int]] = []

    def capture(self: Any, *positional: Any, **keyword: Any) -> Any:
        encoding = original_call(self, *positional, **keyword)
        tensors = {k: v.detach().cpu() for k, v in encoding.items() if torch.is_tensor(v)}
        captured.append((keyword, tensors))
        return encoding

    def media(messages: Any, ids: Any, *rest: Any) -> Any:
        option_ids.extend([list(map(int, row)) for row in ids])
        return original_media(messages, ids, *rest)

    image_dir = args.output / "images"
    image_dir.mkdir(parents=True, exist_ok=True)
    summary: dict[str, Any] = {}
    with (
        patch.object(processor, "__call__", capture),
        patch.object(srv.backend, "run_media", media),
    ):
        for name in args.splits:
            rows = read_split(paths.production, name, frozen["splits"][name])[: args.limit]
            records, token_rows = [], []
            for row in rows:
                captured.clear()
                option_ids.clear()
                direct(srv, request_for(row, paths.production)[0])
                if len(captured) != 1 or len(option_ids) != 1:
                    raise RuntimeError(f"expected one processor call for {row['sample_id']}")
                keyword, enc = captured[0]
                (text,) = keyword["text"]
                (soft,) = {keyword["images_kwargs"]["max_soft_tokens"]}
                if text.count(PLACEHOLDER) != 1:
                    raise RuntimeError(f"{row['sample_id']}: expected one image placeholder")
                before, after = text.split(PLACEHOLDER)
                pixels, positions = enc["pixel_values"][0], enc["image_position_ids"][0]
                image = reassemble(pixels, positions, patch_size)
                again = images_proc(
                    images=[Image.fromarray(image)],
                    do_resize=False,
                    max_soft_tokens=soft,
                    return_tensors="pt",
                )
                if not (
                    torch.equal(again["pixel_values"][0], pixels)
                    and torch.equal(again["image_position_ids"][0], positions)
                ):
                    raise RuntimeError(
                        f"{row['sample_id']}: the reassembled image does not round-trip"
                    )
                file = image_dir / f"{row['sample_id']}.png"
                Image.fromarray(image).save(file)
                ids = enc["input_ids"][0].to(torch.int32).numpy()
                token_rows.append(ids)
                records.append(
                    {
                        "sample_id": row["sample_id"],
                        "decision_type": row["decision_type"],
                        "n_options": len(option_ids[0]),
                        "option_token_ids": option_ids[0],
                        "text_before_image": before,
                        "text_after_image": after,
                        "image": f"images/{file.name}",
                        "image_sha256": sha256(file),
                        "image_height": int(image.shape[0]),
                        "image_width": int(image.shape[1]),
                        "max_soft_tokens": int(soft),
                        "input_ids_sha256": hashlib.sha256(ids.tobytes()).hexdigest(),
                        "input_tokens": int(ids.size),
                    }
                )
            manifest = args.output / f"{name}.jsonl"
            manifest.write_text("".join(json.dumps(r) + "\n" for r in records))
            offsets = np.cumsum([0] + [len(t) for t in token_rows])
            np.savez(
                args.output / f"{name}_input_ids.npz",
                sample_ids=np.array([r["sample_id"] for r in records]),
                offsets=offsets,
                input_ids=np.concatenate(token_rows),
            )
            summary[name] = {
                "decisions": len(records),
                "manifest_sha256": sha256(manifest),
                "input_ids_sha256": sha256(args.output / f"{name}_input_ids.npz"),
                "images_sha256": hashlib.sha256(
                    "".join(r["image_sha256"] for r in records).encode()
                ).hexdigest(),
                "image_sizes": sorted(
                    {(r["image_height"], r["image_width"]) for r in records}, key=str
                ),
            }
            print(name, json.dumps(summary[name]), flush=True)
    if args.artifact is not None:
        save_json(
            args.artifact,
            {
                **provenance,
                "gate": "B4",
                "work_item": "frozen Jetson inputs (exact processor contract)",
                "output": str(args.output),
                "smoke_limit": args.limit,
                "patch_size": patch_size,
                "splits": summary,
            },
        )


if __name__ == "__main__":
    main()
