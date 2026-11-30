"""Serve the fused Triton image prep inside the pinned processor (B2 work item 3, end to end).

The pinned engine calls its `Gemma4Processor`, which calls `image_processor(images, **kwargs)` and
expands the image placeholder from `num_soft_tokens_per_image`. This swaps only that image
processor for one that returns the kernel's BF16 `pixel_values` and position IDs already on the
GPU, so the engine's later `.to(device, bfloat16)` does nothing. Text, tokenization and the model
are unchanged. Calls the kernel does not cover (another soft-token budget, or no images) go to the
original processor.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any
from unittest.mock import patch

import numpy as np
import torch

from basal_opt.kernels.gemma4_image_prep import MAX_PATCHES, Gemma4ImagePrep

IMAGE_PREP = ("processor", "triton")


class FusedImageProcessor:
    """Stands in for the processor's `image_processor`; everything else is delegated."""

    def __init__(self, original: Any, device: torch.device | str, dtype: torch.dtype):
        self._original = original
        self._prep = Gemma4ImagePrep(device, dtype)
        self.calls = 0

    def __getattr__(self, name: str) -> Any:
        return getattr(self._original, name)

    def __call__(self, images: Any, **kwargs: Any) -> Any:
        from transformers.feature_extraction_utils import BatchFeature
        from transformers.image_utils import make_flat_list_of_images

        flat = make_flat_list_of_images(images) if images is not None else []
        budget = kwargs.get("max_soft_tokens") or self._original.max_soft_tokens
        if not flat or budget * 9 != MAX_PATCHES:
            return self._original(images, **kwargs)
        rgb = [image if image.mode == "RGB" else image.convert("RGB") for image in flat]
        out = self._prep([np.asarray(image) for image in rgb])
        self.calls += 1
        return BatchFeature(
            data={
                "pixel_values": out.pixel_values,
                "image_position_ids": out.position_ids,
                "num_soft_tokens_per_image": out.num_soft_tokens,
            }
        )


@contextmanager
def image_prep(processor: Any, mode: str, dtype: torch.dtype = torch.bfloat16) -> Iterator[Any]:
    """Yield the active image processor; `processor` leaves the pinned one in place."""
    if mode not in IMAGE_PREP:
        raise ValueError(f"unknown image prep mode {mode!r}")
    if mode == "processor":
        yield processor.image_processor
        return
    fused = FusedImageProcessor(processor.image_processor, "cuda", dtype)
    with patch.object(processor, "image_processor", fused):
        yield fused
