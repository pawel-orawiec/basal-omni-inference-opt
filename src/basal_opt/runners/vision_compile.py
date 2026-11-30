"""B2 row E0v+compile: the eager server's vision stage under `torch.compile` (ADR-0002 Decision 4).

The vision stage is `get_image_features` on the pinned Gemma 4 model (tower and projector). The
compiled callable replaces it on the model instance only; the decoder, the readout and the server
are unchanged. `off` changes nothing.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any
from unittest.mock import patch

VISION_COMPILE = ("off", "default", "max-autotune-no-cudagraphs")


@dataclass
class CompiledStage:
    mode: str
    calls: int = 0


@contextmanager
def vision_compile(model: Any, mode: str) -> Iterator[CompiledStage]:
    """Run `model.get_image_features` through `torch.compile(mode=mode)` inside the block."""
    if mode not in VISION_COMPILE:
        raise ValueError(f"unknown vision compile mode {mode!r}")
    stage = CompiledStage(mode)
    if mode == "off":
        yield stage
        return
    import torch

    compiled = torch.compile(model.get_image_features, mode=mode)

    def get_image_features(*args: Any, **kwargs: Any) -> Any:
        stage.calls += 1
        return compiled(*args, **kwargs)

    with patch.object(model, "get_image_features", get_image_features):
        yield stage
