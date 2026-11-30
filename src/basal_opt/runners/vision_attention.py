"""Select the SDPA kernel for the eager Gemma 4 vision tower only (ADR-0002 Decision 1).

The pinned basal eager backend disables the flash, memory-efficient and cuDNN SDPA kernels for
every Gemma 4 model, to avoid an upstream PyTorch issue with key/value heads expanded from fewer KV
heads. The vision tower has as many KV heads as query heads, so it never passes that layout, yet it
still falls back to the FP32-upcasting math kernel. This patch restores the memory-efficient kernel
in the vision tower's own dtype, and leaves the decoder and the upstream package unchanged.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any
from unittest.mock import patch

import torch
from torch.nn.attention import SDPBackend, sdpa_kernel

VISION_ATTENTION = ("upstream", "efficient_bf16")


@contextmanager
def vision_attention(tower: Any, mode: str) -> Iterator[None]:
    """Run `tower.forward` under the requested SDPA kernel; `upstream` changes nothing."""
    if mode not in VISION_ATTENTION:
        raise ValueError(f"unknown vision attention mode {mode!r}")
    if mode == "upstream":
        yield
        return
    config = tower.config
    if config._attn_implementation != "sdpa":
        raise RuntimeError(f"vision tower uses {config._attn_implementation}, not SDPA")
    if getattr(config, "num_key_value_heads", config.num_attention_heads) != (
        config.num_attention_heads
    ):
        raise RuntimeError("vision tower expands KV heads; the upstream restriction applies")
    if next(tower.parameters()).dtype != torch.bfloat16:
        raise RuntimeError("efficient_bf16 expects a BF16 vision tower")
    original = tower.forward

    def forward(*args: Any, **kwargs: Any) -> Any:
        # Restricting SDPA to one backend raises instead of silently falling back to math.
        with sdpa_kernel([SDPBackend.EFFICIENT_ATTENTION]):
            return original(*args, **kwargs)

    with patch.object(tower, "forward", forward):
        yield
