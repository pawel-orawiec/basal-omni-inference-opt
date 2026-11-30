"""B2 PLE ablation inside the vLLM worker: move or compress Gemma 4's per-layer embedding table.

Gemma 4 E4B's per-layer embedding (PLE) table `embed_tokens_per_layer` holds 262,144 rows of
42 x 256 BF16 values (5.6 GB). vLLM looks it up in `embed_input_ids`, outside the compiled and
CUDA-graphed decoder, so the lookup module can be replaced after the weights are loaded and before
vLLM profiles memory and sizes its KV cache.

`BASAL_OPT_PLE` selects the variant when the worker imports this module:

- `offload`: the table lives in pinned host memory; each lookup gathers rows on the CPU and copies
  only those rows to the GPU. Values are bit-identical to the BF16 table.
- `int8`: the table stays on the GPU as symmetric INT8 with one float32 scale per token and
  decoder layer (256 values). Lookups dequantize to BF16.

The patch never edits the installed vLLM package; it wraps a method of the loaded class.
"""

import gc
import os
from typing import Any

import torch
from torch import nn

from basal_opt.runners.vllm_metrics import WorkerMetrics

VARIANT_ENV = "BASAL_OPT_PLE"
VARIANTS = ("offload", "int8")


class OffloadedEmbedding(nn.Module):  # type: ignore[misc]
    """Embedding lookup from a pinned host table, returning rows on the original device."""

    def __init__(self, weight: torch.Tensor) -> None:
        super().__init__()
        self.device = weight.device
        self.dtype = weight.dtype
        # A plain attribute, not a buffer, so no model-wide `.to()` moves it back to the GPU.
        self.table = weight.detach().to("cpu").pin_memory()

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        rows = self.table.index_select(0, ids.to("cpu", torch.long).reshape(-1))
        return rows.to(self.device).reshape(*ids.shape, self.table.shape[1])


def quantize_int8(weight: torch.Tensor, groups: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Symmetric INT8 per (row, group) of a 2-D table, processed in row chunks to bound memory."""
    rows, width = weight.shape
    if width % groups:
        raise ValueError(f"width {width} is not divisible into {groups} groups")
    q = torch.empty((rows, width), dtype=torch.int8, device=weight.device)
    scale = torch.empty((rows, groups), dtype=torch.float32, device=weight.device)
    for start in range(0, rows, 8192):
        block = weight[start : start + 8192].float().view(-1, groups, width // groups)
        amax = block.abs().amax(dim=-1).clamp_min(1e-12)
        s = amax / 127.0
        q[start : start + 8192] = (
            torch.round(block / s.unsqueeze(-1)).clamp(-127, 127).to(torch.int8).view(-1, width)
        )
        scale[start : start + 8192] = s
    return q, scale


class Int8Embedding(nn.Module):  # type: ignore[misc]
    """Embedding lookup from an INT8 table with per (row, group) float32 scales."""

    def __init__(self, weight: torch.Tensor, groups: int) -> None:
        super().__init__()
        self.groups = groups
        self.dtype = weight.dtype
        q, scale = quantize_int8(weight, groups)
        self.register_buffer("q", q, persistent=False)
        self.register_buffer("scale", scale, persistent=False)

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        flat = ids.reshape(-1)
        q = self.q.index_select(0, flat).view(flat.numel(), self.groups, -1).float()
        rows = q * self.scale.index_select(0, flat).unsqueeze(-1)
        return rows.to(self.dtype).reshape(*ids.shape, -1)


def replace_ple(model: nn.Module, variant: str) -> dict[str, Any]:
    """Replace every reference to the PLE table module; return a description of the change."""
    tables = [m for n, m in model.named_modules() if n.endswith("embed_tokens_per_layer")]
    if len(tables) != 1:
        raise RuntimeError(f"expected one per-layer embedding table, found {len(tables)}")
    table = tables.pop()
    weight = table.weight
    shape = list(weight.shape)
    weight_bytes = weight.numel() * weight.element_size()
    layers = int(getattr(model.config.text_config, "num_hidden_layers"))
    before = torch.cuda.memory_allocated()
    replacement: nn.Module
    if variant == "offload":
        replacement = OffloadedEmbedding(weight.data)
    elif variant == "int8":
        replacement = Int8Embedding(weight.data, layers)
    else:
        raise ValueError(f"unknown PLE variant {variant!r}")
    references = 0
    for parent in model.modules():
        for name, child in list(parent.named_children()):
            if child is table:
                setattr(parent, name, replacement)
                references += 1
    del table, weight, replacement
    # vLLM attaches a bound `weight_loader` to the parameter, a reference cycle that only the
    # cycle collector frees.
    gc.collect()
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    freed = torch.cuda.memory_allocated() - before
    if variant == "offload" and freed > -weight_bytes // 2:
        raise RuntimeError(f"the BF16 PLE table was not freed ({freed} bytes changed)")
    return {
        "variant": variant,
        "table_shape": shape,
        "references_replaced": references,
        "table_bytes_bf16": int(weight_bytes),
        "allocated_bytes_change": int(freed),
    }


def install(variant: str) -> None:
    """Wrap Gemma 4's `load_weights` so the PLE table is replaced right after loading."""
    from vllm.model_executor.models.gemma4_mm import Gemma4ForConditionalGeneration

    original = Gemma4ForConditionalGeneration.load_weights
    if getattr(original, "_basal_opt_ple", None):
        return

    def load_weights(self: Any, weights: Any) -> Any:
        loaded = original(self, weights)
        self._basal_opt_ple_report = replace_ple(self, variant)
        return loaded

    setattr(load_weights, "_basal_opt_ple", variant)
    setattr(Gemma4ForConditionalGeneration, "load_weights", load_weights)


class PleWorkerMetrics(WorkerMetrics):
    """`WorkerMetrics` plus a report of the PLE replacement made at load time."""

    def ple_report(self) -> dict[str, Any]:
        model = getattr(self, "model_runner").get_model()
        report = getattr(model, "_basal_opt_ple_report", None)
        if report is None:
            raise RuntimeError("the PLE table was not replaced")
        return dict(report)


_variant = os.environ.get(VARIANT_ENV)
if _variant:
    if _variant not in VARIANTS:
        raise RuntimeError(f"{VARIANT_ENV} must be one of {VARIANTS}, got {_variant!r}")
    install(_variant)
