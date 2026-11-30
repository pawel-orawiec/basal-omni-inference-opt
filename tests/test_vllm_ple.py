"""Reference math of the B2 PLE ablation's INT8 per-layer embedding table (runs on CPU)."""

from __future__ import annotations

from typing import Any

import pytest

torch: Any = pytest.importorskip("torch")

from basal_opt.runners.vllm_ple import Int8Embedding, quantize_int8  # noqa: E402


def test_int8_table_error_is_within_half_a_step_per_group() -> None:
    generator = torch.Generator().manual_seed(0)
    weight = (torch.randn(20_000, 6 * 8, generator=generator) * 0.05).to(torch.bfloat16)
    weight[3] = 0
    q, scale = quantize_int8(weight, groups=6)
    assert q.dtype == torch.int8 and scale.shape == (20_000, 6)
    restored = q.view(-1, 6, 8).float() * scale.unsqueeze(-1)
    error = (restored - weight.float().view(-1, 6, 8)).abs()
    assert bool((error <= scale.unsqueeze(-1) / 2 + 1e-7).all())
    assert bool((restored[3] == 0).all())


def test_int8_embedding_lookup_matches_dequantized_rows() -> None:
    weight = torch.linspace(-1, 1, 64 * 12).view(64, 12).to(torch.bfloat16)
    module = Int8Embedding(weight, groups=3)
    ids = torch.tensor([[5, 0, 63], [7, 7, 1]])
    rows = module(ids)
    assert rows.shape == (2, 3, 12) and rows.dtype == torch.bfloat16
    expected = (module.q[ids].view(2, 3, 3, 4).float() * module.scale[ids].unsqueeze(-1)).view(
        2, 3, 12
    )
    assert torch.equal(rows, expected.to(torch.bfloat16))
    assert float((rows.float() - weight[ids].float()).abs().max()) < 2 / 127
