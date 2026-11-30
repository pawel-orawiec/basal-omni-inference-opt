"""Compare one vision-layer SDPA call across kernels against a float64 reference.

Captures the first vision attention call of one `cal_fit` v2 request on the pinned eager path and
reports each kernel's error against float64 and against the BF16 rounding floor of float64. The
result separates a kernel's own error from amplification of rounding differences through the model.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any
from unittest.mock import patch

import torch
from torch.nn.attention import SDPBackend, sdpa_kernel

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks" / "scripts"))
from profile_eager import eager_server  # noqa: E402
from run_bf16 import benchmark_paths, direct, header, read_split, save_json  # noqa: E402
from run_pilot import request_for  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--data", default=Path("benchmarks/data"), type=Path)
    parser.add_argument(
        "--output", default=Path("artifacts/b1/vision_layer_sdpa_probe.json"), type=Path
    )
    args = parser.parse_args()
    paths = benchmark_paths(args.data, "v2")
    metadata = header(args.model, paths.lock)
    lock = json.loads(paths.lock.read_text())
    sample = read_split(paths.production, "cal_fit", lock["splits"]["cal_fit"])[0]
    srv, _ = eager_server(args.model)
    sdpa = torch.nn.functional.scaled_dot_product_attention
    grabbed: list[tuple[Any, ...]] = []

    def grab(q: Any, k: Any, v: Any, *a: Any, **kw: Any) -> Any:
        if not grabbed:
            grabbed.append((q.clone(), k.clone(), v.clone(), kw["attn_mask"], kw["scale"]))
        return sdpa(q, k, v, *a, **kw)

    with patch.object(torch.nn.functional, "scaled_dot_product_attention", grab):
        direct(srv, request_for(sample, paths.production)[0])
    q, k, v, mask, scale = grabbed[0]
    ref = sdpa(q.double(), k.double(), v.double(), attn_mask=mask, scale=scale)

    def error(out: Any) -> dict[str, float]:
        delta = (out.double() - ref).abs()
        return {"max_abs": float(delta.max()), "mean_abs": float(delta.mean())}

    with sdpa_kernel([SDPBackend.MATH]):
        math = sdpa(q, k, v, attn_mask=mask, scale=scale)
    with sdpa_kernel([SDPBackend.EFFICIENT_ATTENTION]):
        fp32 = sdpa(q.float(), k.float(), v.float(), attn_mask=mask, scale=scale)
        bf16 = sdpa(q, k, v, attn_mask=mask, scale=scale)
    metadata.update(
        gate="B1",
        probe="vision_layer_sdpa",
        split="cal_fit",
        sample_id=sample["sample_id"],
        layer=0,
        query_shape=list(q.shape),
        input_dtype=str(q.dtype),
        masked_keys=int((~mask[0, 0, 0]).sum()),
        fully_masked_query_rows=int((~mask[0, 0]).all(-1).sum()),
        error_vs_float64={
            "math_bf16_inputs_fp32_upcast": error(math),
            "efficient_fp32": error(fp32),
            "efficient_fp32_rounded_to_bf16": error(fp32.to(torch.bfloat16)),
            "efficient_bf16": error(bf16),
            "float64_rounded_to_bf16_floor": error(ref.to(torch.bfloat16)),
        },
        math_vs_efficient_fp32_rounded_differing_fraction=float(
            (math != fp32.to(torch.bfloat16)).float().mean()
        ),
    )
    save_json(args.output, metadata)
    print(json.dumps(metadata["error_vs_float64"], indent=2))


if __name__ == "__main__":
    main()
