"""Rule 2 parity of the fused Triton image-prep kernel (B2 work item 3).

The synthetic test compares the kernel with the NumPy port of PyTorch's fixed-point resize on many
sizes, up- and downscaling. The `val_eval` test compares it with the pinned processor on every
frozen image. It needs `BASAL_MODEL` (the verified snapshot) and the regenerated v2 data.
"""

from __future__ import annotations

import io
import json
import os
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from basal_opt.kernels.resample_weights import resize_uint8, target_size

torch: Any = pytest.importorskip("torch")
pytest.importorskip("triton")
pytestmark = [
    pytest.mark.gpu,
    pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA"),
]


def patches(image: np.ndarray[Any, Any]) -> np.ndarray[Any, Any]:
    height, width, _ = image.shape
    grid = image.reshape(height // 16, 16, width // 16, 16, 3).transpose(0, 2, 1, 3, 4)
    out = np.zeros((2520, 768), dtype=np.float32)
    out[: grid.shape[0] * grid.shape[1]] = grid.reshape(-1, 768).astype(np.float32) * np.float32(
        0.00392156862745098
    )
    return out


def test_kernel_matches_the_fixed_point_port_on_many_sizes() -> None:
    from basal_opt.kernels.gemma4_image_prep import Gemma4ImagePrep

    rng = np.random.default_rng(7)
    sizes = [(224, 224), (300, 1000), (1000, 300), (720, 1280), (97, 131), (2000, 1500), (48, 48)]
    images = [rng.integers(0, 256, (h, w, 3), dtype=np.uint8) for h, w in sizes]
    out = Gemma4ImagePrep("cuda", torch.float32)(images)
    for i, image in enumerate(images):
        expected = patches(resize_uint8(image, *target_size(*image.shape[:2])))
        assert np.array_equal(out.pixel_values[i].cpu().numpy(), expected)
        height, width = target_size(*image.shape[:2])
        columns, rows = width // 16, height // 16
        positions = out.position_ids[i].cpu().numpy()
        assert out.num_soft_tokens[i] == rows * columns // 9
        assert positions[columns + 1].tolist() == [1, 1] and positions[columns - 1].tolist() == [
            columns - 1,
            0,
        ]
        assert np.all(positions[rows * columns :] == -1)


def test_kernel_matches_the_processor_class_on_odd_sizes() -> None:
    from PIL import Image
    from transformers.models.gemma4.image_processing_gemma4 import Gemma4ImageProcessor

    from basal_opt.kernels.gemma4_image_prep import Gemma4ImagePrep

    rng = np.random.default_rng(11)
    sizes = [(97, 131), (2000, 1500), (333, 777), (1080, 1920), (50, 600)]
    arrays = [rng.integers(0, 256, (h, w, 3), dtype=np.uint8) for h, w in sizes]
    images = [Image.fromarray(array) for array in arrays]
    enc = Gemma4ImageProcessor()(images=images, max_soft_tokens=280, return_tensors="pt")
    out = Gemma4ImagePrep("cuda", torch.float32)(arrays)
    assert torch.equal(out.pixel_values.cpu(), enc["pixel_values"])
    assert torch.equal(out.position_ids.cpu(), enc["image_position_ids"])


@pytest.mark.skipif("BASAL_MODEL" not in os.environ, reason="set BASAL_MODEL to the snapshot")
def test_kernel_matches_the_processor_on_every_val_eval_image() -> None:
    from PIL import Image
    from transformers import AutoProcessor

    from basal_opt.eval.guards import verified_bytes
    from basal_opt.kernels.gemma4_image_prep import Gemma4ImagePrep

    root = Path("benchmarks/data/v2")
    if not (root / "val_eval.jsonl").exists():
        pytest.skip("regenerate the v2 benchmark data first")
    processor = AutoProcessor.from_pretrained(os.environ["BASAL_MODEL"]).image_processor
    rows = [json.loads(line) for line in (root / "val_eval.jsonl").read_text().splitlines()]
    assert len(rows) == 800  # an empty or truncated split must not pass with zero comparisons
    exact, served = Gemma4ImagePrep("cuda", torch.float32), Gemma4ImagePrep("cuda", torch.bfloat16)
    for start in range(0, len(rows), 8):
        batch = rows[start:][:8]
        raw = [verified_bytes(root / r["image_relpath"], r["image_sha256"]) for r in batch]
        images = [Image.open(io.BytesIO(data)).convert("RGB") for data in raw]
        enc = processor(images=images, max_soft_tokens=280, return_tensors="pt")
        arrays = [np.asarray(image) for image in images]
        a, b = exact(arrays), served(arrays)
        reference = enc["pixel_values"].cuda()
        assert a.pixel_values.shape == reference.shape
        assert float((a.pixel_values - reference).abs().max()) <= 1e-3
        assert torch.equal(b.pixel_values, reference.to(torch.bfloat16))
        for out in (a, b):  # float32 and BF16 calls
            assert torch.equal(out.position_ids.cpu(), enc["image_position_ids"])
            assert out.num_soft_tokens == [int(n) for n in enc["num_soft_tokens_per_image"]]
