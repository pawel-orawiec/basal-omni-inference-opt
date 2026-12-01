"""The compressed-tensors → AutoGPTQ INT4 repack is lossless."""

import numpy as np
import pytest

from basal_opt.quant.gptq_layout import (
    gptq_zeros,
    pack_gptq,
    unpack_compressed,
    unpack_gptq,
)


def compressed_reference(codes: np.ndarray) -> np.ndarray:
    """Pack [out, in] codes the way compressed-tensors documents it (LSB nibble first)."""
    out_features, in_features = codes.shape
    nibbles = (codes.astype(np.int64) + 8).reshape(out_features, in_features // 8, 8)
    words = np.zeros((out_features, in_features // 8), dtype=np.int64)
    for j in range(8):
        words |= nibbles[:, :, j] << (4 * j)
    return words.astype(np.uint32).view(np.int32)


def test_round_trip_every_code() -> None:
    rng = np.random.default_rng(0)
    codes = rng.integers(-8, 8, size=(24, 64), dtype=np.int8)
    codes[0, :16] = np.arange(-8, 8, dtype=np.int8)
    packed = compressed_reference(codes)
    assert np.array_equal(unpack_compressed(packed, 64), codes)
    qweight = pack_gptq(codes)
    assert qweight.shape == (8, 24) and qweight.dtype == np.int32
    assert np.array_equal(unpack_gptq(qweight), codes)


def test_gptq_word_layout() -> None:
    codes = np.zeros((1, 8), dtype=np.int8)
    codes[0] = np.arange(8, dtype=np.int8) - 8  # nibbles 0..7 after the +8 offset
    assert int(pack_gptq(codes).view(np.uint32)[0, 0]) == 0x76543210


def test_zero_words() -> None:
    zeros = gptq_zeros(3, 16)
    assert zeros.shape == (3, 2)
    assert {int(v) for v in zeros.view(np.uint32).ravel()} == {0x88888888}


def test_rejects_out_of_range() -> None:
    with pytest.raises(ValueError):
        pack_gptq(np.full((1, 8), 8, dtype=np.int8))
    with pytest.raises(ValueError):
        unpack_compressed(np.zeros((2, 3), dtype=np.int32), 16)
