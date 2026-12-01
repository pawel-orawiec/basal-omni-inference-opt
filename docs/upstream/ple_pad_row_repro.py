"""Minimal reproduction: TensorRT-Edge-LLM 0.10.0 zero-fills Gemma 4 per-layer input at images.

The reference model (transformers `Gemma4Model.forward`) replaces every image / audio placeholder
id with `text_config.pad_token_id` before `get_per_layer_inputs`, so placeholders read the pad
token's row of `embed_tokens_per_layer`. The runtime's `gemma4PleGatherKernel` writes zeros there
instead. The two agree only if that row is zero. This script reads the row straight from a Gemma 4
E2B / E4B checkpoint (numpy only, no model load) and prints its norm:

    python docs/upstream/ple_pad_row_repro.py /path/to/checkpoint

A non-zero norm means every image position feeds every decoder layer a different per-layer input
than the reference model does.
"""

from __future__ import annotations

import json
import struct
import sys
from pathlib import Path

import numpy as np

TABLE = "model.language_model.embed_tokens_per_layer.weight"


def pad_row(checkpoint: Path) -> tuple[int, int, np.ndarray]:
    """(pad token id, number of layers, the pad token's per-layer row as float32)."""
    config = json.loads((checkpoint / "config.json").read_text())
    text = config.get("text_config", config)
    pad_id, layers = int(text["pad_token_id"]), int(text["num_hidden_layers"])
    with (checkpoint / "model.safetensors").open("rb") as f:
        size = struct.unpack("<Q", f.read(8))[0]
        entry = json.loads(f.read(size))[TABLE]
        if entry["dtype"] != "BF16":
            raise ValueError(f"expected a BF16 table, found {entry['dtype']}")
        width = int(entry["shape"][1])
        f.seek(8 + size + entry["data_offsets"][0] + pad_id * width * 2)
        raw = np.frombuffer(f.read(width * 2), dtype=np.uint16)
    return pad_id, layers, (raw.astype(np.uint32) << 16).view(np.float32)


def main() -> None:
    pad_id, layers, row = pad_row(Path(sys.argv[1]))
    per_layer = row.reshape(layers, -1)
    norms = np.linalg.norm(per_layer, axis=1)
    print(f"pad_token_id {pad_id}: row norm {np.linalg.norm(row):.2f} over {layers} layers")
    print(f"per-layer slice norms: min {norms.min():.3f}, max {norms.max():.3f}")
    print("0.10.0 runtime uses zeros at image placeholders; the reference model uses this row")


if __name__ == "__main__":
    main()
