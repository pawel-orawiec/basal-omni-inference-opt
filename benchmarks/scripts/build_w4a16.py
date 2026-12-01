"""B2 work item 4: build a W4A16 checkpoint of the pinned BF16 model with llm-compressor.

Runs only in the separate quantization environment (`venv-quant`, llm-compressor 0.15.0). The
calibration inputs are the `cal_fit` model inputs saved by `build_w4a16_calibration.py`; their
SHA-256 is checked against the committed manifest before use. `val_eval` is never read.

Every recipe quantizes the decoder's `Linear` layers to INT4 weights (symmetric, group 128,
Marlin-compatible) and keeps the vision and audio towers, their projectors, the per-layer embedding
(PLE) path and the tied embedding / `lm_head` in BF16. Modules are selected by type with an ignore
list, not by name, because vLLM renames modules when it loads a checkpoint.
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import time
from collections import UserDict
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path
from typing import Any

import torch
from build_dataset import sha256

from basal_opt.common.platform import require_platform_architecture
from basal_opt.common.provenance import command_line

MANIFEST = Path("artifacts/b2/w4a16_calibration.json")
KEEP_BF16 = [
    "lm_head",
    "re:.*vision_tower.*",
    "re:.*audio_tower.*",
    "re:.*embed_vision.*",
    "re:.*embed_audio.*",
    "re:.*per_layer.*",
]
SKIP_COPY = {"config.json", "SHA256SUMS", "model.safetensors", "model.safetensors.index.json"}


def decoder_layers(first: int, last: int, count: int = 42) -> list[str]:
    """Ignore patterns that keep the first `first` and last `last` decoder layers in BF16."""
    kept = [*range(first), *range(count - last, count)]
    return [f"re:.*language_model\\.layers\\.{i}\\..*" for i in kept]


def share_kv_per_sample(model: Any, samples: int) -> list[list[int]]:
    """Give Gemma 4's KV-shared layers the K/V of the same calibration sample.

    Layers past the KV-sharing point read the K/V that an earlier layer writes into a
    `shared_kv_states` dict. llm-compressor's sequential pipeline traces the model, bakes that
    dict into each layer's subgraph as a fresh literal and runs one layer over every sample before
    the next, so the write is lost. Every attention module instead gets the dict of the sample it
    is processing. The pipeline feeds each layer all samples in loader order on every pass, so the
    module's own call count modulo the sample count identifies the sample.
    """
    stores: list[UserDict[str, Any]] = [UserDict() for _ in range(samples)]
    counters = []
    for name, module in model.named_modules():
        if type(module).__name__ != "Gemma4TextAttention":
            continue
        calls = [0]
        counters.append(calls)

        def swap(
            _module: Any, args: Any, kwargs: dict[str, Any], calls: list[int] = calls
        ) -> tuple[Any, dict[str, Any]]:
            if kwargs["hidden_states"].device.type == "meta":
                return args, kwargs
            kwargs["shared_kv_states"] = stores[calls[0] % samples]
            calls[0] += 1
            return args, kwargs

        module.register_forward_pre_hook(swap, with_kwargs=True)
    if len(counters) != 42:
        raise RuntimeError(f"expected 42 decoder attention modules, found {len(counters)}")
    return counters


def recipe(name: str) -> tuple[Any, bool, dict[str, Any]]:
    """Return (modifier, needs calibration data, description) for a named recipe."""
    from llmcompressor.modifiers.quantization import GPTQModifier, QuantizationModifier

    spec: dict[str, Any]
    if name == "rtn":
        spec = {"algorithm": "RTN (data-free)", "scheme": "W4A16", "ignore": KEEP_BF16}
        return QuantizationModifier(targets="Linear", scheme="W4A16", ignore=KEEP_BF16), False, spec
    if name in ("gptq", "gptq-edges"):
        ignore = KEEP_BF16 + (decoder_layers(2, 2) if name == "gptq-edges" else [])
        spec = {
            "algorithm": "GPTQ",
            "scheme": "W4A16",
            "actorder": "static",
            "dampening_frac": 0.01,
            "block_size": 128,
            "ignore": ignore,
        }
        modifier = GPTQModifier(
            targets="Linear",
            scheme="W4A16",
            ignore=ignore,
            actorder="static",
            dampening_frac=0.01,
            block_size=128,
        )
        return modifier, True, spec
    raise ValueError(f"unknown recipe {name!r}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--calibration", required=True, type=Path, help="cal_fit inputs (.pt)")
    parser.add_argument("--recipe", required=True, choices=("rtn", "gptq", "gptq-edges"))
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--limit", type=int, help="use only the first N samples (smoke test)")
    parser.add_argument("--artifact", type=Path, help="build manifest JSON to write")
    args = parser.parse_args()
    require_platform_architecture("rtx3090_server")
    from llmcompressor import oneshot
    from torch.utils.data import DataLoader
    from transformers import AutoModelForImageTextToText, AutoTokenizer

    manifest = json.loads(MANIFEST.read_text())
    modifier, needs_data, spec = recipe(args.recipe)
    loader = None
    sample_ids: list[str] = []
    if needs_data:
        if sha256(args.calibration) != manifest["inputs_file_sha256"]:
            raise RuntimeError("calibration inputs do not match the committed cal_fit manifest")
        saved = torch.load(args.calibration, weights_only=True)
        if saved["sample_ids"] != manifest["calibration_sample_ids"]:
            raise RuntimeError("calibration sample IDs do not match the manifest")
        if any("cal_fit" not in sample for sample in saved["sample_ids"]):
            raise RuntimeError("calibration data must come from cal_fit only")
        inputs = saved["inputs"][: args.limit]
        sample_ids = saved["sample_ids"][: args.limit]
        for item in inputs:
            item["pixel_values"] = item["pixel_values"].to(torch.bfloat16)
        loader = DataLoader(inputs, batch_size=1, shuffle=False, collate_fn=lambda batch: batch[0])

    start = time.perf_counter()
    model = AutoModelForImageTextToText.from_pretrained(
        args.model, dtype=torch.bfloat16, device_map="cuda"
    )
    model.eval()
    counters = share_kv_per_sample(model, len(sample_ids)) if needs_data else []
    torch.cuda.reset_peak_memory_stats()
    oneshot(
        model=model,
        recipe=modifier,
        dataset=loader,
        processor=AutoTokenizer.from_pretrained(args.model),
        num_calibration_samples=len(sample_ids) or 512,
        pipeline="sequential" if needs_data else "independent",
    )
    calibrate_s = time.perf_counter() - start
    passes = sorted({calls[0] / len(sample_ids) for calls in counters})
    if counters and (passes[0] < 1 or any(p != int(p) for p in passes)):
        raise RuntimeError(f"attention calls are not whole passes over the samples: {passes}")
    quantized = [
        name
        for name, module in model.named_modules()
        if getattr(module, "quantization_scheme", None) is not None
    ]
    if args.output.exists():
        raise RuntimeError(f"{args.output} exists; choose a new output directory")
    args.output.mkdir(parents=True)
    model.save_pretrained(args.output, save_compressed=True)
    for source in args.model.iterdir():
        if source.is_file() and source.name not in SKIP_COPY:
            shutil.copy2(source, args.output / source.name)
    weights = sorted(args.output.glob("*.safetensors"))
    record = {
        "schema_version": "1.0",
        "gate": "B2",
        "platform": "rtx3090_server",
        "git_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "command": command_line(),
        "software": {
            "python": sys.version.split()[0],
            "torch": torch.__version__,
            "transformers": version("transformers"),
            "llmcompressor": version("llmcompressor"),
            "compressed_tensors": version("compressed-tensors"),
            "licences": {
                "llmcompressor": "Apache-2.0",
                "compressed-tensors": "Apache-2.0",
                "auto-round": "Apache-2.0",
            },
        },
        "base_model": {
            "path": str(args.model),
            "checksum_manifest_sha256": sha256(args.model / "SHA256SUMS"),
        },
        "recipe_name": args.recipe,
        "recipe": spec,
        "calibration": {
            "source_split": "cal_fit",
            "manifest": str(MANIFEST),
            "inputs_file_sha256": manifest["inputs_file_sha256"] if needs_data else None,
            "samples": len(sample_ids),
            "smoke_limit": args.limit,
        },
        "quantized_modules": len(quantized),
        "attention_passes_per_sample": passes,
        "calibrate_seconds": calibrate_s,
        "calibrate_peak_allocated_bytes": int(torch.cuda.max_memory_allocated()),
        "output": str(args.output),
        "weights": {path.name: sha256(path) for path in weights},
        "weights_bytes": sum(path.stat().st_size for path in weights),
    }
    print(json.dumps({k: v for k, v in record.items() if k != "recipe"}, indent=1), flush=True)
    if args.artifact is not None:
        args.artifact.parent.mkdir(parents=True, exist_ok=True)
        args.artifact.write_text(json.dumps(record, indent=2) + "\n")


if __name__ == "__main__":
    main()
