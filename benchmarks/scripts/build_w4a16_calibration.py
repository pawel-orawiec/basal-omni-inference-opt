"""B2 work item 4: W4A16 calibration inputs, from the frozen v2 `cal_fit` split only.

Splits `cal_fit` (500 decisions) with a fixed seed, stratified by decision type, into:

- 256 GPTQ calibration samples, whose model inputs are saved for the quantizer;
- 244 selection samples, held back to choose between quantization recipes.

`val_eval` is never read. The model inputs are captured from the pinned eager server's own processor
call during a real forward pass, so the quantizer sees exactly the prompts, image tokens and pixel
values that serving uses. They are saved to a local file outside the repository. The committed
manifest records the sample IDs of both parts and the file's SHA-256.
"""

from __future__ import annotations

import argparse
import json
import random
from collections import defaultdict
from pathlib import Path
from typing import Any
from unittest.mock import patch

import torch
from basal import server
from build_dataset import sha256
from run_bf16 import benchmark_paths, direct, header, read_split, save_json
from run_pilot import request_for

CALIBRATION_SAMPLES = 256
SEED = 20261130
MANIFEST = Path("artifacts/b2/w4a16_calibration.json")


def split(rows: list[Any]) -> tuple[list[Any], list[Any]]:
    """Seeded split, stratified by decision type, of `cal_fit` into (calibration, selection)."""
    by_type: dict[str, list[Any]] = defaultdict(list)
    for row in sorted(rows, key=lambda r: r["sample_id"]):
        by_type[row["decision_type"]].append(row)
    rng = random.Random(SEED)
    calibration, selection = [], []
    names = sorted(by_type)
    quotas = {name: round(CALIBRATION_SAMPLES * len(by_type[name]) / len(rows)) for name in names}
    quotas[names[0]] += CALIBRATION_SAMPLES - sum(quotas.values())
    for name in names:
        group = list(by_type[name])
        rng.shuffle(group)
        calibration += group[: quotas[name]]
        selection += group[quotas[name] :]
    return calibration, selection


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--data", default=Path("benchmarks/data"), type=Path)
    parser.add_argument("--output", required=True, type=Path, help="local .pt file for the inputs")
    args = parser.parse_args()
    paths = benchmark_paths(args.data, "v2")
    provenance = header(args.model, paths.lock)
    frozen = json.loads(paths.lock.read_text())
    rows = read_split(paths.production, "cal_fit", frozen["splits"]["cal_fit"])
    calibration, selection = split(rows)
    if {r["split"] for r in calibration + selection} != {"cal_fit"}:
        raise RuntimeError("calibration data must come from cal_fit only")
    flags = server.parser().parse_args(
        [
            "--model",
            str(args.model),
            "--mode",
            "eager",
            "--eager-forward",
            "basal",
            "--media",
            "on",
            "--orders",
            "1",
            "--dtype",
            "bfloat16",
            "--device",
            "cuda",
        ]
    )
    srv = server.Server(flags)
    processor = type(srv.backend.proc)
    original = processor.__call__
    captured: list[dict[str, torch.Tensor]] = []

    def capture(proc: Any, *positional: Any, **keyword: Any) -> Any:
        encoding = original(proc, *positional, **keyword)
        captured.append(
            {k: v.detach().cpu().clone() for k, v in encoding.items() if torch.is_tensor(v)}
        )
        return encoding

    inputs = []
    with patch.object(processor, "__call__", capture):
        for row in calibration:
            captured.clear()
            direct(srv, request_for(row, paths.production)[0])
            if len(captured) != 1:
                raise RuntimeError(f"expected one processor call for {row['sample_id']}")
            inputs.append(captured[0])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"sample_ids": [r["sample_id"] for r in calibration], "inputs": inputs}, args.output)
    keys = sorted(inputs[0])
    save_json(
        MANIFEST,
        {
            **provenance,
            "gate": "B2",
            "work_item": "W4A16 calibration inputs",
            "source_split": "cal_fit",
            "seed": SEED,
            "stratified_by": "decision_type",
            "calibration_sample_ids": [r["sample_id"] for r in calibration],
            "selection_sample_ids": [r["sample_id"] for r in selection],
            "calibration_counts": {
                name: sum(r["decision_type"] == name for r in calibration)
                for name in sorted({r["decision_type"] for r in rows})
            },
            "input_keys": keys,
            "input_tokens_total": sum(int(x["input_ids"].numel()) for x in inputs),
            "inputs_file_sha256": sha256(args.output),
        },
    )


if __name__ == "__main__":
    main()
