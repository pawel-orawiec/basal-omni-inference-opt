"""Check direct BF16 sequence-length bucketing on distinct pilot inputs."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import torch
from basal import server
from build_dataset import sha256
from run_bf16 import benchmark_paths, capture, direct, header, read_split, save_json
from run_bf16_batch import batch_logits, encode_request, pilot_decision
from run_pilot import request_for

from basal_opt.eval.calibration import StockCalibration
from basal_opt.eval.metrics import Decision, parity


def run(model: Path, data: Path) -> None:
    paths = benchmark_paths(data, "v2")
    evidence = header(model, paths.lock)
    manifest_path = paths.pilot / "pilot.manifest.json"
    manifest = json.loads(manifest_path.read_text())["splits"]["pilot"]
    rows = read_split(paths.pilot, "pilot", manifest)
    if len({row["image_sha256"] for row in rows}) != len(rows):
        raise ValueError("length probe requires distinct pilot images")
    cal = StockCalibration.load(model / "CALIBRATION.json")
    srv = server.Server(
        server.parser().parse_args(
            [
                "--model",
                str(model),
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
    )
    bodies = [request_for(row, paths.pilot)[0] for row in rows]
    by_length: dict[int, list[int]] = defaultdict(list)
    lengths: list[int] = []
    for index, body in enumerate(bodies):
        encoded, _ = encode_request(srv, body)
        length = int(encoded["input_ids"].shape[-1])
        lengths.append(length)
        by_length[length].append(index)
    print("Pilot length counts:", {k: len(v) for k, v in sorted(by_length.items())}, flush=True)
    mixed = list(range(32))
    sorted_mixed = sorted(mixed, key=lengths.__getitem__)
    reference: dict[int, Decision] = {}

    def compare(name: str, groups: list[list[int]], width: int) -> dict[str, object]:
        for index in (i for group in groups for i in group):
            if index not in reference:
                with capture(srv) as output:
                    direct(srv, bodies[index])
                (logits,) = output.logits
                reference[index] = pilot_decision(rows[index], logits, cal)
        base, candidate = [], []
        for group in groups:
            actual = batch_logits(srv, [bodies[i] for i in group], 4)
            for index, logits in zip(group, actual, strict=True):
                base.append(reference[index])
                candidate.append(pilot_decision(rows[index], logits, cal))
        torch.cuda.synchronize()
        metrics = parity(base, candidate)
        result = {
            "case": name,
            "concurrency": 1,
            "batch_size": width,
            "vision_group_size": 4,
            "decoder_batch_sizes": [len(group) for group in groups],
            "padding_tokens": sum(
                max(lengths[i] for i in group) * len(group) - sum(lengths[i] for i in group)
                for group in groups
            ),
            "batches": [
                [{"sample_id": rows[i]["sample_id"], "prompt_tokens": lengths[i]} for i in group]
                for group in groups
            ],
            "parity": metrics,
            "status": "passed_parity" if metrics["max_abs_centered"] <= 0.01 else "missed_parity",
        }
        print(name, width, result["padding_tokens"], metrics["max_abs_centered"], flush=True)
        return result

    results = []
    for width in (8, 32):
        matched = [
            bucket[offset : offset + width]
            for _, bucket in sorted(by_length.items())
            for offset in range(0, len(bucket) - width + 1, width)
        ]
        if matched:
            results.append(compare("exact_length_full_batches", matched, width))
        else:
            results.append(
                {
                    "case": "exact_length_full_batches",
                    "concurrency": 1,
                    "batch_size": width,
                    "vision_group_size": 4,
                    "decoder_batch_sizes": [],
                    "status": "insufficient_inputs",
                }
            )
        for name, order in (("mixed_original", mixed), ("mixed_stable_sorted", sorted_mixed)):
            groups = [order[offset : offset + width] for offset in range(0, len(order), width)]
            results.append(compare(name, groups, width))

    save_json(
        paths.artifacts / "direct_batch_length_probe.json",
        {
            **evidence,
            "pilot_manifest_sha256": sha256(manifest_path),
            "pilot_count": len(rows),
            "pilot_prompt_length_counts": {str(k): len(v) for k, v in sorted(by_length.items())},
            "max_centered_error_limit": 0.01,
            "cases": results,
        },
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--data", type=Path, default=Path("benchmarks/data"))
    args = parser.parse_args()
    run(args.model, args.data)


if __name__ == "__main__":
    main()
