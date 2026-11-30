"""Probe and benchmark the pinned Basal vLLM media path against BF16 eager."""

from __future__ import annotations

import argparse
import asyncio
import json
import os
from dataclasses import asdict
from pathlib import Path
from typing import Any
from unittest.mock import patch

import numpy as np
import torch
from basal import server
from build_dataset import sha256
from run_bf16 import (
    ARTIFACTS,
    BUILD,
    LOCK,
    header,
    localhost,
    measure_http,
    package,
    read_split,
    save_json,
    served,
)
from run_pilot import request_for

from basal_opt.eval.calibration import StockCalibration
from basal_opt.eval.metrics import Decision, parity, stratified_quality
from basal_opt.runners.base import DecisionSample as Sample


def reset_worker(_: Any) -> int:
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    return os.getpid()


def worker_peak(_: Any) -> int:
    torch.cuda.synchronize()
    return int(torch.cuda.max_memory_allocated())


async def assess(
    srv: Any,
    client: Any,
    root: Path,
    rows: list[Sample],
    cal: StockCalibration,
    provenance: dict[str, Any],
) -> None:
    baseline = json.loads((ARTIFACTS / "baseline_eval.json").read_text())
    if baseline["dataset"] != provenance["dataset"] or baseline["model"] != provenance["model"]:
        raise ValueError("eager reference has a different checkpoint or dataset")
    golden = baseline["golden_logits"]["val_eval"]
    path = Path(golden["path"])
    if sha256(path) != golden["sha256"]:
        raise ValueError("eager golden logits checksum mismatch")
    with np.load(path, allow_pickle=False) as npz:
        offsets = npz["offsets"]
        vectors = npz["option_logits"]
        token_ids = npz["option_token_ids"]
        if npz["sample_ids"].tolist() != [row["sample_id"] for row in rows]:
            raise ValueError("sample sequence differs from eager reference")

    original = srv.backend.llm.generate
    generated: list[dict[int, float]] = []

    def observe(*args: Any, **kwargs: Any) -> Any:
        results = original(*args, **kwargs)
        for result in results:
            generated.append(
                {
                    token: float(value.logprob)
                    for token, value in result.outputs[0].logprobs[0].items()
                }
            )
        return results

    reference, candidate = [], []
    with patch.object(srv.backend.llm, "generate", observe):
        for i, row in enumerate(rows):
            body, _ = request_for(row, root)
            await served(client, body)
            (scores,) = generated
            generated.clear()
            start, end = offsets[i : i + 2]
            ids = token_ids[start:end].tolist()
            if set(ids) != scores.keys():
                raise RuntimeError(
                    f"vLLM returned a different option token set on {row['sample_id']}"
                )
            options = tuple(row["options"])
            kind = row["decision_type"]
            target = row["ground_truth_index"]
            temperature = cal.temperature(kind, len(options))
            reference.append(
                Decision(kind, options, target, tuple(vectors[start:end]), temperature)
            )
            candidate.append(
                Decision(kind, options, target, tuple(scores[id_] for id_ in ids), temperature)
            )
            if (i + 1) % 100 == 0:
                print(f"vLLM val_eval: {i + 1}/{len(rows)}", flush=True)

    BUILD.mkdir(parents=True, exist_ok=True)
    archive = BUILD / "vllm_bf16_val_eval_option_logprobs.npz"
    np.savez_compressed(
        archive,
        sample_ids=[row["sample_id"] for row in rows],
        offsets=offsets,
        option_token_ids=token_ids,
        option_logprobs=np.asarray(
            [score for row in candidate for score in row.logits],
            dtype=np.float32,
        ),
    )
    thresholds = cal.triage_thresholds({row.decision_type for row in candidate})
    comparison = parity(reference, candidate)
    for unavailable in ("max_abs_raw", "rmse_raw"):
        comparison.pop(unavailable)
    results = stratified_quality(candidate, thresholds)
    save_json(
        ARTIFACTS / "baseline_vllm_eval.json",
        {
            **provenance,
            "concurrency": 1,
            "batch_size": 1,
            "readout": "normalized option log-probabilities",
            "stock_eager_calibration": True,
            "eager_reference_sha256": golden["sha256"],
            "option_logprobs": {"path": str(archive), "sha256": sha256(archive)},
            "parity_vs_eager": comparison,
            "val_eval": {key: asdict(result) for key, result in results.items()},
        },
    )
    print(f"vLLM val_eval Top-1 {results['overall'].accuracy:.2%}, parity {comparison}", flush=True)


async def run(args: argparse.Namespace) -> None:
    if package("vllm") != "0.31.0":
        raise RuntimeError("this probe requires vLLM 0.31.0")
    provenance = header(args.model)
    provenance.update(vllm_gpu_memory_fraction=0.90, vllm_max_model_length=1024)
    flags = server.parser().parse_args(
        [
            "--model",
            str(args.model),
            "--mode",
            "vllm",
            "--media",
            "on",
            "--orders",
            "1",
            "--dtype",
            "bfloat16",
            "--device",
            "cuda",
            "--host",
            "127.0.0.1",
            "--gpu-memory",
            "0.90",
            "--max-len",
            "1024",
        ]
    )
    srv = server.Server(flags)
    async with localhost(srv, flags) as client:
        if args.smoke:
            pilot = json.loads((args.data / "pilot.manifest.json").read_text())["splits"]["pilot"]
            rows = read_split(args.data, "pilot", pilot)[:20]
            for row in rows:
                body, keys = request_for(row, args.data)
                result = await served(client, body)
                if result["probabilities"].keys() != set(keys):
                    raise RuntimeError(f"wrong option keys on {row['sample_id']}")
            print(f"vLLM served {len(rows)} multimodal pilot decisions", flush=True)
            return

        frozen = json.loads(LOCK.read_text())["splits"]["val_eval"]
        rows = read_split(args.data, "val_eval", frozen)
        calibration = StockCalibration.load(args.model / "CALIBRATION.json")
        await assess(srv, client, args.data, rows, calibration, provenance)
        rpc = srv.backend.llm.collective_rpc
        timing = await measure_http(
            client,
            args.data,
            rows,
            lambda: set(rpc(reset_worker)),
            lambda: sum(rpc(worker_peak)),
        )
        save_json(ARTIFACTS / "baseline_vllm_timing.json", {**provenance, **timing})


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--data", type=Path, default=Path("benchmarks/data"))
    parser.add_argument("--smoke", action="store_true")
    asyncio.run(run(parser.parse_args()))


if __name__ == "__main__":
    main()
