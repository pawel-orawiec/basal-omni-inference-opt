"""Probe and benchmark the pinned Basal vLLM media path against BF16 eager."""

from __future__ import annotations

import argparse
import asyncio
import json
from collections.abc import Sequence
from dataclasses import asdict
from pathlib import Path
from typing import Any
from unittest.mock import patch

import numpy as np
from basal import server
from build_dataset import sha256
from run_bf16 import (
    BenchmarkPaths,
    benchmark_paths,
    header,
    localhost,
    measure_http,
    package,
    quality_values,
    read_split,
    save_json,
    served,
)
from run_pilot import request_for

from basal_opt.eval.calibration import StockCalibration
from basal_opt.eval.metrics import Decision, Metric, bootstrap, parity, quality, stratified_quality
from basal_opt.runners.base import DecisionSample as Sample


async def assess(
    srv: Any,
    client: Any,
    paths: BenchmarkPaths,
    rows: list[Sample],
    cal: StockCalibration,
    provenance: dict[str, Any],
) -> None:
    baseline = json.loads((paths.artifacts / "baseline_eval.json").read_text())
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
            body, _ = request_for(row, paths.production)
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

    paths.build.mkdir(parents=True, exist_ok=True)
    archive = paths.build / "vllm_bf16_val_eval_option_logprobs.npz"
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
        paths.artifacts / "baseline_vllm_eval.json",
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


def comparison_intervals(
    paths: BenchmarkPaths,
    rows: Sequence[Sample],
    calibration: StockCalibration,
    provenance: dict[str, Any],
) -> None:
    eager = json.loads((paths.artifacts / "baseline_eval.json").read_text())
    vllm = json.loads((paths.artifacts / "baseline_vllm_eval.json").read_text())
    for record in (eager, vllm):
        if record["dataset"] != provenance["dataset"] or record["model"] != provenance["model"]:
            raise ValueError("comparison requires the same frozen dataset and checkpoint")
    eager_logits = eager["golden_logits"]["val_eval"]
    vllm_logits = vllm["option_logprobs"]
    for artifact in (eager_logits, vllm_logits):
        if sha256(Path(artifact["path"])) != artifact["sha256"]:
            raise ValueError(f"logit archive checksum mismatch for {artifact['path']}")
    expected_ids = [row["sample_id"] for row in rows]
    with (
        np.load(eager_logits["path"], allow_pickle=False) as ref,
        np.load(vllm_logits["path"], allow_pickle=False) as candidate,
    ):
        if (
            ref["sample_ids"].tolist() != expected_ids
            or candidate["sample_ids"].tolist() != expected_ids
            or not np.array_equal(ref["offsets"], candidate["offsets"])
            or not np.array_equal(ref["option_token_ids"], candidate["option_token_ids"])
        ):
            raise ValueError("eager and vLLM option positions are not aligned")
        pairs = []
        for i, row in enumerate(rows):
            start, end = ref["offsets"][i : i + 2]
            kind, options = row["decision_type"], tuple(row["options"])
            temperature = calibration.temperature(kind, len(options))
            target = row["ground_truth_index"]
            pairs.append(
                (
                    Decision(
                        kind, options, target, tuple(ref["option_logits"][start:end]), temperature
                    ),
                    Decision(
                        kind,
                        options,
                        target,
                        tuple(candidate["option_logprobs"][start:end]),
                        temperature,
                    ),
                )
            )

    thresholds = calibration.triage_thresholds({row["decision_type"] for row in rows})

    def measure(paired: Sequence[tuple[Decision, Decision]]) -> dict[str, Metric]:
        ref, test = zip(*paired, strict=True)
        ref_values = quality_values(quality(ref, thresholds))
        test_values = quality_values(quality(test, thresholds))
        values: dict[str, Metric] = {}
        for key, first in ref_values.items():
            second = test_values[key]
            values[f"vllm_minus_eager/{key}"] = (
                None if first is None or second is None else second - first
            )
        for key, value in parity(ref, test).items():
            if not key.endswith("_raw"):
                values[f"parity/{key}"] = value
        return values

    save_json(
        paths.artifacts / "baseline_vllm_comparison.json",
        {
            **provenance,
            "concurrency": 1,
            "batch_size": 1,
            "resamples": 1000,
            "seed": 42,
            "eager_logits_sha256": eager_logits["sha256"],
            "vllm_logprobs_sha256": vllm_logits["sha256"],
            "observed": measure(pairs),
            "paired_bootstrap_95_ci": bootstrap(pairs, measure),
        },
    )


async def run(args: argparse.Namespace) -> None:
    if package("vllm") != "0.31.0":
        raise RuntimeError("this probe requires vLLM 0.31.0")
    paths = benchmark_paths(args.data, args.dataset)
    provenance = header(args.model, paths.lock)
    provenance.update(vllm_gpu_memory_fraction=0.90, vllm_max_model_length=1024)
    if args.bootstrap_only:
        frozen = json.loads(paths.lock.read_text())["splits"]["val_eval"]
        rows = read_split(paths.production, "val_eval", frozen)
        calibration = StockCalibration.load(args.model / "CALIBRATION.json")
        comparison_intervals(paths, rows, calibration, provenance)
        return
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
    from vllm import LLM

    original_init = LLM.__init__

    def initialize(instance: Any, *positional: Any, **keyword: Any) -> None:
        if "worker_extension_cls" in keyword:
            raise RuntimeError("worker instrumentation would replace a model extension")
        original_init(
            instance,
            *positional,
            **keyword,
            worker_extension_cls="basal_opt.runners.vllm_metrics.WorkerMetrics",
        )

    # Install the extension at the engine boundary, after Basal selects the model's media path.
    with patch.object(LLM, "__init__", initialize):
        srv = server.Server(flags)
    async with localhost(srv, flags, listener="harness") as client:
        if args.smoke:
            pilot = json.loads((paths.pilot / "pilot.manifest.json").read_text())["splits"]["pilot"]
            rows = read_split(paths.pilot, "pilot", pilot)[:20]
            for row in rows:
                body, keys = request_for(row, paths.pilot)
                result = await served(client, body)
                if result["probabilities"].keys() != set(keys):
                    raise RuntimeError(f"wrong option keys on {row['sample_id']}")
            print(f"vLLM served {len(rows)} multimodal pilot decisions", flush=True)
            return

        frozen = json.loads(paths.lock.read_text())["splits"]["val_eval"]
        rows = read_split(paths.production, "val_eval", frozen)
        rpc = srv.backend.llm.collective_rpc
        if args.cold is not None:
            # One concurrency per fresh process: no image reaches vLLM's caches before it is timed.
            if "vision_tower.encoder" not in rpc("install_vision_ranges")[0]:
                raise RuntimeError("vision encoder not found in the vLLM model")
            timing = await measure_http(
                client,
                paths.production,
                rows,
                lambda: set(rpc("reset_benchmark_gpu_memory")),
                lambda: sum(rpc("peak_benchmark_gpu_memory")),
                (args.cold,),
            )
            requests = len(timing["warmup_sample_ids"]) + len(timing["timed_sample_ids"])
            (encoder_calls,) = rpc("vision_tower_call_count")
            if encoder_calls != requests:
                raise RuntimeError(f"{encoder_calls} vision encoder calls for {requests} requests")
            save_json(
                paths.artifacts / f"baseline_vllm_timing_cold_c{args.cold}.json",
                {
                    **provenance,
                    **timing,
                    "vllm_caches": "default prefix and multimodal caches, fresh process",
                    "vision_encoder_calls": encoder_calls,
                },
            )
            return
        if not args.timing_only:
            calibration = StockCalibration.load(args.model / "CALIBRATION.json")
            await assess(srv, client, paths, rows, calibration, provenance)
        timing = await measure_http(
            client,
            paths.production,
            rows,
            lambda: set(rpc("reset_benchmark_gpu_memory")),
            lambda: sum(rpc("peak_benchmark_gpu_memory")),
        )
        save_json(paths.artifacts / "baseline_vllm_timing.json", {**provenance, **timing})


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--data", type=Path, default=Path("benchmarks/data"))
    parser.add_argument("--dataset", choices=("v1", "v2"), default="v1")
    phase = parser.add_mutually_exclusive_group()
    phase.add_argument("--smoke", action="store_true")
    phase.add_argument("--bootstrap-only", action="store_true")
    phase.add_argument("--timing-only", action="store_true")
    phase.add_argument(
        "--cold",
        type=int,
        choices=(1, 8, 32),
        help="time one concurrency in a fresh process, so every timed image is uncached",
    )
    asyncio.run(run(parser.parse_args()))


if __name__ == "__main__":
    main()
