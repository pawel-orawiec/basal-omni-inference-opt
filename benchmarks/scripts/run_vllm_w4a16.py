"""B2 rows E2 / E2-ple: the pinned basal vLLM media path serving a W4A16 checkpoint.

Runs only in the separate vLLM environment (vLLM 0.31.0). The engine configuration is the B0 vLLM
reference's (E1): same flags, prompt template, media path and readout, so only the served weights
(and, for E2-ple, the per-layer embedding placement) differ. Modes, one per process:

- `--select`: score the 244 held-back `cal_fit` selection samples against E0v's BF16 logits, to
  choose between recipes. `val_eval` is not read.
- `--eval`: full `val_eval` quality, calibration and parity against the B0 eager golden logits.
- `--cold C`: cache-cold HTTP timing at one concurrency in a fresh process (Rule 1).
- `--collect SPLIT`: B3 raw option log-probabilities for every sample of `cal_fit` or `val_eval`,
  written to `build/b3` with a provenance record in `artifacts/b3`. No metric is computed, so a
  `cal_fit` collection never reads `val_eval`.

`--kv-cache-bytes` replaces vLLM's 0.90 GPU-memory budget with an explicit KV pool. The memory
rows use it, so the peak PyTorch allocation reflects what serving needs rather than vLLM's
reservation; see the B2 decision log.
"""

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
from basal import server
from build_dataset import sha256
from run_bf16 import (
    CHECKSUMS_SHA,
    LISTENERS,
    BenchmarkPaths,
    benchmark_paths,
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
from basal_opt.eval.guards import same_base_snapshot, selection_matches_build
from basal_opt.eval.metrics import Decision, parity, quality, stratified_quality
from basal_opt.runners.base import DecisionSample as Sample

ARTIFACTS = Path("artifacts/b2")
BUILD = Path("build/b2")
SELECTION = ARTIFACTS / "w4a16_calibration.json"
E0V_EVAL = ARTIFACTS / "e0v_eval.json"
B0_EVAL = Path("artifacts/b0/v2/baseline_eval.json")


def archive(record: dict[str, Any], split: str) -> dict[str, Any]:
    """Load a verified golden-logit archive, keyed by sample ID."""
    entry = record["golden_logits"][split]
    path = Path(entry["path"])
    if sha256(path) != entry["sha256"]:
        raise ValueError(f"logit archive checksum mismatch for {path}")
    with np.load(path, allow_pickle=False) as data:
        ids = data["sample_ids"].tolist()
        offsets = data["offsets"]
        return {
            "sha256": entry["sha256"],
            "rows": {
                sample: (
                    data["option_logits"][offsets[i] : offsets[i + 1]],
                    data["option_token_ids"][offsets[i] : offsets[i + 1]].tolist(),
                )
                for i, sample in enumerate(ids)
            },
        }


async def collect(
    srv: Any, client: Any, root: Path, rows: list[Sample], reference: dict[str, Any]
) -> list[tuple[float, ...]]:
    """Serve every row over HTTP and read the option log-probabilities from vLLM's output."""
    generated: list[dict[int, float]] = []
    original = srv.backend.llm.generate

    def observe(*args: Any, **kwargs: Any) -> Any:
        results = original(*args, **kwargs)
        for result in results:
            generated.append(
                {token: float(v.logprob) for token, v in result.outputs[0].logprobs[0].items()}
            )
        return results

    out = []
    with patch.object(srv.backend.llm, "generate", observe):
        for i, row in enumerate(rows):
            body, _ = request_for(row, root)
            await served(client, body)
            (scores,) = generated
            generated.clear()
            ids = reference["rows"][row["sample_id"]][1]
            if set(ids) != scores.keys():
                raise RuntimeError(f"different option token set on {row['sample_id']}")
            out.append(tuple(scores[token] for token in ids))
            if (i + 1) % 100 == 0:
                print(f"served {i + 1}/{len(rows)}", flush=True)
    return out


def decisions(rows: list[Sample], values: list[Any], cal: StockCalibration) -> list[Decision]:
    out = []
    for row, logits in zip(rows, values, strict=True):
        kind, options = row["decision_type"], tuple(row["options"])
        temperature = cal.temperature(kind, len(options))
        out.append(Decision(kind, options, row["ground_truth_index"], tuple(logits), temperature))
    return out


def save_logprobs(path: Path, rows: list[Sample], ids: list[list[int]], values: list[Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    offsets = np.cumsum([0, *(len(v) for v in values)])
    np.savez_compressed(
        path,
        sample_ids=[row["sample_id"] for row in rows],
        offsets=offsets,
        option_token_ids=np.asarray([t for group in ids for t in group], dtype=np.int64),
        option_logits=np.asarray([v for group in values for v in group], dtype=np.float32),
    )


def checkpoint_record(checkpoint: Path, model: Path, build: Path | None) -> dict[str, Any]:
    """Describe the served weights; a quantized checkpoint must match its build manifest."""
    if checkpoint.resolve() == model.resolve():
        return {"path": str(checkpoint), "precision": "bfloat16", "build_manifest": None}
    if build is None:
        raise ValueError("a quantized checkpoint needs --build")
    manifest = json.loads(build.read_text())
    if Path(manifest["output"]).resolve() != checkpoint.resolve():
        raise ValueError("the build manifest describes another checkpoint")
    same_base_snapshot(manifest, CHECKSUMS_SHA)
    for name, digest in manifest["weights"].items():
        if sha256(checkpoint / name) != digest:
            raise ValueError(f"checkpoint weight {name} does not match its build manifest")
    return {
        "path": str(checkpoint),
        "precision": "W4A16",
        "build_manifest": str(build),
        "build_git_commit": manifest["git_commit"],
        "recipe_name": manifest["recipe_name"],
        "recipe": manifest["recipe"],
        "calibration": manifest["calibration"],
        "weights_sha256": manifest["weights"],
        "weights_bytes": manifest["weights_bytes"],
    }


async def select(
    srv: Any, client: Any, paths: BenchmarkPaths, cal: StockCalibration, base: dict[str, Any]
) -> None:
    selection = json.loads(SELECTION.read_text())
    if base["served_checkpoint"]["build_manifest"] is not None:
        selection_matches_build(selection, base["served_checkpoint"])
    frozen = json.loads(paths.lock.read_text())["splits"]["cal_fit"]
    chosen = set(selection["selection_sample_ids"])
    rows = [r for r in read_split(paths.production, "cal_fit", frozen) if r["sample_id"] in chosen]
    if len(rows) != len(chosen) or {r["split"] for r in rows} != {"cal_fit"}:
        raise RuntimeError("selection samples must all come from cal_fit")
    reference = archive(json.loads(E0V_EVAL.read_text()), "cal_fit")
    values = await collect(srv, client, paths.production, rows, reference)
    ref_values = [reference["rows"][r["sample_id"]][0] for r in rows]
    ids = [reference["rows"][r["sample_id"]][1] for r in rows]
    candidate, ref = decisions(rows, values, cal), decisions(rows, ref_values, cal)
    thresholds = cal.triage_thresholds({r["decision_type"] for r in rows})
    out = BUILD / f"{base['engine_row']}_selection_logprobs.npz"
    save_logprobs(out, rows, ids, values)
    comparison = parity(ref, candidate)
    for unavailable in ("max_abs_raw", "rmse_raw"):
        comparison.pop(unavailable)
    save_json(
        ARTIFACTS / f"{base['engine_row']}_selection.json",
        {
            **base,
            "split": "cal_fit selection samples (held back from GPTQ calibration)",
            "samples": len(rows),
            "reference": "E0v BF16 eager cal_fit logits",
            "reference_logits_sha256": reference["sha256"],
            "option_logprobs": {"path": str(out), "sha256": sha256(out)},
            "parity_vs_e0v": comparison,
            "candidate": asdict(quality(candidate, thresholds)),
            "e0v_reference": asdict(quality(ref, thresholds)),
        },
    )
    print(f"selection {base['engine_row']}: {comparison}", flush=True)


async def evaluate(
    srv: Any, client: Any, paths: BenchmarkPaths, cal: StockCalibration, base: dict[str, Any]
) -> None:
    frozen = json.loads(paths.lock.read_text())["splits"]["val_eval"]
    rows = read_split(paths.production, "val_eval", frozen)
    golden = json.loads(B0_EVAL.read_text())
    reference = archive(golden, "val_eval")
    values = await collect(srv, client, paths.production, rows, reference)
    ids = [reference["rows"][r["sample_id"]][1] for r in rows]
    candidate = decisions(rows, values, cal)
    ref = decisions(rows, [reference["rows"][r["sample_id"]][0] for r in rows], cal)
    out = BUILD / f"{base['engine_row']}_val_eval_logprobs.npz"
    save_logprobs(out, rows, ids, values)
    comparison = parity(ref, candidate)
    for unavailable in ("max_abs_raw", "rmse_raw"):
        comparison.pop(unavailable)
    thresholds = cal.triage_thresholds({r["decision_type"] for r in rows})
    results = stratified_quality(candidate, thresholds)
    save_json(
        ARTIFACTS / f"{base['engine_row']}_eval.json",
        {
            **base,
            "concurrency": 1,
            "batch_size": 1,
            "readout": "normalized option log-probabilities",
            "stock_eager_calibration": True,
            "eager_reference_sha256": reference["sha256"],
            "golden_logits": {
                "val_eval": {"path": str(out), "sha256": sha256(out), "samples": len(rows)}
            },
            "parity_vs_e0": comparison,
            "val_eval": {key: asdict(result) for key, result in results.items()},
        },
    )
    print(f"val_eval Top-1 {results['overall'].accuracy:.2%}, parity {comparison}", flush=True)


async def collect_split(
    srv: Any, client: Any, paths: BenchmarkPaths, split: str, base: dict[str, Any]
) -> None:
    """B3: raw option log-probabilities on one frozen split, aligned to E0's option token IDs."""
    frozen = json.loads(paths.lock.read_text())["splits"][split]
    rows = read_split(paths.production, split, frozen)
    reference = archive(json.loads(B0_EVAL.read_text()), split)
    values = await collect(srv, client, paths.production, rows, reference)
    ids = [reference["rows"][r["sample_id"]][1] for r in rows]
    out = Path("build/b3") / f"{base['engine_row']}_{split}_logprobs.npz"
    save_logprobs(out, rows, ids, values)
    save_json(
        Path("artifacts/b3") / f"{base['engine_row']}_{split}_collection.json",
        {
            **base,
            "gate": "B3",
            "split": split,
            "samples": len(rows),
            "split_records_sha256": frozen["records_sha256"],
            "readout": "option log-probabilities over the full vocabulary, E0 option order",
            "option_token_reference": str(B0_EVAL),
            "option_logprobs": {"path": str(out), "sha256": sha256(out)},
        },
    )
    print(f"collected {len(rows)} {split} samples for {base['engine_row']}", flush=True)


async def run(args: argparse.Namespace) -> None:
    if package("vllm") != "0.31.0":
        raise RuntimeError("this harness requires vLLM 0.31.0")
    paths = benchmark_paths(args.data, "v2")
    provenance = header(args.model, paths.lock)
    provenance["gate"] = "B2"
    base: dict[str, Any] = {
        **provenance,
        "engine_row": args.row,
        "served_checkpoint": checkpoint_record(args.checkpoint, args.model, args.build),
        "ple": args.ple,
        "vllm_max_model_length": 1024,
        "vllm_gpu_memory_fraction": None if args.kv_cache_bytes else 0.90,
        "vllm_kv_cache_memory_bytes": args.kv_cache_bytes,
    }
    extension = "basal_opt.runners.vllm_metrics.WorkerMetrics"
    if args.ple != "bf16":
        os.environ["BASAL_OPT_PLE"] = args.ple
        extension = "basal_opt.runners.vllm_ple.PleWorkerMetrics"
    flags = server.parser().parse_args(
        [
            "--model",
            str(args.checkpoint),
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
        if args.kv_cache_bytes:
            keyword["kv_cache_memory_bytes"] = args.kv_cache_bytes
        original_init(instance, *positional, **keyword, worker_extension_cls=extension)

    with patch.object(LLM, "__init__", initialize):
        srv = server.Server(flags)
    rpc = srv.backend.llm.collective_rpc
    if args.ple != "bf16":
        (base["ple_report"],) = rpc("ple_report")
    (base["startup_peak_allocated_bytes"],) = rpc("peak_benchmark_gpu_memory")
    (base["steady_allocated_bytes"],) = rpc("allocated_gpu_memory")
    calibration = StockCalibration.load(args.model / "CALIBRATION.json")
    base["listener"] = args.listener
    async with localhost(srv, flags, timeout=600, listener=args.listener) as client:
        if args.select:
            await select(srv, client, paths, calibration, base)
            return
        if args.eval:
            await evaluate(srv, client, paths, calibration, base)
            return
        if args.collect:
            await collect_split(srv, client, paths, args.collect, base)
            return
        frozen = json.loads(paths.lock.read_text())["splits"]["val_eval"]
        rows = read_split(paths.production, "val_eval", frozen)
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
        suffix = "_memory" if args.kv_cache_bytes else ""
        if args.listener != "harness":
            suffix += f"_{args.listener}"
        if args.repeat:
            # B2 variance check: a fresh-process repeat beside the recorded row, never replacing it.
            suffix += f"_repeat{args.repeat}"
        save_json(
            ARTIFACTS / f"{args.row}_timing_cold_c{args.cold}{suffix}.json",
            {
                **base,
                **timing,
                "vllm_caches": "default prefix and multimodal caches, fresh process",
                "vision_encoder_calls": encoder_calls,
            },
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True, help="pinned BF16 snapshot")
    parser.add_argument("--checkpoint", type=Path, help="served weights (default: --model)")
    parser.add_argument("--build", type=Path, help="build manifest of a quantized checkpoint")
    parser.add_argument("--row", required=True, help="engine row name used in output paths")
    parser.add_argument("--ple", choices=("bf16", "offload", "int8"), default="bf16")
    parser.add_argument("--kv-cache-bytes", type=int, help="explicit KV pool instead of 0.90")
    parser.add_argument("--data", type=Path, default=Path("benchmarks/data"))
    parser.add_argument(
        "--listener",
        choices=LISTENERS,
        default="harness",
        help="ipproto_tcp: B2 diagnostic timing with TCP_NODELAY on accepted connections",
    )
    parser.add_argument(
        "--repeat",
        default=0,
        type=int,
        help="N > 0 with --cold writes a repeat as <row>_timing_cold_c<C>..._repeatN (variance)",
    )
    phase = parser.add_mutually_exclusive_group(required=True)
    phase.add_argument("--select", action="store_true")
    phase.add_argument("--eval", action="store_true")
    phase.add_argument("--cold", type=int, choices=(1, 8, 32))
    phase.add_argument("--collect", choices=("cal_fit", "val_eval"))
    args = parser.parse_args()
    args.checkpoint = args.checkpoint or args.model
    asyncio.run(run(args))


if __name__ == "__main__":
    main()
