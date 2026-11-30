"""Probe direct eager batch parity and measure eligible BF16 batches."""

from __future__ import annotations

import argparse
import json
import random
import time
from collections.abc import Sequence
from itertools import cycle, islice
from pathlib import Path
from typing import Any

import numpy as np
import torch
from basal import server
from build_dataset import sha256
from run_bf16 import (
    benchmark_paths,
    capture,
    direct,
    header,
    peak_vram,
    prepare,
    read_split,
    save_json,
)
from run_pilot import request_for

from basal_opt.eval.calibration import StockCalibration
from basal_opt.eval.metrics import Decision, parity
from basal_opt.runners.base import DecisionSample

Body = dict[str, object]


def encode_request(srv: Any, body: Body) -> tuple[Any, Any]:
    backend = srv.backend
    messages, ids, media, _, _ = prepare(srv, body)
    prompt = (
        backend.tok.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        + backend.prefill
    )
    encoding = backend.proc(
        text=[prompt],
        return_tensors="pt",
        images=[media["images"]],
        images_kwargs={"max_soft_tokens": media["max_soft_tokens"]},
    )
    return encoding, ids


def batch_logits(
    srv: Any,
    bodies: Sequence[Body],
    vision_group_size: int | None = None,
) -> list[tuple[float, ...]]:
    backend = srv.backend
    gemma = backend.g4
    with torch.no_grad():
        encoded = [encode_request(srv, body) for body in bodies]
        encodings = [encoding for encoding, _ in encoded]
        prompts = [encoding["input_ids"][0].tolist() for encoding in encodings]
        code_ids = [ids for _, groups in encoded for ids in groups]

        device = gemma.lm.embed_tokens.weight.device
        dtype = gemma.lm.embed_tokens.weight.dtype
        features = []
        group_size = vision_group_size or len(encodings)
        for start in range(0, len(encodings), group_size):
            group = encodings[start : start + group_size]
            pixels = torch.cat([enc["pixel_values"] for enc in group]).to(device, dtype)
            positions = torch.cat([enc["image_position_ids"] for enc in group]).to(device)
            features.extend(
                backend.model.model.get_image_features(
                    pixels,
                    positions,
                    return_dict=True,
                ).pooler_output
            )
        token = gemma.media_ids["image"]
        if any(seq.count(token) != len(feat) for seq, feat in zip(prompts, features, strict=True)):
            raise RuntimeError("batched vision output does not match the prompt placeholder spans")
        offsets = [{"image": 0}]
        for feat in features[:-1]:
            offsets.append({"image": offsets[-1]["image"] + len(feat)})
        length = max(map(len, prompts))
        tokens = torch.tensor(
            [seq + [gemma.pad] * (length - len(seq)) for seq in prompts],
            device=device,
        )
        lens = torch.tensor(list(map(len, prompts)), device=device)
        pos = torch.arange(length, device=device).expand(len(bodies), -1)
        valid = pos < lens[:, None]
        h, pli = gemma._embed(tokens, {"image": torch.cat(features).to(dtype)}, offsets)
        _, hidden = gemma._pass(
            h,
            pli,
            pos,
            valid,
            read=lens - 1,
            blk=gemma._blocks(tokens),
        )
        readout = backend._code_readout()
        result = []
        for state, ids in zip(hidden, code_ids, strict=True):
            rows, idx, _ = readout.rows([ids])
            logits = readout.logits(state, rows).index_select(0, idx[0])
            result.append(tuple(logits.tolist()))
        return result


def synchronized(srv: Any, data: Sequence[Body], vision_group_size: int | None) -> None:
    if len(data) == 1:
        direct(srv, data[0])
    else:
        batch_logits(srv, data, vision_group_size)
    torch.cuda.synchronize()


def pilot_decision(
    row: DecisionSample, logits: tuple[float, ...], cal: StockCalibration
) -> Decision:
    kind = row["decision_type"]
    options = tuple(row["options"])
    return Decision(
        kind, options, row["ground_truth_index"], logits, cal.temperature(kind, len(options))
    )


def run(args: argparse.Namespace) -> None:
    model = args.model
    paths = benchmark_paths(args.data, args.dataset)
    provenance = header(model, paths.lock)
    pilot_manifest = paths.pilot / "pilot.manifest.json"
    pilot = json.loads(pilot_manifest.read_text())["splits"]["pilot"]
    pilot_rows = read_split(paths.pilot, "pilot", pilot)[:32]
    if len(pilot_rows) != 32:
        raise ValueError("batch parity requires 32 independent pilot samples")
    cal = StockCalibration.load(model / "CALIBRATION.json")
    flags = server.parser().parse_args(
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
    srv = server.Server(flags)
    reference_inputs = [request_for(row, paths.pilot)[0] for row in pilot_rows]
    reference = []
    for row, body in zip(pilot_rows, reference_inputs, strict=True):
        with capture(srv) as output:
            direct(srv, body)
        (logits,) = output.logits
        reference.append(pilot_decision(row, logits, cal))

    bodies = []
    if not args.parity_only:
        frozen = json.loads(paths.lock.read_text())
        rows = read_split(paths.production, "val_eval", frozen["splits"]["val_eval"])
        random.Random(42).shuffle(rows)
        bodies = [request_for(row, paths.production)[0] for row in rows]

    results: list[dict[str, Any]] = []
    for batch_size in (8, 32) if args.parity_only else (1, 8, 32):
        result: dict[str, Any] = {"concurrency": 1, "batch_size": batch_size}
        if args.vision_group_size is not None or args.parity_only:
            result["vision_group_size"] = min(batch_size, args.vision_group_size or batch_size)
            result["decoder_batch_size"] = batch_size
        results.append(result)
        try:
            if batch_size > 1:
                actual = []
                torch.cuda.reset_peak_memory_stats()
                for i in range(0, len(reference_inputs), batch_size):
                    actual.extend(
                        batch_logits(
                            srv, reference_inputs[i : i + batch_size], args.vision_group_size
                        )
                    )
                torch.cuda.synchronize()
                candidate = [
                    pilot_decision(row, logits, cal)
                    for row, logits in zip(pilot_rows, actual, strict=True)
                ]
                comparison = parity(reference, candidate)
                centered = comparison["max_abs_centered"]
                result["parity_samples"] = len(reference)
                result["max_abs_centered_logit_error"] = centered
                result["parity"] = comparison
                result["pilot_torch_peak_allocated_bytes"] = torch.cuda.max_memory_allocated()
                if centered > 1e-2:
                    result["status"] = "missed_parity"
                    print(result, flush=True)
                    continue
                if args.parity_only:
                    result["status"] = "passed_parity"
                    print(result, flush=True)
                    continue
            work = cycle(bodies)
            for _ in range(20):
                synchronized(srv, list(islice(work, batch_size)), args.vision_group_size)
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            latencies = []
            with peak_vram() as peak:
                for _ in range(200):
                    batch = list(islice(work, batch_size))
                    start = time.perf_counter()
                    synchronized(srv, batch, args.vision_group_size)
                    latencies.append(time.perf_counter() - start)
            p50, p95, p99 = np.percentile(latencies, [50, 95, 99]) * 1_000
            result.update(
                status="measured",
                warmup_iterations=20,
                timed_iterations=len(latencies),
                p50_ms=float(p50),
                p95_ms=float(p95),
                p99_ms=float(p99),
                decisions_per_second=batch_size * len(latencies) / sum(latencies),
                torch_peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                nvml_sampled_peak_process_mib=peak[0],
            )
        except torch.OutOfMemoryError as error:
            result.update(status="out_of_memory", error=str(error))
        print(result, flush=True)
    suffix = f"_vision_group_{args.vision_group_size}" if args.vision_group_size else ""
    if args.parity_only:
        suffix += "_pilot_parity"
    save_json(
        paths.artifacts / f"baseline_direct_batches{suffix}.json",
        {
            **provenance,
            "direct_eager": results,
            "pilot_manifest_sha256": sha256(pilot_manifest),
            "pilot_sample_ids": [row["sample_id"] for row in pilot_rows],
            "max_centered_error_limit": 1e-2,
            "nvml_poll_interval_s": None if args.parity_only else 0.1,
            "request_sequence_seed": None if args.parity_only else 42,
            "sequence_cycles_over": len(bodies) or None,
        },
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--data", type=Path, default=Path("benchmarks/data"))
    parser.add_argument("--dataset", choices=("v1", "v2"), default="v1")
    parser.add_argument("--vision-group-size", type=int, choices=range(1, 33), metavar="N")
    parser.add_argument("--parity-only", action="store_true")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
