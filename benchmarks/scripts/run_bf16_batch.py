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

Body = dict[str, object]


def batch_logits(srv: Any, bodies: Sequence[Body]) -> list[tuple[float, ...]]:
    backend = srv.backend
    gemma = backend.g4
    prompts, code_ids, encodings = [], [], []
    with torch.no_grad():
        for body in bodies:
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
            enc = backend.proc(
                text=[prompt],
                return_tensors="pt",
                images=[media["images"]],
                images_kwargs={"max_soft_tokens": media["max_soft_tokens"]},
            )
            encodings.append(enc)
            prompts.append(enc["input_ids"][0].tolist())
            code_ids.extend(ids)

        device = gemma.lm.embed_tokens.weight.device
        dtype = gemma.lm.embed_tokens.weight.dtype
        pixels = torch.cat([enc["pixel_values"] for enc in encodings]).to(device, dtype)
        positions = torch.cat([enc["image_position_ids"] for enc in encodings]).to(device)
        features = backend.model.model.get_image_features(
            pixels,
            positions,
            return_dict=True,
        ).pooler_output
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


def synchronized(srv: Any, data: Sequence[Body]) -> None:
    if len(data) == 1:
        direct(srv, data[0])
    else:
        batch_logits(srv, data)
    torch.cuda.synchronize()


def run(model: Path, root: Path, dataset: str) -> None:
    paths = benchmark_paths(root, dataset)
    provenance = header(model, paths.lock)
    frozen = json.loads(paths.lock.read_text())
    rows = read_split(paths.production, "val_eval", frozen["splits"]["val_eval"])
    pilot = json.loads((paths.pilot / "pilot.manifest.json").read_text())["splits"]["pilot"]
    pilot_rows = read_split(paths.pilot, "pilot", pilot)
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
    reference_inputs = [request_for(row, paths.pilot)[0] for row in pilot_rows[:32]]
    reference = []
    for body in reference_inputs:
        with capture(srv) as output:
            direct(srv, body)
        reference.extend(output.logits)

    random.Random(42).shuffle(rows)
    bodies = [request_for(row, paths.production)[0] for row in rows]
    results: list[dict[str, Any]] = []
    for batch_size in (1, 8, 32):
        result: dict[str, Any] = {"concurrency": 1, "batch_size": batch_size}
        results.append(result)
        try:
            if batch_size > 1:
                actual = []
                for i in range(0, len(reference_inputs), batch_size):
                    actual.extend(batch_logits(srv, reference_inputs[i : i + batch_size]))
                error = [
                    np.asarray(test) - np.asarray(ref)
                    for ref, test in zip(reference, actual, strict=True)
                ]
                centered = max(float(np.abs(delta - delta.mean()).max()) for delta in error)
                result["parity_samples"] = len(reference)
                result["max_abs_centered_logit_error"] = centered
                if centered > 1e-2:
                    result["status"] = "missed_parity"
                    print(result, flush=True)
                    continue
            work = cycle(bodies)
            for _ in range(20):
                synchronized(srv, list(islice(work, batch_size)))
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            latencies = []
            with peak_vram() as peak:
                for _ in range(200):
                    batch = list(islice(work, batch_size))
                    start = time.perf_counter()
                    synchronized(srv, batch)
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
    save_json(
        paths.artifacts / "baseline_direct_batches.json",
        {
            **provenance,
            "direct_eager": results,
            "nvml_poll_interval_s": 0.1,
            "request_sequence_seed": 42,
            "sequence_cycles_over": len(rows),
        },
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--data", type=Path, default=Path("benchmarks/data"))
    parser.add_argument("--dataset", choices=("v1", "v2"), default="v1")
    args = parser.parse_args()
    run(args.model, args.data, args.dataset)


if __name__ == "__main__":
    main()
