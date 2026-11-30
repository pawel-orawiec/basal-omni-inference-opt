"""B2 phase 2: direct eager batches of 8 and 32 on E0v, judged by the B2 parity rule.

Runs all 800 frozen v2 `val_eval` decisions through the B0 batched direct forward (`batch_logits`)
in frozen order at each batch size, with the vision tower on E0v's memory-efficient BF16 attention.
Writes the option logits in the golden-archive format, plus an evaluation record that
`compare_b2.py` pairs with the B = 1 golden logits. A batch size is timed (Rule 1: 20 warmup and
200 timed synchronized batches over the B0 shuffled sequence) only if its comparison passes the
rule. B = 1 E0v direct is timed as the batch-speedup reference.
"""

from __future__ import annotations

import argparse
import json
import random
import subprocess
import sys
import time
from dataclasses import asdict
from itertools import cycle, islice
from pathlib import Path
from typing import Any

import numpy as np
import torch
from basal import server
from build_dataset import sha256
from run_bf16 import benchmark_paths, header, peak_vram, prepare, read_split, save_json
from run_bf16_batch import batch_logits, synchronized
from run_pilot import request_for

from basal_opt.eval.calibration import StockCalibration
from basal_opt.eval.metrics import Decision, stratified_quality
from basal_opt.runners.vision_attention import vision_attention

ARTIFACTS = Path("artifacts/b2")
BUILD = Path("build/b2")


def evaluate(
    srv: Any, rows: list[Any], root: Path, batch: int, cal: StockCalibration
) -> dict[str, Any]:
    bodies = [request_for(row, root)[0] for row in rows]
    logits: list[tuple[float, ...]] = []
    torch.cuda.reset_peak_memory_stats()
    for start in range(0, len(bodies), batch):
        logits.extend(batch_logits(srv, bodies[start : start + batch]))
    torch.cuda.synchronize()
    peak = torch.cuda.max_memory_allocated()
    option_ids = [tuple(prepare(srv, body)[1][0]) for body in bodies]
    counts = np.asarray([len(row) for row in logits], dtype=np.int32)
    if any(len(ids) != n for ids, n in zip(option_ids, counts, strict=True)):
        raise RuntimeError("option IDs and logits differ in length")
    BUILD.mkdir(parents=True, exist_ok=True)
    path = BUILD / f"e0v_b{batch}_val_eval_logits.npz"
    temporary = path.with_suffix(".tmp.npz")
    np.savez_compressed(
        temporary,
        sample_ids=[row["sample_id"] for row in rows],
        offsets=np.r_[0, np.cumsum(counts)],
        option_logits=np.asarray([x for row in logits for x in row], dtype=np.float32),
        option_token_ids=np.asarray([x for ids in option_ids for x in ids], dtype=np.int32),
    )
    temporary.replace(path)
    decisions = []
    for row, values in zip(rows, logits, strict=True):
        kind, options = row["decision_type"], tuple(row["options"])
        decisions.append(
            Decision(
                kind,
                options,
                row["ground_truth_index"],
                values,
                cal.temperature(kind, len(options)),
            )
        )
    thresholds = cal.triage_thresholds({row.decision_type for row in decisions})
    strata = stratified_quality(decisions, thresholds)
    return {
        "golden_logits": {
            "val_eval": {"path": str(path), "sha256": sha256(path), "samples": len(rows)}
        },
        "val_eval": {key: asdict(value) for key, value in strata.items()},
        "eval_torch_peak_allocated_bytes": peak,
    }


def timing(srv: Any, bodies: list[Any], batch: int) -> dict[str, Any]:
    work = cycle(bodies)
    for _ in range(20):
        synchronized(srv, list(islice(work, batch)), None)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    latencies = []
    with peak_vram() as peak:
        for _ in range(200):
            data = list(islice(work, batch))
            start = time.perf_counter()
            synchronized(srv, data, None)
            latencies.append(time.perf_counter() - start)
    p50, p95, p99 = np.percentile(latencies, [50, 95, 99]) * 1_000
    return {
        "concurrency": 1,
        "batch_size": batch,
        "warmup_iterations": 20,
        "timed_iterations": len(latencies),
        "p50_ms": float(p50),
        "p95_ms": float(p95),
        "p99_ms": float(p99),
        "decisions_per_second": batch * len(latencies) / sum(latencies),
        "torch_peak_allocated_bytes": torch.cuda.max_memory_allocated(),
        "nvml_sampled_peak_process_mib": peak[0],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--data", default=Path("benchmarks/data"), type=Path)
    args = parser.parse_args()
    paths = benchmark_paths(args.data, "v2")
    provenance = header(args.model, paths.lock)
    provenance.update(gate="B2", engine_row="E0v", vision_attention="efficient_bf16")
    frozen = json.loads(paths.lock.read_text())
    rows = read_split(paths.production, "val_eval", frozen["splits"]["val_eval"])
    cal = StockCalibration.load(args.model / "CALIBRATION.json")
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
    sequence = list(rows)
    random.Random(42).shuffle(sequence)
    bodies = [request_for(row, paths.production)[0] for row in sequence]
    cases: list[dict[str, Any]] = []
    with vision_attention(srv.backend.model.model.vision_tower, "efficient_bf16"):
        cases.append({**timing(srv, bodies, 1), "status": "measured", "role": "reference"})
        print(cases[-1], flush=True)
        for batch in (8, 32):
            case: dict[str, Any] = {"concurrency": 1, "batch_size": batch}
            cases.append(case)
            try:
                record = {
                    **provenance,
                    "batch_size": batch,
                    **evaluate(srv, rows, paths.production, batch, cal),
                }
            except torch.OutOfMemoryError as error:
                case.update(status="out_of_memory", error=str(error))
                print(case, flush=True)
                continue
            eval_path = ARTIFACTS / f"e0v_b{batch}_eval.json"
            save_json(eval_path, record)
            comparison = ARTIFACTS / f"e0v_b{batch}_comparison.json"
            subprocess.run(
                [
                    sys.executable,
                    "benchmarks/scripts/compare_b2.py",
                    str(eval_path),
                    str(comparison),
                    "--model",
                    str(args.model),
                    "--data",
                    str(paths.production),
                ],
                check=True,
                stdout=subprocess.DEVNULL,
            )
            rule = json.loads(comparison.read_text())["b2_parity_rule"]
            case.update(
                evaluation=str(eval_path),
                comparison=str(comparison),
                parity_rule_status=rule["status"],
                eval_torch_peak_allocated_bytes=record["eval_torch_peak_allocated_bytes"],
            )
            if rule["status"] != "passed":
                case["status"] = "missed_parity"
            else:
                try:
                    case.update(timing(srv, bodies, batch), status="measured")
                except torch.OutOfMemoryError as error:
                    case.update(status="out_of_memory", error=str(error))
            print(case, flush=True)
    save_json(
        ARTIFACTS / "e0v_direct_batches.json",
        {
            **provenance,
            "direct_eager": cases,
            "parity_rule": "B2 parity rule against the B0 B = 1 golden logits on all val_eval",
            "eval_order": "frozen val_eval order, consecutive batches",
            "timing_sequence_seed": 42,
            "nvml_poll_interval_s": 0.1,
        },
    )


if __name__ == "__main__":
    main()
