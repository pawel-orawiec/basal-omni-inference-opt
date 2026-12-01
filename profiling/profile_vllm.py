"""Capture the B0 vLLM BF16 HTTP path with the CUDA profiler API in the vLLM worker.

Run with the separate vLLM environment. The capture sends the B0 v2 warmup IDs and the first timed
IDs, which this process has not served before. Afterwards it replays the captured requests without
profiling and counts vision-tower calls, so the artifact shows whether repeated prompts skip the
vision encoder under vLLM's default prefix and multimodal caches.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import subprocess
import sys
from pathlib import Path
from typing import Any
from unittest.mock import patch

import torch
from basal import server

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks" / "scripts"))
from profile_eager import phase  # noqa: E402
from run_bf16 import benchmark_paths, header, localhost, package, read_split, save_json  # noqa: E402
from run_pilot import request_for  # noqa: E402

EXTENSION = "basal_opt.runners.vllm_metrics.WorkerMetrics"


def vllm_server(model: Path) -> tuple[Any, Any]:
    """The B0 vLLM media server with the measurement-only worker extension."""
    flags = server.parser().parse_args(
        [
            "--model",
            str(model),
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
        original_init(instance, *positional, **keyword, worker_extension_cls=EXTENSION)

    with patch.object(LLM, "__init__", initialize):
        return server.Server(flags), flags


async def run(args: argparse.Namespace) -> None:
    if package("vllm") != "0.31.0":
        raise RuntimeError("this capture requires vLLM 0.31.0")
    paths = benchmark_paths(args.data, "v2")
    metadata = header(args.model, paths.lock)
    frozen = json.loads(paths.lock.read_text())
    timing = json.loads((paths.artifacts / "baseline_vllm_timing.json").read_text())
    if timing["dataset"] != metadata["dataset"] or timing["model"] != metadata["model"]:
        raise ValueError("capture must use the baseline's frozen dataset and model")
    rows = read_split(paths.production, "val_eval", frozen["splits"]["val_eval"])
    by_id = {row["sample_id"]: row for row in rows}
    warm_ids, capture_ids = timing["warmup_sample_ids"], timing["timed_sample_ids"][: args.requests]
    warmup = [request_for(by_id[i], paths.production)[0] for i in warm_ids]
    capture = [request_for(by_id[i], paths.production)[0] for i in capture_ids]
    srv, flags = vllm_server(args.model)
    rpc = srv.backend.llm.collective_rpc
    (installed,) = rpc("install_vision_ranges")
    if "vision_tower.encoder" not in installed:
        raise RuntimeError(f"vision tower not found in the vLLM model: {installed}")

    def calls() -> int:
        (count,) = rpc("vision_tower_call_count")
        return int(count)

    async with localhost(srv, flags, listener="harness") as client:
        await phase(client, warmup, args.concurrency)
        before = calls()
        rpc("start_cuda_profiler")
        try:
            with torch.cuda.nvtx.range("b1_http_capture"):
                await phase(client, capture, args.concurrency)
        finally:
            rpc("stop_cuda_profiler")
        captured = calls() - before
        await phase(client, capture, args.concurrency)
        repeated = calls() - before - captured
    metadata.update(
        gate="B1",
        engine="vllm",
        concurrency=args.concurrency,
        batch_size=1,
        warmup_sample_ids=warm_ids,
        capture_sample_ids=capture_ids,
        vllm_gpu_memory_fraction=0.90,
        vllm_max_model_length=1024,
        vllm_caches="default prefix and multimodal caches",
        vision_tower_calls_in_capture=captured,
        vision_tower_calls_on_uncaptured_repeat=repeated,
        nsys=subprocess.check_output(["nsys", "--version"], text=True).strip(),
    )
    save_json(args.metadata, metadata)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--data", default=Path("benchmarks/data"), type=Path)
    parser.add_argument("--concurrency", required=True, type=int, choices=(1, 32))
    parser.add_argument("--metadata", required=True, type=Path)
    parser.add_argument(
        "--requests",
        default=64,
        type=int,
        choices=range(1, 65),
        metavar="1..64",
        help="timed requests captured in the profiler window (first IDs of the B0 sequence)",
    )
    asyncio.run(run(parser.parse_args()))


if __name__ == "__main__":
    main()
