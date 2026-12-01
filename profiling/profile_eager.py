"""Capture the instrumented B0 eager HTTP path with the CUDA profiler API."""

from __future__ import annotations

import argparse
import asyncio
import json
import subprocess
import sys
from collections.abc import Callable
from contextlib import ExitStack
from contextvars import ContextVar
from functools import wraps
from pathlib import Path
from typing import Any
from unittest.mock import patch

import torch
from basal import media, server

# The baseline harness is a repo-local script.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks" / "scripts"))
from run_bf16 import benchmark_paths, header, localhost, read_split, save_json, served  # noqa: E402
from run_pilot import request_for  # noqa: E402

Body = dict[str, object]
VISION_TRANSFER = ContextVar("vision_transfer", default=False)


def annotate(function: Callable[..., Any], name: str) -> Callable[..., Any]:
    @wraps(function)
    def with_range(*args: Any, **kwargs: Any) -> Any:
        with torch.cuda.nvtx.range(name):
            return function(*args, **kwargs)

    return with_range


def attach(stack: ExitStack, srv: Any) -> None:
    backend = srv.backend
    gemma = backend.g4
    model = backend.model.model
    for obj, method, label in (
        (media, "_image", "S1_image_decode"),
        (backend.proc, "_process_images", "S2_image_prep"),
        (model.vision_tower, "forward", "S4_vision_encoder"),
        (model.embed_vision, "forward", "S5a_image_projection"),
        (gemma, "_embed", "S5b_token_and_ple"),
        (gemma, "_pass", "S6_llm_prefill"),
        (backend, "_codes", "S7a_option_readout"),
        (server, "temper", "S7b_temperature"),
        (backend, "run_media", "eager_media_backend"),
    ):
        original = getattr(obj, method)
        stack.enter_context(patch.object(obj, method, annotate(original, label)))

    original_features = gemma.media_features
    original_to = torch.Tensor.to

    def media_features(enc: Any) -> Any:
        token = VISION_TRANSFER.set(True)
        try:
            return original_features(enc)
        finally:
            VISION_TRANSFER.reset(token)

    def tensor_to(tensor: Any, *args: Any, **kwargs: Any) -> Any:
        device = args[0] if args else kwargs.get("device")
        if (
            VISION_TRANSFER.get()
            and tensor.device.type == "cpu"
            and isinstance(device, (torch.device, str))
            and torch.device(device).type == "cuda"
        ):
            with torch.cuda.nvtx.range("S3_vision_input_h2d"):
                return original_to(tensor, *args, **kwargs)
        return original_to(tensor, *args, **kwargs)

    stack.enter_context(patch.object(gemma, "media_features", media_features))
    stack.enter_context(patch.object(torch.Tensor, "to", tensor_to))


async def phase(client: Any, bodies: list[Body], concurrency: int) -> None:
    work = iter(bodies)

    async def lane() -> None:
        for body in work:
            await served(client, body)

    await asyncio.gather(*(lane() for _ in range(concurrency)))


def eager_server(model: Path) -> tuple[Any, Any]:
    """The pinned B0 eager BF16 media server (one option order, local host only)."""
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
            "--host",
            "127.0.0.1",
        ]
    )
    return server.Server(flags), flags


async def run(args: argparse.Namespace) -> None:
    paths = benchmark_paths(args.data, "v2")
    metadata = header(args.model, paths.lock)
    frozen = json.loads(paths.lock.read_text())
    timing = json.loads((paths.artifacts / "baseline_timing.json").read_text())
    if timing["dataset"] != metadata["dataset"] or timing["model"] != metadata["model"]:
        raise ValueError("capture must use the baseline's frozen dataset and model")
    rows = read_split(paths.production, "val_eval", frozen["splits"]["val_eval"])
    by_id = {row["sample_id"]: row for row in rows}
    warm_ids, capture_ids = timing["warmup_sample_ids"], timing["timed_sample_ids"][: args.requests]
    warmup = [request_for(by_id[i], paths.production)[0] for i in warm_ids]
    capture = [request_for(by_id[i], paths.production)[0] for i in capture_ids]
    srv, flags = eager_server(args.model)
    with ExitStack() as stack:
        attach(stack, srv)
        async with localhost(srv, flags, args.http_timeout, listener="harness") as client:
            await phase(client, warmup, args.concurrency)
            torch.cuda.synchronize()
            torch.cuda.profiler.start()
            try:
                with torch.cuda.nvtx.range("b1_http_capture"):
                    await phase(client, capture, args.concurrency)
                    torch.cuda.synchronize()
            finally:
                torch.cuda.profiler.stop()
    metadata.update(
        gate="B1",
        concurrency=args.concurrency,
        batch_size=1,
        warmup_sample_ids=warm_ids,
        capture_sample_ids=capture_ids,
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
    parser.add_argument(
        "--http-timeout",
        default=120.0,
        type=float,
        help="client timeout in seconds (raise it for slow counter replay passes)",
    )
    asyncio.run(run(parser.parse_args()))


if __name__ == "__main__":
    main()
