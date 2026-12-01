"""B2 work item 6: where the eager HTTP request spends its time outside the backend.

ADR-0002 found about 44 ms between the E0 HTTP p50 and the direct in-process p50 at C = 1. This
probe serves the same pinned eager server over the same in-process HTTP client as the B0 timing
harness, C = 1, B = 1, and times every stage of each request with `perf_counter`. The backend call
is wrapped in `torch.cuda.synchronize()` on both sides, so its time is synchronized GPU time
(Rule 1). The direct path is timed on the same request sequence with the same stage timers.

Stages on the HTTP path (event-loop thread unless noted):
- client JSON encode of the request body and decode of the response (`json.dumps`/`json.loads`,
  timed on the same bodies as httpx sends them);
- ASGI app time: first ASGI call to the last response body message;
- `request_json` (read and parse the body), `Server.admit` (validation), `Server.media_of` (image
  decode, in an executor thread), `to_items`, `Server.branches_of`, `Server.ask_media` (prompt
  render, executor hop and the backend), `backend.run_media` (media-pool thread, synchronized),
  `Server.assemble` and the response JSON render;
- the residual of each layer: client total minus ASGI time (client and transport), and ASGI time
  minus the timed stages (scheduling, thread hops and untimed code).

A separate `cProfile` pass over the event-loop thread names the functions behind the residual. It
is measurement only and changes nothing in the served path.
"""

from __future__ import annotations

import argparse
import asyncio
import cProfile
import functools
import inspect
import json
import pstats
import random
import socket
import sys
import time
from collections import defaultdict
from collections.abc import Callable, Iterator
from contextlib import ExitStack, contextmanager
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

import numpy as np
import torch
from basal import media as basal_media
from basal import server
from starlette import responses as starlette_responses

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks" / "scripts"))
import run_bf16  # noqa: E402
from profile_eager import eager_server  # noqa: E402
from run_bf16 import benchmark_paths, header, localhost, prepare, read_split, save_json  # noqa: E402
from run_pilot import request_for  # noqa: E402

from basal_opt.runners.vision_attention import vision_attention  # noqa: E402

ROWS = {"E0": "upstream", "E0v": "efficient_bf16"}


class Stages:
    """Per-request stage durations (ms); requests run one at a time (C = 1)."""

    def __init__(self) -> None:
        self.current: dict[str, float] = defaultdict(float)
        self.calls: dict[str, int] = defaultdict(int)
        self.rows: list[dict[str, float]] = []

    def add(self, name: str, ms: float) -> None:
        self.current[name] += ms
        self.calls[name] += 1

    def close(self, keep: bool) -> None:
        if keep:
            self.rows.append(dict(self.current))
        self.current = defaultdict(float)

    def timed(self, name: str, fn: Callable[..., Any], sync: bool = False) -> Callable[..., Any]:
        if inspect.iscoroutinefunction(fn):

            @functools.wraps(fn)
            async def wrapped_async(*args: Any, **kwargs: Any) -> Any:
                begin = time.perf_counter()
                try:
                    return await fn(*args, **kwargs)
                finally:
                    self.add(name, (time.perf_counter() - begin) * 1e3)

            return wrapped_async

        @functools.wraps(fn)
        def wrapped(*args: Any, **kwargs: Any) -> Any:
            if sync:
                torch.cuda.synchronize()
            begin = time.perf_counter()
            try:
                result = fn(*args, **kwargs)
                if sync:
                    torch.cuda.synchronize()
                return result
            finally:
                self.add(name, (time.perf_counter() - begin) * 1e3)

        return wrapped


def timed_asgi(app: Any, stages: Stages) -> Any:
    async def asgi(scope: Any, receive: Any, send: Any) -> None:
        if scope["type"] != "http":
            await app(scope, receive, send)
            return
        begin = time.perf_counter()

        async def sending(message: Any) -> None:
            if message["type"] == "http.response.body" and not message.get("more_body", False):
                stages.add("asgi_app", (time.perf_counter() - begin) * 1e3)
            await send(message)

        await app(scope, receive, sending)

    return asgi


@contextmanager
def instrumented(srv: Any, stages: Stages) -> Iterator[None]:
    response = starlette_responses.JSONResponse  # imported by `served_app` when it builds the app

    class TimedResponse(response):  # type: ignore[misc, valid-type]
        def render(self, content: Any) -> bytes:
            begin = time.perf_counter()
            try:
                return bytes(super().render(content))
            finally:
                stages.add("response_render", (time.perf_counter() - begin) * 1e3)

    served_app = server.served_app
    with ExitStack() as stack:
        for target, name, stage, sync in (
            (server, "request_json", "request_json", False),
            (server, "to_items", "to_items", False),
            (basal_media, "decode", "image_decode", False),
            (srv, "admit", "admit", False),
            (srv, "media_of", "media_of", False),
            (srv, "branches_of", "branches_of", False),
            (srv, "ask_media", "ask_media", False),
            (srv, "assemble", "assemble", False),
            (srv.backend, "run_media", "run_media_synchronized", True),
        ):
            stack.enter_context(
                patch.object(target, name, stages.timed(stage, getattr(target, name), sync))
            )
        stack.enter_context(patch.object(starlette_responses, "JSONResponse", TimedResponse))
        stack.enter_context(
            patch.object(
                server,
                "served_app",
                lambda *a, **k: timed_asgi(served_app(*a, **k), stages),
            )
        )
        yield


def summary(rows: list[dict[str, float]]) -> dict[str, dict[str, float]]:
    names = sorted({name for row in rows for name in row})
    out = {}
    for name in names:
        values = np.array([row.get(name, 0.0) for row in rows])
        p50, p95, p99 = np.percentile(values, [50, 95, 99])
        out[name] = {
            "p50_ms": float(p50),
            "p95_ms": float(p95),
            "p99_ms": float(p99),
            "mean_ms": float(values.mean()),
        }
    return out


async def http_pass(
    srv: Any, flags: Any, bodies: list[dict[str, Any]], warmup: int, stages: Stages
) -> None:
    with instrumented(srv, stages):
        async with localhost(srv, flags, listener="harness") as client:
            for step, body in enumerate(bodies):
                encode = time.perf_counter()
                json.dumps(body)
                stages.add("client_json_encode", (time.perf_counter() - encode) * 1e3)
                begin = time.perf_counter()
                response = await client.post("/v1/basal", json=body)
                response.raise_for_status()
                total = (time.perf_counter() - begin) * 1e3
                decode = time.perf_counter()
                json.loads(response.content)
                stages.add("client_json_decode", (time.perf_counter() - decode) * 1e3)
                stages.add("http_request_total", total)
                stages.close(keep=step >= warmup)


def direct_pass(srv: Any, bodies: list[dict[str, Any]], warmup: int, stages: Stages) -> None:
    run_media = stages.timed("run_media_synchronized", srv.backend.run_media, sync=True)
    timed_prepare = stages.timed("prepare", prepare)
    with patch.object(basal_media, "decode", stages.timed("image_decode", basal_media.decode)):
        for step, body in enumerate(bodies):
            torch.cuda.synchronize()
            begin = time.perf_counter()
            messages, ids, media, kind, count = timed_prepare(srv, body)
            limit = getattr(srv, "context", None)
            ((probs, _, _),) = run_media(
                [messages],
                ids,
                media["images"],
                media["audio"],
                media["max_soft_tokens"],
                limit[0] if limit else None,
            )
            server.temper(torch.tensor(probs), server.temperature(srv.cal, kind, count))
            torch.cuda.synchronize()
            stages.add("direct_request_total", (time.perf_counter() - begin) * 1e3)
            stages.close(keep=step >= warmup)


async def loop_profile(
    srv: Any, flags: Any, bodies: list[dict[str, Any]], top: int
) -> list[dict[str, Any]]:
    """cProfile of the event-loop thread (client, uvicorn, request handling) over `bodies`."""
    profiler = cProfile.Profile()
    async with localhost(srv, flags, listener="harness") as client:
        await client.post("/v1/basal", json=bodies[0])
        profiler.enable()
        for body in bodies:
            (await client.post("/v1/basal", json=body)).raise_for_status()
        profiler.disable()
    stats = pstats.Stats(profiler)
    rows = []
    for (path, line, func), (_, calls, tottime, cumtime, _) in stats.stats.items():  # type: ignore[attr-defined]
        rows.append(
            {
                "function": f"{Path(path).name}:{line}:{func}",
                "calls_per_request": calls / len(bodies),
                "self_ms_per_request": tottime * 1e3 / len(bodies),
                "cumulative_ms_per_request": cumtime * 1e3 / len(bodies),
            }
        )
    rows.sort(key=lambda r: r["self_ms_per_request"], reverse=True)
    return rows[:top]


def residuals(http: dict[str, dict[str, float]], rows: list[dict[str, float]]) -> dict[str, float]:
    inside = (
        "request_json",
        "admit",
        "media_of",
        "to_items",
        "branches_of",
        "ask_media",
        "assemble",
        "response_render",
    )
    client = [r["http_request_total"] - r.get("asgi_app", 0.0) for r in rows]
    app = [r.get("asgi_app", 0.0) - sum(r.get(k, 0.0) for k in inside) for r in rows]
    ask = [r.get("ask_media", 0.0) - r.get("run_media_synchronized", 0.0) for r in rows]
    return {
        "client_and_transport_p50_ms": float(np.median(client)),
        "asgi_untimed_p50_ms": float(np.median(app)),
        "ask_media_outside_backend_p50_ms": float(np.median(ask)),
    }


async def run(args: argparse.Namespace) -> None:
    paths = benchmark_paths(args.data, "v2")
    metadata = header(args.model, paths.lock)
    lock = json.loads(paths.lock.read_text())
    rows = read_split(paths.production, "val_eval", lock["splits"]["val_eval"])
    sequence = list(rows)
    random.Random(42).shuffle(sequence)  # the B0 HTTP timing sequence
    selected = sequence[: args.warmup + args.timed]
    bodies = [request_for(row, paths.production)[0] for row in selected]
    srv, flags = eager_server(args.model)
    tower = srv.backend.model.model.vision_tower
    results: dict[str, Any] = {}
    for row, mode in ROWS.items():
        with vision_attention(tower, mode):
            http = Stages()
            await http_pass(srv, flags, bodies, args.warmup, http)
            direct = Stages()
            direct_pass(srv, bodies, args.warmup, direct)
            http_summary = summary(http.rows)
            direct_summary = summary(direct.rows)
            gap = (
                http_summary["http_request_total"]["p50_ms"]
                - direct_summary["direct_request_total"]["p50_ms"]
            )
            results[row] = {
                "vision_attention": mode,
                "http_stages": http_summary,
                "http_stage_calls_per_request": {
                    k: v / (args.warmup + args.timed) for k, v in http.calls.items()
                },
                "http_residuals": residuals(http_summary, http.rows),
                "direct_stages": direct_summary,
                "direct_stage_calls_per_request": {
                    k: v / (args.warmup + args.timed) for k, v in direct.calls.items()
                },
                "http_minus_direct_p50_ms": gap,
            }
            print(row, json.dumps(results[row]["http_residuals"]), f"gap {gap:.2f} ms", flush=True)
    with vision_attention(tower, "efficient_bf16"):
        # The harness listener is `socket.socket()` (protocol 0), so asyncio leaves Nagle on for
        # accepted connections. The same E0v HTTP pass with an IPPROTO_TCP listener isolates it.
        tcp = SimpleNamespace(
            socket=lambda: socket.socket(socket.AF_INET, socket.SOCK_STREAM, socket.IPPROTO_TCP)
        )
        nodelay = Stages()
        with patch.object(run_bf16, "socket", tcp):
            await http_pass(srv, flags, bodies, args.warmup, nodelay)
        nodelay_summary = summary(nodelay.rows)
        results["E0v_ipproto_tcp_listener"] = {
            "vision_attention": "efficient_bf16",
            "listener": "socket(AF_INET, SOCK_STREAM, IPPROTO_TCP)",
            "http_stages": nodelay_summary,
            "http_residuals": residuals(nodelay_summary, nodelay.rows),
            "http_minus_direct_p50_ms": nodelay_summary["http_request_total"]["p50_ms"]
            - results["E0v"]["direct_stages"]["direct_request_total"]["p50_ms"],
        }
        print(
            "E0v_ipproto_tcp_listener",
            json.dumps(results["E0v_ipproto_tcp_listener"]["http_residuals"]),
            flush=True,
        )
        profile_rows = await loop_profile(srv, flags, bodies[: args.profiled], args.top)
    metadata.update(
        gate="B2",
        probe="host_path",
        split="val_eval",
        request_sequence_seed=42,
        sample_ids=[row["sample_id"] for row in selected],
        concurrency=1,
        batch_size=1,
        warmup_requests=args.warmup,
        timed_requests=args.timed,
        listener="socket.socket() as in the B0 harness, except E0v_ipproto_tcp_listener",
        rows=results,
        event_loop_profile={
            "row": "E0v",
            "requests": args.profiled,
            "note": "cProfile of the event-loop thread only; idle waits appear as selector "
            "self time; profiler overhead inflates small functions",
            "top_by_self_time": profile_rows,
        },
    )
    save_json(args.output, metadata)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--data", default=Path("benchmarks/data"), type=Path)
    parser.add_argument("--warmup", default=32, type=int)
    parser.add_argument("--timed", default=224, type=int)
    parser.add_argument("--profiled", default=64, type=int)
    parser.add_argument("--top", default=40, type=int)
    parser.add_argument("--output", default=Path("artifacts/b2/host_path.json"), type=Path)
    args = parser.parse_args()
    if args.warmup < 20 or args.timed < 200:
        raise ValueError("Rule 1 requires at least 20 warmup and 200 timed requests")
    asyncio.run(run(args))


if __name__ == "__main__":
    main()
