"""B2 work item 6: is the time outside the backend a TCP stall in the in-process HTTP harness?

The B0 harness (`run_bf16.localhost`) binds its listener with `socket.socket()`, whose protocol
number is 0. asyncio sets `TCP_NODELAY` on a transport only when `sock.proto == IPPROTO_TCP`, so
connections accepted from that listener keep Nagle's algorithm. uvicorn writes a response's
headers and body in separate writes, so the body can wait for the client's delayed ACK (40 ms
minimum on Linux).

This probe needs no GPU. It serves a minimal Starlette app with the same uvicorn settings and the
same httpx client settings as the harness. The handler holds the request for a fixed time in an
executor thread, standing in for the backend, and returns a basal-sized JSON answer. The probe
compares a listener created as the harness does with one created with `IPPROTO_TCP`, reports
`TCP_NODELAY` on the accepted sockets and the per-request latency above the hold time.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import platform
import socket
import subprocess
import time
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path
from typing import Any

import httpx
import numpy as np
import uvicorn
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import JSONResponse
from starlette.routing import Route

from basal_opt.common.platform import require_platform_architecture
from basal_opt.common.provenance import command_line

LISTENERS: dict[str, Callable[[], socket.socket]] = {
    "harness_proto_0": socket.socket,
    "ipproto_tcp": lambda: socket.socket(socket.AF_INET, socket.SOCK_STREAM, socket.IPPROTO_TCP),
}
ANSWER = {"answers": {"decision": {"label": "x" * 16, "probs": [0.1] * 8}}, "usage": {}}


def app(hold_ms: float) -> Starlette:
    async def decide(request: Request) -> JSONResponse:
        await request.json()
        await asyncio.get_running_loop().run_in_executor(None, time.sleep, hold_ms / 1e3)
        return JSONResponse(ANSWER)

    return Starlette(routes=[Route("/v1/basal", decide, methods=["POST"])])


@asynccontextmanager
async def served(make: Callable[[], socket.socket], hold_ms: float) -> AsyncIterator[Any]:
    config = uvicorn.Config(
        app(hold_ms), host="127.0.0.1", port=0, log_level="warning", http="httptools"
    )
    httpd = uvicorn.Server(config)
    with make() as listener:
        listener.bind(("127.0.0.1", 0))
        port = listener.getsockname()[1]
        task = asyncio.create_task(httpd.serve(sockets=[listener]))
        try:
            while not httpd.started:
                await asyncio.sleep(0.01)
            async with httpx.AsyncClient(
                base_url=f"http://127.0.0.1:{port}", timeout=60, trust_env=False
            ) as client:
                yield client, httpd
        finally:
            httpd.should_exit = True
            await task


def accepted_nodelay(httpd: Any) -> list[int]:
    values = []
    for server in getattr(httpd, "servers", []):
        for connection in getattr(server, "_transports", []) or []:
            sock = connection.get_extra_info("socket")
            values.append(sock.getsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY))
    for connection in getattr(httpd.server_state, "connections", set()):
        transport = getattr(connection, "transport", None)
        sock = transport.get_extra_info("socket") if transport is not None else None
        if sock is not None:
            values.append(sock.getsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY))
    return values


async def run(args: argparse.Namespace) -> None:
    body = {"state": "s" * 200, "media": [{"type": "image", "data": "A" * args.body_bytes}]}
    results: dict[str, Any] = {}
    for name, make in LISTENERS.items():
        async with served(make, args.hold_ms) as (client, httpd):
            latency = []
            for step in range(args.warmup + args.timed):
                begin = time.perf_counter()
                response = await client.post("/v1/basal", json=body)
                response.raise_for_status()
                if step >= args.warmup:
                    latency.append((time.perf_counter() - begin) * 1e3)
                if step == 0:
                    flags = accepted_nodelay(httpd)
            p50, p95, p99 = np.percentile(latency, [50, 95, 99])
            results[name] = {
                "accepted_socket_tcp_nodelay": flags,
                "p50_ms": float(p50),
                "p95_ms": float(p95),
                "p99_ms": float(p99),
                "p50_above_hold_ms": float(p50) - args.hold_ms,
            }
            print(name, json.dumps(results[name]), flush=True)
    require_platform_architecture("rtx3090_server")
    output = {
        "gate": "B2",
        "probe": "http_transport",
        "platform": "rtx3090_server",
        "git_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "cpu": platform.processor() or platform.machine(),
        "kernel": platform.release(),
        "hold_ms": args.hold_ms,
        "body_bytes": len(json.dumps(body)),
        "warmup_requests": args.warmup,
        "timed_requests": args.timed,
        "concurrency": 1,
        "software": {
            "python": platform.python_version(),
            "httpx": httpx.__version__,
            "httpcore": version("httpcore"),
            "uvicorn": uvicorn.__version__,
            "httptools": version("httptools"),
            "starlette": version("starlette"),
        },
        "command": command_line(),
        "results": results,
    }
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(output, indent=2) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hold-ms", default=100.0, type=float)
    parser.add_argument("--body-bytes", default=8000, type=int)
    parser.add_argument("--warmup", default=32, type=int)
    parser.add_argument("--timed", default=224, type=int)
    parser.add_argument("--output", type=Path)
    asyncio.run(run(parser.parse_args()))


if __name__ == "__main__":
    main()
