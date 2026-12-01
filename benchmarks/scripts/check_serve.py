"""Smoke-check the default server launcher (`python -m basal_opt.serve`, ADR-0005).

Starts the launcher as its own process on a free port, waits for basal's ready line, sends the
first N `val_eval` requests over HTTP, and compares the returned probabilities with the recorded
E0v+compile+ple-offload option logits after the stock per-type temperatures. Writes
`artifacts/b2/serve_smoke.json`.
"""

from __future__ import annotations

import argparse
import json
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any

import httpx
import numpy as np
from run_bf16 import benchmark_paths, header, read_split, save_json
from run_pilot import request_for

from basal_opt.common.platform import require_platform_architecture
from basal_opt.common.provenance import portable
from basal_opt.eval.calibration import StockCalibration

RECORDED = Path("build/b2/e0v_compile_ple-offload_val_eval_logits.npz")
READY = "ready in"
PATCHED = "basal_opt: vision attention efficient_bf16, vision compile default"


def free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        probe.bind(("127.0.0.1", 0))
        return int(probe.getsockname()[1])


def healthy(port: int) -> bool:
    try:
        response = httpx.get(f"http://127.0.0.1:{port}/health", trust_env=False, timeout=5)
    except httpx.TransportError:  # the port is briefly closed between placeholder and uvicorn
        return False
    return bool(response.status_code == 200)


def softmax(values: np.ndarray) -> np.ndarray:
    shifted = np.exp(values - values.max())
    return np.asarray(shifted / shifted.sum())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--data", type=Path, default=Path("benchmarks/data"))
    parser.add_argument("--samples", type=int, default=64)
    parser.add_argument("--startup-timeout", type=float, default=600)
    args = parser.parse_args()
    require_platform_architecture("rtx3090_server")
    paths = benchmark_paths(args.data, "v2")
    provenance = header(args.model, paths.lock)
    lock = json.loads(paths.lock.read_text())["splits"]["val_eval"]
    rows = read_split(paths.production, "val_eval", lock)[: args.samples]
    recorded = np.load(RECORDED)
    index = {str(sample): i for i, sample in enumerate(recorded["sample_ids"])}
    offsets, logits = recorded["offsets"], recorded["option_logits"]
    calibration = StockCalibration.load(args.model / "CALIBRATION.json")

    port = free_port()
    command = [sys.executable, "-m", "basal_opt.serve", "--model", str(args.model)]
    command += ["--host", "127.0.0.1", "--port", str(port)]
    process = subprocess.Popen(
        command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1
    )
    log: list[str] = []
    try:
        assert process.stdout is not None
        deadline = time.monotonic() + args.startup_timeout
        while not any(READY in line for line in log):
            line = process.stdout.readline()
            if not line and process.poll() is not None:
                raise RuntimeError("launcher exited before it was ready:\n" + "".join(log[-20:]))
            if time.monotonic() > deadline:
                raise RuntimeError("launcher did not become ready in time")
            log.append(line)
            print(line, end="", flush=True)
        if not any(PATCHED in line for line in log):
            raise RuntimeError("launcher did not report the vision patches")
        stream = process.stdout
        threading.Thread(target=lambda: log.extend(stream), daemon=True).start()
        # basal's start-up placeholder answers 503 until uvicorn takes the port; a kept-alive
        # connection to it dies at the handover, so wait with one-shot requests first.
        while not healthy(port):
            if time.monotonic() > deadline:
                raise RuntimeError("launcher did not leave its start-up placeholder in time")
            time.sleep(0.5)
        errors: list[float] = []
        top1_same = 0
        latency_ms: list[float] = []
        with httpx.Client(
            base_url=f"http://127.0.0.1:{port}", timeout=600, trust_env=False
        ) as client:
            for row in rows:
                body, keys = request_for(row, paths.production)
                begin = time.perf_counter()
                response = client.post("/v1/basal", json=body)
                latency_ms.append((time.perf_counter() - begin) * 1e3)
                response.raise_for_status()
                answer: dict[str, Any] = response.json()["answers"]["decision"]
                served = np.asarray([answer["probabilities"][key] for key in keys])
                i = index[row["sample_id"]]
                option_logits = logits[offsets[i] : offsets[i + 1]].astype(np.float64)
                temperature = calibration.temperature(row["decision_type"], len(keys))
                expected = softmax(option_logits / temperature)
                errors.append(float(np.abs(served - expected).max()))
                top1_same += int(np.argmax(served) == np.argmax(expected))
    finally:
        process.terminate()
        process.wait(timeout=60)
    result = {
        **provenance,
        "gate": "B2",
        "engine_row": "E0v+compile+ple-offload via python -m basal_opt.serve",
        "launcher_command": portable(" ".join(command)),
        "samples": len(rows),
        "reference": str(RECORDED),
        "max_probability_error": max(errors),
        "top1_agreement": top1_same / len(rows),
        "sequential_request_ms_unsynchronized": {
            "first_request_including_compile": latency_ms[0],
            "median_after_first": float(np.median(latency_ms[1:])),
        },
        "note": "smoke check only; Rule 1 timing for this row is in the B2 timing artifacts",
    }
    save_json(Path("artifacts/b2/serve_smoke.json"), result)
    print(json.dumps({k: result[k] for k in ("max_probability_error", "top1_agreement")}))
    if max(errors) > 1e-4 or top1_same != len(rows):
        raise SystemExit("served probabilities differ from the recorded row")


if __name__ == "__main__":
    main()
