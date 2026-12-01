"""Run the pinned Basal B0 reference on the physical RTX 3090."""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import math
import os
import random
import socket
import struct
import subprocess
import sys
import threading
import time
from collections.abc import AsyncIterator, Callable, Iterable, Iterator, Sequence
from contextlib import asynccontextmanager, contextmanager
from dataclasses import asdict, dataclass, replace
from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError, distribution, version
from pathlib import Path
from typing import Any
from unittest.mock import patch

import httpx
import numpy as np
import torch
import uvicorn
from basal import server
from basal.prompt import media_messages
from basal.readout import CodeReadout
from build_dataset import sha256
from run_pilot import request_for

from basal_opt.common.platform import require_platform_architecture
from basal_opt.common.provenance import command_line
from basal_opt.eval.calibration import StockCalibration
from basal_opt.eval.metrics import Decision, Metric, Quality, bootstrap, quality, stratified_quality
from basal_opt.runners.base import DecisionOutput, DecisionRunner
from basal_opt.runners.base import DecisionSample as Sample
from basal_opt.runners.image_prep import IMAGE_PREP, image_prep
from basal_opt.runners.vision_attention import VISION_ATTENTION, vision_attention
from basal_opt.runners.vision_compile import VISION_COMPILE, vision_compile

MODEL = "Remek/basal-omni-1.0-mini"
REVISION = "7aa563b413674ddf2418ff85395aff74a12128d3"
WEIGHTS_SHA = "dd79e50cad8858c1593efab8b301a538059d68e3b70dd8768ade2f790ae6ac9b"
CHECKSUMS_SHA = "8120abfe2624d9399dfed691ea556ed94fba6ece4f19f4d2122a433e6d94bc61"
UPSTREAM = "50ce7997520b336e214d6f916aa3e0e4ed83cdc7"
LOCK = Path("benchmarks/frozen/basal-mm-v1.lock.json")
ARTIFACTS = Path("artifacts/b0")
BUILD = Path("build/b0")


@dataclass(frozen=True)
class BenchmarkPaths:
    production: Path
    pilot: Path
    lock: Path
    artifacts: Path
    build: Path


def benchmark_paths(base: Path, dataset: str) -> BenchmarkPaths:
    if dataset == "v1":
        return BenchmarkPaths(base, base, LOCK, ARTIFACTS, BUILD)
    return BenchmarkPaths(
        base / "v2",
        base / "followup",
        LOCK.with_name("basal-mm-v2.lock.json"),
        ARTIFACTS / "v2",
        BUILD / "v2",
    )


@dataclass
class Capture:
    logits: list[tuple[float, ...]]
    option_ids: list[tuple[int, ...]]
    input_digests: list[str]


@contextmanager
def capture(srv: Any, *, fingerprint: bool = False) -> Iterator[Capture]:
    result = Capture([], [], [])
    original_logits = CodeReadout.logits
    original_media = srv.backend.run_media
    processor = type(srv.backend.proc)
    original_processor = processor.__call__

    def logits(readout: Any, hidden: Any, rows: Any) -> Any:
        scores = original_logits(readout, hidden, rows)
        if scores.ndim != 1:
            raise RuntimeError("expected one eager readout")
        result.logits.append(tuple(scores.detach().cpu().tolist()))
        return scores

    def media(messages: Any, ids: Sequence[Sequence[int]], *args: Any) -> Any:
        result.option_ids.extend(tuple(row) for row in ids)
        return original_media(messages, ids, *args)

    def process(proc: Any, *args: Any, **kwargs: Any) -> Any:
        encoding = original_processor(proc, *args, **kwargs)
        if fingerprint:
            digest = hashlib.sha256()
            for key, value in sorted(encoding.items()):
                if torch.is_tensor(value):
                    digest.update(repr((key, str(value.dtype), tuple(value.shape))).encode())
                    host = value.detach().cpu().contiguous()  # fused prep returns CUDA BF16
                    if host.dtype == torch.bfloat16:  # NumPy has no BF16; hash the raw bits
                        host = host.view(torch.int16)
                    digest.update(host.numpy().tobytes())
            result.input_digests.append(digest.hexdigest())
        return encoding

    with (
        patch.object(CodeReadout, "logits", logits),
        patch.object(srv.backend, "run_media", media),
        patch.object(processor, "__call__", process),
    ):
        yield result


def prepare(srv: Any, body: dict[str, object]) -> tuple[Any, Any, Any, Any, int]:
    """Resolve the pinned prompt, option IDs and decoded media."""
    (question,) = server.to_items(
        body["state"], body["questions"], srv.max_options, force_lang="en"
    )
    (branch,) = srv.branches_of([question])
    (perm,) = branch[2]
    if list(perm) != list(range(len(question["options"]))):
        raise RuntimeError("the reference requires canonical option order")
    media = srv.media_of(body, None)
    instruction, options = question["branches"][0]
    messages = media_messages(
        question["state"],
        instruction,
        options,
        media["kinds"],
        "en",
        srv.fmt,
        srv.tok,
    )
    return messages, branch[4], media, question["type"], len(options)


def direct(srv: Any, body: dict[str, object]) -> Sequence[float]:
    """Run one prepared media prompt through the pinned eager backend."""
    messages, ids, media, kind, count = prepare(srv, body)
    limit = getattr(srv, "context", None)
    ((probs, _, _),) = srv.backend.run_media(
        [messages],
        ids,
        media["images"],
        media["audio"],
        media["max_soft_tokens"],
        limit[0] if limit else None,
    )
    calibrated = server.temper(
        torch.tensor(probs),
        server.temperature(srv.cal, kind, count),
    )
    return tuple(float(x) for x in calibrated.tolist())


class BasalDirectRunner:
    def __init__(self, srv: Any, data: Path) -> None:
        self.srv = srv
        self.data = data

    def run(self, samples: Iterable[Sample]) -> Iterator[DecisionOutput]:
        for sample in samples:
            body, _ = request_for(sample, self.data)
            with capture(self.srv) as output:
                probabilities = direct(self.srv, body)
            (logits,) = output.logits
            (ids,) = output.option_ids
            yield DecisionOutput(sample["sample_id"], logits, ids, tuple(probabilities))


def read_split(root: Path, name: str, lock: dict[str, Any]) -> list[Sample]:
    records = root / f"{name}.jsonl"
    if sha256(records) != lock["records_sha256"]:
        raise ValueError(f"{name} record checksum mismatch")
    rows: list[Sample] = [json.loads(line) for line in records.read_text().splitlines()]
    if len(rows) != lock["count"]:
        raise ValueError(f"{name} count mismatch")
    for row in rows:
        if row["split"] != name or lock["images"].get(row["image_relpath"]) != row["image_sha256"]:
            raise ValueError(f"split/image manifest mismatch for {row['sample_id']}")
    return rows


LISTENERS = ("harness", "ipproto_tcp")


def listener_socket(kind: str = "ipproto_tcp") -> socket.socket:
    """The local server's listening socket.

    `harness` is the B0 listener, `socket.socket()` with protocol number 0. asyncio sets
    `TCP_NODELAY` only on sockets whose protocol is `IPPROTO_TCP`, so connections accepted from it
    keep Nagle's algorithm (a ~40 ms delayed-ACK stall per response); every B0-B2 recorded HTTP
    row used it, and those scripts pass it explicitly. `ipproto_tcp` gets `TCP_NODELAY` on
    accepted connections, as a server binding its own host and port does. It is the default
    from B3 on (owner decision, 2026-12-01).
    """
    if kind == "harness":
        return socket.socket()
    if kind == "ipproto_tcp":
        return socket.socket(socket.AF_INET, socket.SOCK_STREAM, socket.IPPROTO_TCP)
    raise ValueError(f"unknown listener {kind!r}")


@asynccontextmanager
async def localhost(
    srv: Any, flags: Any, timeout: float = 120, listener: str = "ipproto_tcp"
) -> AsyncIterator[Any]:
    config = uvicorn.Config(
        server.served_app(srv, flags),
        host="127.0.0.1",
        port=0,
        log_level="warning",
        http="httptools",
    )
    httpd = uvicorn.Server(config)
    with listener_socket(listener) as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
        task = asyncio.create_task(httpd.serve(sockets=[sock]))
        try:
            while not httpd.started:
                if task.done():
                    task.result()
                    raise RuntimeError("baseline HTTP server stopped at startup")
                await asyncio.sleep(0.01)
            async with httpx.AsyncClient(
                base_url=f"http://127.0.0.1:{port}",
                timeout=timeout,
                trust_env=False,
            ) as client:
                yield client
        finally:
            httpd.should_exit = True
            await task


async def served(client: Any, body: dict[str, object]) -> dict[str, Any]:
    response = await client.post("/v1/basal", json=body)
    response.raise_for_status()
    data = response.json()
    if data["usage"]["branches"] != 1:
        raise RuntimeError("expected one branch per media request")
    return {**data["answers"]["decision"]}


def quality_values(result: Quality) -> dict[str, Metric]:
    scalar: dict[str, Metric] = {
        "accuracy": result.accuracy,
        "macro_f1": result.macro_f1,
        "ece_uniform": result.ece_uniform,
        "ece_adaptive": result.ece_adaptive,
        "brier": result.brier,
        "top_confidence_brier": result.top_confidence_brier,
        "nll": result.nll,
        "aurc": result.aurc,
    }
    for alpha, triage in result.triage.items():
        scalar.update(
            {
                f"triage/{alpha}/{key}": value
                for key, value in asdict(triage).items()
                if key != "accepted"
            }
        )
    return scalar


def save_json(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


async def evaluate(
    srv: Any,
    client: Any,
    paths: BenchmarkPaths,
    model: Path,
    provenance: dict[str, Any],
    splits: Any,
    name: str = "baseline",
) -> None:
    """Write `<name>_eval.json` and the golden logit archives (`bf16_*` for the baseline)."""
    archive = "bf16" if name == "baseline" else name
    cal = StockCalibration.load(model / "CALIBRATION.json")
    parity = {"samples": 0, "max_abs_centered_logit_error": 0.0, "max_probability_error": 0.0}
    for row in splits["pilot"][:20]:
        body, keys = request_for(row, paths.pilot)
        with capture(srv, fingerprint=True) as direct_output:
            probabilities = direct(srv, body)
        with capture(srv, fingerprint=True) as served_output:
            answer = await served(client, body)
        if (
            direct_output.input_digests != served_output.input_digests
            or direct_output.option_ids != served_output.option_ids
            or len(direct_output.input_digests) != 1
            or len(direct_output.option_ids) != 1
        ):
            raise RuntimeError(f"direct/served inputs or option IDs differ on {row['sample_id']}")
        delta = np.asarray(direct_output.logits[0]) - np.asarray(served_output.logits[0])
        centered_error = float(np.abs(delta - delta.mean()).max())
        probability_error = float(
            np.abs(np.asarray(probabilities) - [answer["probabilities"][key] for key in keys]).max()
        )
        parity["samples"] += 1
        parity["max_abs_centered_logit_error"] = max(
            parity["max_abs_centered_logit_error"],
            centered_error,
        )
        parity["max_probability_error"] = max(parity["max_probability_error"], probability_error)
        if centered_error > 1e-2 or probability_error > 1e-5:
            raise RuntimeError(f"direct/served logit parity failed on {row['sample_id']}")
    print(f"Direct vs HTTP parity: {parity}", flush=True)

    runner: DecisionRunner = BasalDirectRunner(srv, paths.production)
    archives: dict[str, Any] = {}
    paths.build.mkdir(parents=True, exist_ok=True)
    for split in ("cal_fit", "val_eval"):
        rows = splits[split]
        decisions, option_ids = [], []
        for index, (row, output) in enumerate(zip(rows, runner.run(rows), strict=True)):
            if output.sample_id != row["sample_id"]:
                raise RuntimeError("direct reference output order differs from the input split")
            kind, options = row["decision_type"], tuple(row["options"])
            decisions.append(
                Decision(
                    kind,
                    options,
                    row["ground_truth_index"],
                    output.option_logits,
                    cal.temperature(kind, len(options)),
                )
            )
            option_ids.append(output.option_token_ids)
            if (index + 1) % 100 == 0:
                print(f"{split}: {index + 1}/{len(rows)}", flush=True)
        counts = np.asarray([len(row.options) for row in decisions], dtype=np.int32)
        path = paths.build / f"{archive}_{split}_logits.npz"
        temporary = path.with_suffix(".tmp.npz")
        np.savez_compressed(
            temporary,
            sample_ids=[row["sample_id"] for row in rows],
            offsets=np.r_[0, np.cumsum(counts)],
            option_logits=np.asarray(
                [logit for row in decisions for logit in row.logits], dtype=np.float32
            ),
            option_token_ids=np.asarray(
                [token for ids in option_ids for token in ids], dtype=np.int32
            ),
        )
        temporary.replace(path)
        archives[split] = {"path": str(path), "sha256": sha256(path), "samples": len(rows)}
    thresholds = cal.triage_thresholds({row.decision_type for row in decisions})
    strata = stratified_quality(decisions, thresholds)
    confidence_intervals = bootstrap(
        decisions, lambda rows: quality_values(quality(rows, thresholds))
    )
    overall = strata["overall"]
    errors = len(decisions) - round(overall.accuracy * len(decisions))
    informative = 0.70 <= overall.accuracy <= 0.93 and errors >= 50
    save_json(
        paths.artifacts / f"{name}_eval.json",
        {
            **provenance,
            "concurrency": 1,
            "batch_size": 1,
            "direct_http_parity": parity,
            "golden_logits": archives,
            "val_eval": {key: asdict(value) for key, value in strata.items()},
            "overall_bootstrap_95_ci": confidence_intervals,
            "val_eval_errors": errors,
            "informativeness_status": "passed" if informative else "missed",
        },
    )
    print(
        f"val_eval Top-1 {overall.accuracy:.2%}, {errors} errors; informative={informative}",
        flush=True,
    )


def process_vram(pids: set[int]) -> int:
    output = subprocess.check_output(
        [
            "nvidia-smi",
            "--query-compute-apps=pid,used_gpu_memory",
            "--format=csv,noheader,nounits",
        ],
        text=True,
    )
    memory = {}
    for row in output.splitlines():
        pid, used = map(str.strip, row.split(","))
        if int(pid) in pids:
            memory[int(pid)] = int(used)
    if pids != memory.keys():
        raise RuntimeError(f"nvidia-smi could not see benchmark CUDA PIDs {pids - memory.keys()}")
    return sum(memory.values())


@contextmanager
def peak_vram(pids: set[int] | None = None) -> Iterator[list[int]]:
    monitored = {os.getpid()} if pids is None else pids
    peak = [process_vram(monitored)]
    stop = threading.Event()
    errors: list[Exception] = []

    def sample() -> None:
        while not stop.wait(0.1):
            try:
                peak[0] = max(peak[0], process_vram(monitored))
            except Exception as error:
                errors.append(error)
                return

    worker = threading.Thread(target=sample, daemon=True)
    worker.start()
    try:
        yield peak
    finally:
        stop.set()
        worker.join()
        peak[0] = max(peak[0], process_vram(monitored))
        if errors:
            raise RuntimeError("NVML process-memory sampling failed") from errors[0]


async def http_timing(
    srv: Any,
    client: Any,
    paths: BenchmarkPaths,
    rows: list[Sample],
    provenance: dict[str, Any],
    name: str = "baseline",
) -> None:
    original = srv.backend.run_media

    def synchronized(*args: Any, **kwargs: Any) -> Any:
        torch.cuda.synchronize()
        result = original(*args, **kwargs)
        torch.cuda.synchronize()
        return result

    def reset() -> set[int]:
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        return {os.getpid()}

    with patch.object(srv.backend, "run_media", synchronized):
        result = await measure_http(
            client, paths.production, rows, reset, torch.cuda.max_memory_allocated
        )
    cases = result.pop("cases")
    save_json(
        paths.artifacts / f"{name}_timing.json",
        {
            **provenance,
            **result,
            "http_eager": cases,
        },
    )


async def measure_http(
    client: Any,
    root: Path,
    rows: list[Sample],
    reset_memory: Callable[[], set[int]],
    peak_allocated: Callable[[], int],
    concurrencies: Sequence[int] = (1, 8, 32),
) -> dict[str, Any]:
    sequence = list(rows)
    random.Random(42).shuffle(sequence)
    warmups, runs = 32, 224  # divisible by every tested concurrency
    bodies = [request_for(row, root)[0] for row in sequence[: warmups + runs]]
    results = []
    for concurrency in concurrencies:

        async def one(body: dict[str, object]) -> float:
            start = time.perf_counter()
            await served(client, body)
            return (time.perf_counter() - start) * 1000

        async def phase(selected: list[dict[str, object]]) -> list[float]:
            work = iter(selected)

            async def lane() -> list[float]:
                return [await one(body) for body in work]

            lanes = await asyncio.gather(*(lane() for _ in range(concurrency)))
            return [latency for batch in lanes for latency in batch]

        await phase(bodies[:warmups])
        pids = reset_memory()
        with peak_vram(pids) as peak:
            start = time.perf_counter()
            latency = await phase(bodies[warmups:])
            elapsed = time.perf_counter() - start
        percentiles = np.percentile(latency, [50, 95, 99])
        row = {
            "concurrency": concurrency,
            "batch_size": 1,
            "warmup_requests": warmups,
            "timed_requests": len(latency),
            **{
                key: float(value) for key, value in zip(("p50_ms", "p95_ms", "p99_ms"), percentiles)
            },
            "decisions_per_second": len(latency) / elapsed,
            "torch_peak_allocated_bytes": peak_allocated(),
            "nvml_sampled_peak_process_mib": peak[0],
        }
        results.append(row)
        print(row, flush=True)
    return {
        "cases": results,
        "nvml_poll_interval_s": 0.1,
        "request_sequence_seed": 42,
        "warmup_sample_ids": [row["sample_id"] for row in sequence[:warmups]],
        "timed_sample_ids": [row["sample_id"] for row in sequence[warmups : warmups + runs]],
    }


def package(name: str) -> str | None:
    try:
        return version(name)
    except PackageNotFoundError:
        return None


def header(model: Path, lockfile: Path = LOCK) -> dict[str, Any]:
    require_platform_architecture("rtx3090_server")
    if torch.cuda.device_count() != 1:
        raise RuntimeError("expose exactly one RTX 3090 for this benchmark")
    gpu = torch.cuda.get_device_properties(0)
    if gpu.name != "NVIDIA GeForce RTX 3090" or (gpu.major, gpu.minor) != (8, 6):
        raise RuntimeError(f"unexpected benchmarking GPU {gpu}")
    fields = subprocess.check_output(
        [
            "nvidia-smi",
            "--query-gpu=uuid,memory.total,driver_version,power.limit",
            "--format=csv,noheader,nounits",
        ],
        text=True,
    ).splitlines()
    _, total, driver, watts = next(
        tuple(map(str.strip, line.split(","))) for line in fields if str(gpu.uuid) in line
    )
    if int(total) != 24576:
        raise RuntimeError("expected the RTX 3090 24 GiB SKU")
    origin = json.loads(distribution("basal").read_text("direct_url.json") or "{}")
    if package("basal") != "2.8.1" or origin.get("vcs_info", {}).get("commit_id") != UPSTREAM:
        raise RuntimeError("installed Basal does not match ADR 0001")
    manifest = model / "SHA256SUMS"
    if sha256(manifest) != CHECKSUMS_SHA:
        raise RuntimeError("snapshot checksum manifest does not match ADR 0001")
    for line in manifest.read_text().splitlines():
        expected, name = line.split(maxsplit=1)
        if not name.startswith("prepared/") and sha256(model / name) != expected:
            raise RuntimeError(f"snapshot checksum mismatch for {name}")
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    return {
        "schema_version": "1.0",
        "gate": "B0",
        "platform": "rtx3090_server",
        "git_commit": commit,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "hardware": {
            "gpu_name": gpu.name,
            "compute_capability": "8.6",
            "vram_total_mb": int(total),
            "driver_version": driver,
            "cuda_version": torch.version.cuda,
            "power_mode": None,
            "gpu_power_limit_w": float(watts),
        },
        "software": {
            "python": sys.version.split()[0],
            "torch": torch.__version__,
            "transformers": package("transformers"),
            "vllm": package("vllm"),
            "tensorrt": package("tensorrt"),
            "basal_version": package("basal"),
            "basal_commit": UPSTREAM,
        },
        "model": {
            "repo_id": MODEL,
            "revision": REVISION,
            "license": "Apache-2.0",
            "dtype": "bfloat16",
            "weights_sha256": WEIGHTS_SHA,
        },
        "dataset": {
            "name": json.loads(lockfile.read_text())["dataset"],
            "lockfile_sha256": sha256(lockfile),
        },
        "command": command_line(),
    }


def write_inventory(model: Path, provenance: dict[str, Any], artifacts: Path) -> None:
    weights = model / "model.safetensors"
    with weights.open("rb") as stream:
        (header_size,) = struct.unpack("<Q", stream.read(8))
        tensors = json.loads(stream.read(header_size))
    groups: dict[str, dict[str, int]] = {}
    for key, tensor in tensors.items():
        if key == "__metadata__":
            continue
        parts = key.split(".")
        group = ".".join(parts[: 3 if parts[1] == "language_model" else 2])
        count = math.prod(tensor["shape"])
        begin, end = tensor["data_offsets"]
        if tensor["dtype"] != "BF16" or end - begin != 2 * count:
            raise RuntimeError(f"unexpected stored tensor dtype or size for {key}")
        row = groups.setdefault(group, {"tensors": 0, "stored_elements": 0, "stored_bytes": 0})
        row["tensors"] += 1
        row["stored_elements"] += count
        row["stored_bytes"] += end - begin
    totals = {key: sum(row[key] for row in groups.values()) for key in next(iter(groups.values()))}
    if totals["stored_bytes"] + header_size + 8 != weights.stat().st_size:
        raise RuntimeError("tensor sizes do not match the checkpoint file")
    config = json.loads((model / "config.json").read_text())
    processor = json.loads((model / "processor_config.json").read_text())["image_processor"]
    save_json(
        artifacts / "model_inventory.json",
        {
            **provenance,
            "concurrency": None,
            "batch_size": None,
            "tensors_by_component": groups,
            "totals": totals,
            "text_config": config["text_config"],
            "vision_config": config["vision_config"],
            "image_processor": processor,
            "tied_embeddings": config["tie_word_embeddings"],
            "has_separate_lm_head": any(key.endswith("lm_head.weight") for key in tensors),
        },
    )


async def run(args: argparse.Namespace) -> None:
    paths = benchmark_paths(args.data, args.dataset)
    provenance = header(args.model, paths.lock)
    if args.phase == "inventory":
        write_inventory(args.model, provenance, paths.artifacts)
        return
    frozen = json.loads(paths.lock.read_text())
    pilot = json.loads((paths.pilot / "pilot.manifest.json").read_text())
    splits = {
        name: read_split(paths.production, name, lock) for name, lock in frozen["splits"].items()
    }
    splits["pilot"] = read_split(paths.pilot, "pilot", pilot["splits"]["pilot"])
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
            "--host",
            "127.0.0.1",
            "--ple-offload",
            args.ple_offload,
        ]
    )
    name = "baseline"
    if args.vision_attention != "upstream":
        # B2 row E0v (ADR-0002 Decision 1): same harness, B2 output locations.
        if args.dataset != "v2":
            raise ValueError("B2 rows use the frozen v2 benchmark")
        name = "e0v"
        paths = replace(paths, artifacts=Path("artifacts/b2"), build=Path("build/b2"))
        provenance.update(gate="B2", engine_row="E0v")
    if args.image_prep != "processor":
        # B2 work item 3 end to end: E0v with the fused Triton image prep.
        if args.vision_attention != "efficient_bf16":
            raise ValueError("the fused image prep row is measured on top of E0v")
        name = "e0v_prep"
        provenance.update(engine_row="E0v+prep")
    if args.vision_compile != "off":
        # B2 row E0v+compile (ADR-0002 Decision 4): the vision stage under torch.compile.
        if args.vision_attention != "efficient_bf16":
            raise ValueError("the compiled vision row is measured on top of E0v")
        name = f"{name}_compile"
        provenance.update(engine_row=f"{provenance['engine_row']}+compile")
    if args.ple_offload != "off":
        # B2 PLE ablation on eager: upstream `--ple-offload on` keeps the per-layer embedding
        # table in pinned host memory and copies only a forward's rows to the GPU.
        if args.vision_attention != "efficient_bf16":
            raise ValueError("the eager PLE offload row is measured on top of E0v")
        name = f"{name}_ple-offload"
        provenance.update(engine_row=f"{provenance['engine_row']}+ple-offload")
    if args.listener != "harness":
        # B2 diagnostic: the same row with TCP_NODELAY on accepted connections (timing only).
        if args.dataset != "v2" or args.phase != "timing":
            raise ValueError("listener diagnostics time the frozen v2 benchmark only")
        name = f"{name}_{args.listener}"
        paths = replace(paths, artifacts=Path("artifacts/b2"), build=Path("build/b2"))
        provenance.update(gate="B2")
    if args.repeat:
        # B2 variance check: a timing-only repeat in a fresh process, written beside the recorded
        # row. It never replaces the recorded artifact.
        if args.phase != "timing" or provenance.get("gate") != "B2":
            raise ValueError("repeats time an existing B2 row with --phase timing")
        name = f"{name}_repeat{args.repeat}"
    provenance.update(
        repeat=args.repeat,
        vision_attention=args.vision_attention,
        image_prep=args.image_prep,
        vision_compile=args.vision_compile,
        listener=args.listener,
        ple_offload=args.ple_offload,
    )
    srv = server.Server(flags)
    tower = srv.backend.model.model.vision_tower
    with (
        vision_attention(tower, args.vision_attention),
        image_prep(srv.backend.proc, args.image_prep) as active,
        vision_compile(srv.backend.model.model, args.vision_compile) as compiled,
    ):
        async with localhost(srv, flags, listener=args.listener) as client:
            if args.phase in ("eval", "all"):
                await evaluate(srv, client, paths, args.model, provenance, splits, name)
            if args.phase in ("timing", "all"):
                await http_timing(srv, client, paths, splits["val_eval"], provenance, name)
        if args.image_prep != "processor" and not active.calls:
            raise RuntimeError("the fused image prep was never called")
        if args.vision_compile != "off" and not compiled.calls:
            raise RuntimeError("the compiled vision stage was never called")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--data", type=Path, default=Path("benchmarks/data"))
    parser.add_argument("--dataset", choices=("v1", "v2"), default="v1")
    parser.add_argument("--phase", choices=("all", "eval", "timing", "inventory"), default="all")
    parser.add_argument(
        "--vision-attention",
        choices=VISION_ATTENTION,
        default="upstream",
        help="efficient_bf16 runs B2 row E0v and writes to artifacts/b2 and build/b2",
    )
    parser.add_argument(
        "--image-prep",
        choices=IMAGE_PREP,
        default="processor",
        help="triton runs B2 row E0v+prep (needs --vision-attention efficient_bf16)",
    )
    parser.add_argument(
        "--vision-compile",
        choices=VISION_COMPILE,
        default="off",
        help="torch.compile mode for the vision stage: B2 row E0v+compile (needs efficient_bf16)",
    )
    parser.add_argument(
        "--listener",
        choices=LISTENERS,
        default="harness",
        help="ipproto_tcp times a B2 diagnostic row with TCP_NODELAY (writes to artifacts/b2)",
    )
    parser.add_argument(
        "--ple-offload",
        choices=("off", "on"),
        default="off",
        help="on runs the eager server with the per-layer embedding table in host memory (B2)",
    )
    parser.add_argument(
        "--repeat",
        default=0,
        type=int,
        help="N > 0 writes a timing-only repeat of a B2 row as <row>_repeatN (variance check)",
    )
    asyncio.run(run(parser.parse_args()))


if __name__ == "__main__":
    main()
