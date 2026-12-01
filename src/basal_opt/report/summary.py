"""Gate B5: one cross-platform summary built only from committed B0-B4 evidence.

Nothing here measures anything. Every number is read from a committed artifact under
`artifacts/b0`-`artifacts/b4`; every input is listed with its SHA-256 and recorded commit. A value
with no measurement is `None` and is printed as "not measured". Server and Jetson timings are
different methods (HTTP end to end vs one direct runtime call) and are labelled, never divided.
"""

from __future__ import annotations

import hashlib
import json
import statistics
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

TIMING_METHODS = {
    "http_tcp_nodelay": "HTTP end to end, TCP_NODELAY listener, server-side synchronized",
    "http_harness_listener": "HTTP end to end, B0 harness listener, server-side synchronized",
    "direct_runtime_call": "one synchronized runtime call per request (no HTTP)",
}
VLLM_MEMORY = "vLLM memory from the C = 32 run with a 2 GiB KV pool (B2 definition)"
MEMORY_DEFINITIONS = {
    "gpu_peak_allocation": (
        "peak PyTorch GPU allocation; eager rows during the timed run, vLLM rows in the B2 "
        "memory run (C = 32, 2 GiB KV pool; vLLM otherwise reserves 90% of the GPU)"
    ),
    "unified_footprint": (
        "unified-memory model footprint: idle MemAvailable minus the run's minimum, "
        "benchmark images excluded"
    ),
}
QUALITY_KEYS = ("accuracy", "ece_uniform", "ece_adaptive", "brier", "nll")


@dataclass(frozen=True)
class Config:
    """One summary configuration and where each of its numbers comes from."""

    id: str
    label: str
    platform: str
    power_mode: str | None
    engine: str
    precision: str
    timing_method: str
    axis: str  # "concurrency" (server) or "batch" (Jetson)
    timing: dict[int, tuple[str, ...]]  # concurrency/batch -> runs (median when several)
    memory: dict[int | None, tuple[str, ...]]  # None: one value for the configuration
    memory_definition: str
    quality: str | None  # B3-style scoring artifact (stock and refit)
    stock_only_quality: str | None = None  # B2 eval artifact when no B3 scoring exists
    notes: tuple[str, ...] = field(default_factory=tuple)


def _b2(name: str) -> str:
    return f"artifacts/b2/{name}"


def _repeats(stem: str) -> tuple[str, ...]:
    return tuple(_b2(f"{stem}{suffix}_timing.json") for suffix in ("", "_repeat1", "_repeat2"))


CONFIGS: tuple[Config, ...] = (
    Config(
        id="e0",
        label="E0 eager BF16 (B0 baseline)",
        platform="rtx3090_server",
        power_mode=None,
        engine="basal eager (PyTorch)",
        precision="BF16",
        timing_method="http_tcp_nodelay",
        axis="concurrency",
        timing={c: _repeats("baseline_ipproto_tcp") for c in (1, 8, 32)},
        memory={None: _repeats("baseline_ipproto_tcp")},
        memory_definition="gpu_peak_allocation",
        quality="artifacts/b3/e0_val_eval.json",
    ),
    Config(
        id="e0d",
        label="Default server: E0v+compile+ple-offload (ADR-0005)",
        platform="rtx3090_server",
        power_mode=None,
        engine="basal eager (PyTorch), compiled vision stage",
        precision="BF16, per-layer table in host memory",
        timing_method="http_tcp_nodelay",
        axis="concurrency",
        timing={c: _repeats("e0v_compile_ple-offload_ipproto_tcp") for c in (1, 8, 32)},
        memory={None: _repeats("e0v_compile_ple-offload_ipproto_tcp")},
        memory_definition="gpu_peak_allocation",
        quality="artifacts/b3/e0d_val_eval.json",
    ),
    Config(
        id="e1",
        label="E1 vLLM BF16",
        platform="rtx3090_server",
        power_mode=None,
        engine="vLLM",
        precision="BF16",
        timing_method="http_tcp_nodelay",
        axis="concurrency",
        timing={c: (_b2(f"e1_timing_cold_c{c}_ipproto_tcp.json"),) for c in (1, 8, 32)},
        memory={None: (_b2("e1_timing_cold_c32_memory.json"),)},
        memory_definition="gpu_peak_allocation",
        quality="artifacts/b3/e1_val_eval.json",
        notes=(VLLM_MEMORY,),
    ),
    Config(
        id="e2",
        label="E2 vLLM W4A16 (GPTQ)",
        platform="rtx3090_server",
        power_mode=None,
        engine="vLLM",
        precision="W4A16",
        timing_method="http_tcp_nodelay",
        axis="concurrency",
        timing={c: (_b2(f"e2_timing_cold_c{c}_ipproto_tcp.json"),) for c in (1, 8, 32)},
        memory={None: (_b2("e2_timing_cold_c32_memory.json"),)},
        memory_definition="gpu_peak_allocation",
        quality="artifacts/b3/e2_val_eval.json",
        notes=(VLLM_MEMORY,),
    ),
    Config(
        id="e2-ple-offload",
        label="E2 W4A16, per-layer table in host memory",
        platform="rtx3090_server",
        power_mode=None,
        engine="vLLM",
        precision="W4A16, per-layer table in host memory",
        timing_method="http_tcp_nodelay",
        axis="concurrency",
        timing={c: (_b2(f"e2-ple-offload_timing_cold_c{c}_ipproto_tcp.json"),) for c in (1, 8, 32)},
        memory={None: (_b2("e2-ple-offload_timing_cold_c32_memory.json"),)},
        memory_definition="gpu_peak_allocation",
        quality=None,
        stock_only_quality=_b2("e2-ple-offload_eval.json"),
        notes=(
            VLLM_MEMORY,
            "no B3 scoring: stock quality from its B2 evaluation; refit not measured",
        ),
    ),
    Config(
        id="e2-ple-int8",
        label="E2 W4A16, INT8 per-layer table",
        platform="rtx3090_server",
        power_mode=None,
        engine="vLLM",
        precision="W4A16, INT8 per-layer table",
        timing_method="http_harness_listener",
        axis="concurrency",
        timing={c: (_b2(f"e2-ple-int8_timing_cold_c{c}.json"),) for c in (1, 8, 32)},
        memory={
            None: tuple(
                _b2(f"e2-ple-int8_timing_cold_c32_memory{s}.json")
                for s in ("", "_repeat1", "_repeat2")
            )
        },
        memory_definition="gpu_peak_allocation",
        quality="artifacts/b3/e2-ple-int8_val_eval.json",
        notes=(VLLM_MEMORY, "no TCP_NODELAY run exists: timed with the harness listener"),
    ),
    Config(
        id="jetson",
        label="Jetson W4A16, TensorRT-Edge-LLM 0.10.0",
        platform="jetson_edge_verified",
        power_mode="40W",
        engine="TensorRT-Edge-LLM 0.10.0 + 4 patches",
        precision="W4A16 (FP16 activations)",
        timing_method="direct_runtime_call",
        axis="batch",
        timing={b: (f"artifacts/b4/jetson_int4_latency_b{b}_device_copy.json",) for b in (1, 4)},
        memory={b: ("artifacts/b4/jetson_memory.json",) for b in (1, 4)},
        memory_definition="unified_footprint",
        quality="artifacts/b4/jetson_int4_val_eval.json",
        notes=(
            "runtime default image path (device copy); the copy-free path ties",
            "quality scored from board logits at B = 1; B = 4 matches B = 1 on cal_fit "
            "(0 of 500 flips)",
        ),
    ),
)


class Sources:
    """Reads committed artifacts once and remembers each one's SHA-256 and commit."""

    def __init__(self, root: Path) -> None:
        self.root = root
        self.read: dict[str, dict[str, Any]] = {}
        self.records: dict[str, dict[str, Any]] = {}

    def load(self, rel: str) -> dict[str, Any]:
        if rel not in self.read:
            path = self.root / rel
            data = path.read_bytes()
            record: dict[str, Any] = json.loads(data)
            self.read[rel] = record
            self.records[rel] = {
                "sha256": hashlib.sha256(data).hexdigest(),
                "git_commit": record.get("git_commit"),
                "platform": record.get("platform"),
            }
        return self.read[rel]


def _median(values: Sequence[float]) -> float:
    return float(statistics.median(values))


def _server_case(record: dict[str, Any], concurrency: int) -> dict[str, Any]:
    cases = record.get("http_eager") or record.get("cases") or []
    matches = [c for c in cases if c["concurrency"] == concurrency and c["batch_size"] == 1]
    if len(matches) != 1:
        raise ValueError(f"expected one case at C = {concurrency}, found {len(matches)}")
    case: dict[str, Any] = matches[0]
    return case


def _timing(sources: Sources, config: Config, point: int) -> dict[str, Any]:
    runs: list[dict[str, float]] = []
    for rel in config.timing[point]:
        record = sources.load(rel)
        if record["platform"] != config.platform:
            raise ValueError(f"{rel} is {record['platform']}, not {config.platform}")
        if config.axis == "concurrency":
            case = _server_case(record, point)
            runs.append(
                {
                    "p50_ms": case["p50_ms"],
                    "p95_ms": case["p95_ms"],
                    "p99_ms": case["p99_ms"],
                    "decisions_per_second": case["decisions_per_second"],
                    "timed_requests": case["timed_requests"],
                    "warmup_requests": case["warmup_requests"],
                }
            )
        else:
            if record["batch_size"] != point or record["power"]["nvpmodel"] != config.power_mode:
                raise ValueError(f"{rel} is not B = {point} at {config.power_mode}")
            latency = record["latency_ms_per_request"]
            runs.append(
                {
                    "p50_ms": latency["p50"],
                    "p95_ms": latency["p95"],
                    "p99_ms": latency["p99"],
                    "decisions_per_second": record["decisions_per_second"],
                    "timed_requests": record["timed_requests"],
                    "warmup_requests": record["warmup_requests"],
                }
            )
    stats = {k: _median([r[k] for r in runs]) for k in runs[0]}
    stats["timed_requests"] = int(min(r["timed_requests"] for r in runs))
    stats["warmup_requests"] = int(min(r["warmup_requests"] for r in runs))
    return {"runs": len(runs), "sources": list(config.timing[point]), **stats}


def _memory_gb(sources: Sources, config: Config, point: int) -> dict[str, Any]:
    key = point if point in config.memory else None
    rels = config.memory[key]
    values: list[float] = []
    for rel in rels:
        record = sources.load(rel)
        if config.memory_definition == "gpu_peak_allocation":
            cases = record.get("http_eager") or record.get("cases") or []
            values.append(max(int(c["torch_peak_allocated_bytes"]) for c in cases) / 1e9)
        else:
            run = [
                r
                for r in record["runs"]
                if r["batch_size"] == point and r["image_path"] == "device_copy"
            ]
            if len(run) != 1:
                raise ValueError(f"{rel}: expected one device-copy run at B = {point}")
            values.append(float(run[0]["meminfo"]["peak_used_without_images_gb"]))
    return {
        "gb": _median(values),
        "definition": config.memory_definition,
        "runs": len(values),
        "sources": list(rels),
    }


def _scheme(quality: dict[str, Any]) -> dict[str, Any]:
    overall = quality["overall"]
    triage = overall["triage"]["0.05"]
    return {
        **{k: overall[k] for k in QUALITY_KEYS},
        "accepted_at_5pct": triage["accepted"],
        "error_at_5pct": triage["empirical_error"],
    }


def _quality(sources: Sources, config: Config) -> dict[str, Any]:
    if config.quality is not None:
        record = sources.load(config.quality)
        if record["split"] != "val_eval" or record["samples"] != 800:
            raise ValueError(f"{config.quality} is not the 800-decision val_eval scoring")
        schemes = record["schemes"]
        scores_platform = record.get("scores_platform", record["platform"])
        if scores_platform != config.platform:
            raise ValueError(f"{config.quality} scores come from {scores_platform}")
        return {
            "source": config.quality,
            "decisions": 800,
            "stock": _scheme(schemes["stock"]["quality"]),
            "refit": _scheme(schemes["refit"]["quality"]),
            "top1_ci95_vs_e0_pp": [
                100 * v for v in schemes["stock"]["vs_e0"]["paired_bootstrap_95_ci"]["accuracy"]
            ]
            if "vs_e0" in schemes["stock"]
            else None,
        }
    assert config.stock_only_quality is not None
    record = sources.load(config.stock_only_quality)
    return {
        "source": config.stock_only_quality,
        "decisions": 800,
        "stock": _scheme(record["val_eval"]),
        "refit": None,
        "top1_ci95_vs_e0_pp": None,
    }


def build(root: Path) -> tuple[dict[str, Any], Sources]:
    """The summary record (without run provenance) and the sources it read."""
    sources = Sources(root)
    configurations = []
    for config in CONFIGS:
        points = sorted(config.timing)
        configurations.append(
            {
                "id": config.id,
                "label": config.label,
                "platform": config.platform,
                "power_mode": config.power_mode,
                "engine": config.engine,
                "precision": config.precision,
                "timing_method": config.timing_method,
                "axis": config.axis,
                "points": [
                    {
                        config.axis: point,
                        "timing": _timing(sources, config, point),
                        "memory": _memory_gb(sources, config, point),
                    }
                    for point in points
                ],
                "quality": _quality(sources, config),
                "notes": list(config.notes),
            }
        )
    summary = {
        "schema_version": "1.0",
        "gate": "B5",
        "platform": "aggregate",
        "source_platforms": sorted({c.platform for c in CONFIGS}),
        "timing_methods": TIMING_METHODS,
        "memory_definitions": MEMORY_DEFINITIONS,
        "quality_split": "val_eval (800 decisions); stock = upstream CALIBRATION.json, "
        "refit = per-row CALIBRATION fitted on cal_fit only",
        "configurations": configurations,
    }
    return summary, sources
