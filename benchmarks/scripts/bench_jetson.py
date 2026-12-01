"""B4: Rule-1 latency, memory and soak runs on the physical Jetson (TensorRT-Edge-LLM binding).

Each timed unit is one `LLMRuntime.handle_request` call: B decisions (B = 1 or 4), one prefill
each, one generated token, and the log-probabilities of every option code copied back to the
host. The call ends with `cudaStreamSynchronize` on the runtime's stream before returning, so
host wall time around it is synchronized GPU time (Rule 1). Images are decoded once before
timing (PNG decode is not part of a decision); everything after that is inside the timed call:
image upload, vision encoder, prefill, readout.

Decisions are the first `--pool` (default 100) frozen `cal_fit` inputs, in order, cycled. No
labels are read. Their decoded images stay in pinned host memory for the whole run; the record
gives those bytes so the model's own footprint can be separated from them.

`--zero-copy` sets `EDGELLM_ZERO_COPY_IMAGES=1` (runtime patch 0004): the normalize kernel reads
each pre-sized image from the pinned host buffer instead of a device copy. Process CPU time over the
timed loop is recorded as the CPU load of either path.

`--mode latency` runs >= 20 warmup and >= 200 timed requests. `--mode soak` runs for `--seconds`,
back to back, or with `--rate R` paced at R decisions/s: request k starts at t0 + k * B / R (or at
once if the previous one ran late), so the GPU idles between requests (a duty-cycled soak).
Both run `tegrastats --interval 1000` and sample `/proc/meminfo` every 200 ms, with
an idle baseline taken before the engines load. Runs only on the Jetson in 40W mode.
"""

from __future__ import annotations

import argparse
import ctypes
import importlib
import json
import os
import subprocess
import sys
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from run_jetson import (
    EXPORT_RECORD,
    INPUTS_RECORD,
    VOCAB_RECORD,
    board,
    plugin_env,
    power_mode,
    run,
    sha256,
)

from basal_opt.common.platform import require_platform_architecture
from basal_opt.common.provenance import command_line, portable

MEMINFO_KEYS = ("MemTotal", "MemFree", "MemAvailable", "Buffers", "Cached", "NvMapMemUsed")


def meminfo() -> dict[str, int]:
    """Selected /proc/meminfo fields in kB."""
    out = {}
    for line in Path("/proc/meminfo").read_text().splitlines():
        key, value = line.split(":", 1)
        if key in MEMINFO_KEYS:
            out[key] = int(value.split()[0])
    return out


GPU_DEVFREQ = Path("/sys/class/devfreq/17000000.gpu")
GPU_LOAD = Path("/sys/devices/platform/gpu.0/load")  # per mille, 0-1000
OC_EVENTS = Path("/sys/devices/platform/soctherm-oc-event")
HWMON = Path("/sys/class/hwmon")


def oc_counters() -> dict[str, int]:
    """soctherm over-current event counters (each event is a hardware throttle when enabled)."""
    return {
        p.name: int(p.read_text().strip())
        for p in sorted(OC_EVENTS.glob("hwmon/hwmon*/oc*_event_cnt"))
    }


def gpu_state() -> tuple[int, int, int]:
    """(GPU devfreq clock in MHz, GPU load in per mille, total over-current events)."""
    clock = int((GPU_DEVFREQ / "cur_freq").read_text()) // 1_000_000
    load = int(GPU_LOAD.read_text())
    return clock, load, sum(oc_counters().values())


class MemorySampler(threading.Thread):
    """Samples /proc/meminfo and the GPU clock, load and OC counters every `period` seconds.

    tegrastats on JetPack 6.2 prints no GPU clock without root, so the clock comes from devfreq.
    """

    def __init__(self, period: float) -> None:
        super().__init__(daemon=True)
        self.period = period
        self.samples: list[tuple[float, dict[str, int]]] = []
        self.gpu: list[tuple[float, int, int, int]] = []
        self._stop_event = threading.Event()

    def run(self) -> None:
        while not self._stop_event.is_set():
            now = time.monotonic()
            self.samples.append((now, meminfo()))
            self.gpu.append((now, *gpu_state()))
            self._stop_event.wait(self.period)

    def stop(self) -> None:
        self._stop_event.set()
        self.join()


def throttle_state() -> dict[str, Any]:
    """GPU clock limits (the power mode's cap) and the soctherm over-current event counters."""
    return {
        "gpu_max_freq_hz": int((GPU_DEVFREQ / "max_freq").read_text()),
        "gpu_min_freq_hz": int((GPU_DEVFREQ / "min_freq").read_text()),
        "oc_event_counts": oc_counters(),
    }


def fan_state() -> dict[str, int | None]:
    """Fan PWM duty (0-255) and tachometer rpm; rpm 0 at a non-zero duty means no fan turns."""
    names = {h.joinpath("name").read_text().strip(): h for h in HWMON.glob("hwmon*")}

    def read(name: str, field: str) -> int | None:
        path = names[name] / field if name in names else None
        return int(path.read_text()) if path is not None and path.exists() else None

    return {"pwm": read("pwmfan", "pwm1"), "rpm": read("pwm_tach", "rpm")}


def board_state() -> dict[str, Any]:
    """Load and the busiest processes, to show the board was otherwise idle; fan state."""
    top = run(["ps", "-eo", "pid,user,pcpu,pmem,comm", "--sort=-pcpu"]).splitlines()[:8]
    return {
        "loadavg": Path("/proc/loadavg").read_text().split()[:3],
        "top_processes": top,
        "fan": fan_state(),
    }


def percentiles(values: list[float]) -> dict[str, float]:
    array = np.asarray(values)
    return {
        "p50": float(np.percentile(array, 50)),
        "p95": float(np.percentile(array, 95)),
        "p99": float(np.percentile(array, 99)),
        "mean": float(np.mean(array)),
        "min": float(np.min(array)),
        "max": float(np.max(array)),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", required=True, type=Path, help="frozen inputs directory")
    parser.add_argument("--runtime", required=True, type=Path, help="Edge-LLM build directory")
    parser.add_argument("--engines", required=True, type=Path, help="engine root (llm/, visual/)")
    parser.add_argument("--batch-size", type=int, default=1, choices=(1, 4))
    parser.add_argument("--mode", choices=("latency", "soak"), default="latency")
    parser.add_argument("--pool", type=int, default=100, help="decisions cycled (multiple of 4)")
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--runs", type=int, default=200, help="timed requests (latency)")
    parser.add_argument("--seconds", type=float, default=1800.0, help="soak duration")
    parser.add_argument(
        "--rate", type=float, default=None, help="soak pace in decisions/s (default: back to back)"
    )
    parser.add_argument(
        "--zero-copy", action="store_true", help="copy-free image path (patch 0004)"
    )
    parser.add_argument(
        "--profile-window",
        action="store_true",
        help="wrap the timed loop in cuProfilerStart/Stop (nsys --capture-range=cudaProfilerApi)",
    )
    parser.add_argument("--tegrastats", required=True, type=Path, help="tegrastats log to write")
    parser.add_argument("--artifact", required=True, type=Path)
    args = parser.parse_args()
    require_platform_architecture("jetson_edge_verified")
    if args.warmup < 20 or (args.mode == "latency" and args.runs < 200):
        raise SystemExit("Rule 1 needs >= 20 warmup and >= 200 timed requests")
    if args.rate is not None and (args.mode != "soak" or args.rate <= 0):
        raise SystemExit("--rate needs --mode soak and a positive rate")
    mode = power_mode()
    state_before = board_state()
    throttle_before = throttle_state()
    codes = json.loads(VOCAB_RECORD.read_text())["code_token_ids"]
    inputs = json.loads(INPUTS_RECORD.read_text())["splits"]["cal_fit"]
    manifest = args.inputs / "cal_fit.jsonl"
    if sha256(manifest) != inputs["manifest_sha256"]:
        raise RuntimeError("input manifest does not match its committed record")
    records = [json.loads(line) for line in manifest.read_text().splitlines()][: args.pool]
    if len(records) != args.pool or args.pool % 4:
        raise SystemExit("--pool must be a multiple of 4 and at most the split size")
    image_bytes = sum(r["image_height"] * r["image_width"] * 3 for r in records)
    engines = {
        str(p.relative_to(args.engines)): sha256(p)
        for p in sorted(args.engines.rglob("*"))
        if p.is_file() and p.suffix in (".engine", ".json", ".safetensors")
    }
    os.environ["EDGELLM_PLUGIN_PATH"] = plugin_env(args.runtime)["EDGELLM_PLUGIN_PATH"]
    if args.zero_copy:
        os.environ["EDGELLM_ZERO_COPY_IMAGES"] = "1"
    else:
        os.environ.pop("EDGELLM_ZERO_COPY_IMAGES", None)
    sys.path.insert(0, str(args.runtime / "pybind"))
    ellm: Any = importlib.import_module("_edgellm_runtime")

    tegra_log = args.tegrastats
    tegra_log.parent.mkdir(parents=True, exist_ok=True)
    sampler = MemorySampler(0.2)
    idle = meminfo()
    with tegra_log.open("w") as log:
        t_tegra = time.monotonic()
        tegra = subprocess.Popen(
            ["tegrastats", "--interval", "1000"], stdout=log, stderr=subprocess.STDOUT
        )
        sampler.start()
        try:
            t_load = time.monotonic()
            runtime = ellm.LLMRuntime(str(args.engines / "llm"), str(args.engines))
            load_seconds = time.monotonic() - t_load
            loaded = meminfo()

            def make(batch: list[dict[str, Any]]) -> Any:
                request = ellm.LLMGenerationRequest()
                items = []
                for rec in batch:
                    image = ellm.load_image_from_path(str(args.inputs / rec["image"]))
                    image.do_resize = False
                    item = ellm.Request(
                        [
                            ellm.Message(
                                "user",
                                [
                                    ellm.MessageContent("text", rec["text_before_image"]),
                                    ellm.MessageContent("image", ""),
                                    ellm.MessageContent("text", rec["text_after_image"]),
                                ],
                            )
                        ]
                    )
                    item.image_buffers = [image]
                    items.append(item)
                request.requests = items
                request.temperature = 1.0
                request.top_k = 1
                request.top_p = 1.0
                request.max_generate_length = 1
                request.apply_chat_template = False
                request.add_generation_prompt = False
                request.enable_thinking = False
                request.num_logprobs = len(codes)
                return request

            b = args.batch_size
            batches = [make(records[i : i + b]) for i in range(0, len(records) - b + 1, b)]
            expected_tokens = [
                [r["input_tokens"] for r in records[i : i + b]]
                for i in range(0, len(records) - b + 1, b)
            ]

            def check(response: Any, index: int) -> None:
                if list(response.prompt_token_counts) != expected_tokens[index]:
                    raise RuntimeError(
                        f"batch {index}: prompt tokens {list(response.prompt_token_counts)} "
                        f"!= reference {expected_tokens[index]}"
                    )
                if len(response.logprobs) != b or any(
                    len(steps) != 1 or len(steps[0]) != len(codes) for steps in response.logprobs
                ):
                    raise RuntimeError(f"batch {index}: incomplete code log-probabilities")

            def call(index: int) -> tuple[float, float]:
                start = time.monotonic()
                response = runtime.handle_request(batches[index % len(batches)])
                end = time.monotonic()
                check(response, index % len(batches))
                return start, end - start

            for i in range(args.warmup):
                call(i)
            after_warmup = meminfo()
            timings: list[tuple[float, float]] = []
            driver = ctypes.CDLL("libcuda.so.1") if args.profile_window else None
            if driver is not None and driver.cuProfilerStart() != 0:
                raise RuntimeError("cuProfilerStart failed")
            cpu0 = os.times()
            t0 = time.monotonic()
            i = args.warmup
            if args.mode == "latency":
                for _ in range(args.runs):
                    timings.append(call(i))
                    i += 1
            else:
                period = None if args.rate is None else b / args.rate
                while time.monotonic() - t0 < args.seconds:
                    if period is not None:
                        delay = t0 + len(timings) * period - time.monotonic()
                        if delay > 0:
                            time.sleep(delay)
                    timings.append(call(i))
                    i += 1
            wall = time.monotonic() - t0
            cpu1 = os.times()
            if driver is not None and driver.cuProfilerStop() != 0:
                raise RuntimeError("cuProfilerStop failed")
        finally:
            sampler.stop()
            tegra.terminate()
            tegra.wait(timeout=10)
    throttle_after = throttle_state()
    latencies_ms = [d * 1000.0 for _, d in timings]
    cpu_user = cpu1.user - cpu0.user
    cpu_system = cpu1.system - cpu0.system
    available = [s["MemAvailable"] for _, s in sampler.samples]
    record = {
        "schema_version": "1.0",
        "gate": "B4",
        "platform": "jetson_edge_verified",
        "git_commit": run(["git", "rev-parse", "HEAD"]),
        "git_dirty": bool(run(["git", "status", "--porcelain", "--untracked-files=no"])),
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "command": command_line(),
        "hardware": board(),
        "power": mode,
        "board_state_before": state_before,
        "throttle_before": throttle_before,
        "throttle_after": throttle_after,
        "software": {
            "python": sys.version.split()[0],
            "numpy": np.__version__,
            "tensorrt_edgellm": "0.10.0 + patches/trt-edgellm-0.10.0",
            "runtime_dir": portable(str(args.runtime)),
        },
        "engines": engines,
        "export_record": str(EXPORT_RECORD),
        "inputs": {
            "split": "cal_fit",
            "manifest_sha256": inputs["manifest_sha256"],
            "decisions_cycled": len(records),
            "pinned_image_bytes": image_bytes,
        },
        "mode": args.mode,
        "target_rate_decisions_per_second": args.rate,
        "image_path": "zero_copy" if args.zero_copy else "device_copy",
        "profile_window": args.profile_window,
        "batch_size": b,
        "concurrency": 1,
        "timing": "host monotonic clock around LLMRuntime.handle_request, which ends with "
        "cudaStreamSynchronize; images pre-decoded; one prefill + code log-probabilities",
        "warmup_requests": args.warmup,
        "timed_requests": len(timings),
        "timed_decisions": len(timings) * b,
        "wall_seconds": wall,
        "latency_ms_per_request": percentiles(latencies_ms),
        "decisions_per_second": len(timings) * b / wall,
        "engine_load_seconds": load_seconds,
        "process_cpu": {
            "user_seconds": cpu_user,
            "system_seconds": cpu_system,
            "cpu_ms_per_decision": (cpu_user + cpu_system) * 1000.0 / (len(timings) * b),
            "cores_busy_mean": (cpu_user + cpu_system) / wall,
        },
        "memory_kb": {
            "idle_before_load": idle,
            "after_load": loaded,
            "after_warmup": after_warmup,
            "min_available": int(min(available)),
            "peak_used_vs_idle_available": int(idle["MemAvailable"] - min(available)),
            "sample_period_s": 0.2,
            "samples": len(available),
        },
        "tegrastats_log": {"path": str(tegra_log), "sha256": sha256(tegra_log)},
        "requests": [[round(s - t0, 4), round(d * 1000.0, 3)] for s, d in timings],
        "memory_series_kb": [
            [round(t - t0, 2), s["MemAvailable"]] for t, s in sampler.samples[::5]
        ],
        "tegrastats_start_offset_s": round(t_tegra - t0, 3),
        "gpu_series_fields": ["t_s", "devfreq_mhz", "load_permille", "oc_events_total"],
        "gpu_series": [[round(t - t0, 2), mhz, load, oc] for t, mhz, load, oc in sampler.gpu],
    }
    args.artifact.parent.mkdir(parents=True, exist_ok=True)
    args.artifact.write_text(json.dumps(record, indent=1) + "\n")
    summary = {
        k: record[k]
        for k in (
            "latency_ms_per_request",
            "decisions_per_second",
            "timed_requests",
            "process_cpu",
            "memory_kb",
        )
    }
    print(json.dumps(summary, indent=1), flush=True)


if __name__ == "__main__":
    main()
