"""B4: score frozen decisions on the physical Jetson with TensorRT-Edge-LLM (one prefill each).

Reads the inputs frozen by `prepare_jetson_inputs.py` (copied to the board), runs them through
`llm_inference` in batches with raw text, the pre-resized image (`do_resize: false`), one
generated token and the log-probability of every option code (the engine's output vocabulary
is exactly basal's 255 codes). Each response must return exactly the code map, with
probabilities summing to 1; a decision's option scores are its first n code log-probabilities.

Writes the option scores in the layout of the B0/B3 archives and a collection record that the
B3 scoring tools read. Runs only on the Jetson (Python 3.10, numpy only), in 40W mode.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import shlex
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from basal_opt.common.platform import require_platform_architecture
from basal_opt.common.provenance import command_line, portable

VOCAB_RECORD = Path("artifacts/b4/vocab_map.json")
INPUTS_RECORD = Path("artifacts/b4/jetson_inputs.json")
EXPORT_RECORD = Path("artifacts/b4/w4a16_export.json")
POWER_MODE = ("40W", "4")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def run(command: list[str]) -> str:
    return subprocess.run(command, check=True, capture_output=True, text=True).stdout.strip()


def plugin_env(runtime: Path) -> dict[str, str]:
    """Environment for the runtime's tools: its plugin library is found only via this variable
    (the default is a path relative to the working directory)."""
    env = dict(os.environ)
    env["EDGELLM_PLUGIN_PATH"] = str((runtime / "libNvInfer_edgellm_plugin.so").resolve())
    return env


def power_mode() -> dict[str, str]:
    """`nvpmodel -q` must report 40W, mode 4 (never MAXN_SUPER); refuse anything else."""
    lines = [line.strip() for line in run(["nvpmodel", "-q"]).splitlines() if line.strip()]
    name = next(line.split(":", 1)[1].strip() for line in lines if line.startswith("NV Power Mode"))
    mode = lines[-1]
    if (name, mode) != POWER_MODE:
        raise RuntimeError(f"power mode is {name} (id {mode}); B4 runs only in 40W (id 4)")
    return {"nvpmodel": name, "nvpmodel_id": mode}


def board() -> dict[str, Any]:
    release = Path("/etc/nv_tegra_release").read_text().splitlines()[0]
    cuda = json.loads(Path("/usr/local/cuda/version.json").read_text())["cuda"]["version"]
    trt = run(["dpkg-query", "-W", "-f", "${Version}", "libnvinfer10"])
    model = Path("/proc/device-tree/model").read_bytes().rstrip(b"\x00").decode()
    meminfo = Path("/proc/meminfo").read_text().splitlines()
    total = next(line for line in meminfo if line.startswith("MemTotal"))
    return {
        "soc": "Jetson Orin NX 16 GB (SM 8.7)",
        "device_tree_model": model,
        "l4t": release,
        "jetpack": "6.2",
        "cuda": cuda,
        "tensorrt": trt,
        "mem_total": total.split(":", 1)[1].strip(),
        "machine": platform.machine(),
        "kernel": platform.release(),
    }


def served_checkpoint() -> dict[str, Any]:
    """The weights the engines were built from: the export and repack records' checkpoint."""
    export = json.loads(EXPORT_RECORD.read_text())
    repack = json.loads(Path(export["inputs"]["repack_record"]).read_text())
    if repack["weights"]["model.safetensors"] != export["inputs"]["checkpoint_sha256"]:
        raise RuntimeError("export and repack records name different checkpoints")
    return {
        "path": repack["output"],
        "precision": "W4A16",
        "format": "AutoGPTQ repack of the B2 GPTQ build",
        "export_record": str(EXPORT_RECORD),
        "export_git_commit": export["git_commit"],
        "repack_record": export["inputs"]["repack_record"],
        "build_record": repack["source"]["build_record"],
        "calibration_split": repack["source"]["calibration_split"],
        "weights_sha256": {"model.safetensors": repack["weights"]["model.safetensors"]},
    }


def request(record: dict[str, Any], root: Path) -> dict[str, Any]:
    image = (root / record["image"]).resolve()
    return {
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": record["text_before_image"]},
                    {"type": "image", "image": str(image), "do_resize": False},
                    {"type": "text", "text": record["text_after_image"]},
                ],
            }
        ]
    }


def option_scores(
    response: dict[str, Any], record: dict[str, Any], codes: list[int]
) -> tuple[list[float], float]:
    """The decision's option log-probabilities, after checking the full code distribution."""
    expected = record["text_before_image"] + "<|image|>" + record["text_after_image"]
    if response["formatted_complete_request"] != expected:
        raise RuntimeError(f"{record['sample_id']}: the runtime formatted another prompt")
    (step,) = response["logprobs"]
    table = {int(entry["token_id"]): float(entry["logprob"]) for entry in step}
    if len(step) != len(codes) or set(table) != set(codes):
        raise RuntimeError(f"{record['sample_id']}: logprobs do not cover exactly the code map")
    peak = max(table.values())
    total = peak + math.log(sum(math.exp(v - peak) for v in table.values()))
    if abs(total) > 1e-3:
        raise RuntimeError(f"{record['sample_id']}: code probabilities sum to exp({total})")
    ids = record["option_token_ids"]
    if ids != codes[: len(ids)]:
        raise RuntimeError(f"{record['sample_id']}: option IDs are not the first n codes")
    return [table[i] for i in ids], total


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", required=True, type=Path, help="frozen inputs directory")
    parser.add_argument("--split", required=True, choices=("cal_fit", "val_eval"))
    parser.add_argument("--limit", type=int, help="first N decisions (runtime check)")
    parser.add_argument("--runtime", required=True, type=Path, help="Edge-LLM build directory")
    parser.add_argument("--engines", required=True, type=Path, help="engine root (llm/, visual/)")
    parser.add_argument("--batch-size", type=int, default=1, choices=(1, 4))
    parser.add_argument("--row", default="jetson_int4")
    parser.add_argument("--output", required=True, type=Path, help="option-score .npz")
    parser.add_argument("--artifact", type=Path, help="collection record JSON")
    args = parser.parse_args()
    require_platform_architecture("jetson_edge_verified")
    mode = power_mode()
    codes = json.loads(VOCAB_RECORD.read_text())["code_token_ids"]
    frozen_inputs = json.loads(INPUTS_RECORD.read_text())
    inputs = frozen_inputs["splits"][args.split]
    manifest = args.inputs / f"{args.split}.jsonl"
    if sha256(manifest) != inputs["manifest_sha256"]:
        raise RuntimeError("input manifest does not match its committed record")
    records = [json.loads(line) for line in manifest.read_text().splitlines()]
    for record in records:
        if sha256(args.inputs / record["image"]) != record["image_sha256"]:
            raise RuntimeError(f"image checksum mismatch for {record['sample_id']}")
    records = records[: args.limit]
    engines = {
        str(p.relative_to(args.engines)): sha256(p)
        for p in sorted(args.engines.rglob("*"))
        if p.is_file() and p.suffix in (".engine", ".json", ".safetensors")
    }
    payload = {
        "batch_size": args.batch_size,
        "temperature": 1.0,
        "top_k": 1,
        "top_p": 1.0,
        "max_generate_length": 1,
        "num_logprobs": len(codes),
        "apply_chat_template": False,
        "add_generation_prompt": False,
        "enable_thinking": False,
        "requests": [request(r, args.inputs) for r in records],
    }
    binary = args.runtime / "examples/llm/llm_inference"
    with tempfile.TemporaryDirectory() as scratch:
        request_file, response_file = Path(scratch) / "in.json", Path(scratch) / "out.json"
        request_file.write_text(json.dumps(payload))
        command = [
            str(binary),
            f"--engineDir={args.engines / 'llm'}",
            f"--multimodalEngineDir={args.engines}",
            f"--inputFile={request_file}",
            f"--outputFile={response_file}",
        ]
        start = time.perf_counter()
        subprocess.run(command, check=True, env=plugin_env(args.runtime))
        wall = time.perf_counter() - start
        responses = json.loads(response_file.read_text())["responses"]
    if [r["request_idx"] for r in responses] != list(range(len(records))):
        raise RuntimeError("responses are missing or out of order")
    scores: list[list[float]] = []
    totals = []
    for response, record in zip(responses, records):
        if response["finish_reason"] == "error":
            raise RuntimeError(f"{record['sample_id']}: {response['output_text']}")
        row, total = option_scores(response, record, codes)
        scores.append(row)
        totals.append(total)
    offsets = np.cumsum([0] + [len(s) for s in scores])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        args.output,
        sample_ids=np.array([r["sample_id"] for r in records]),
        offsets=offsets,
        option_token_ids=np.concatenate([r["option_token_ids"] for r in records]).astype(np.int64),
        option_logits=np.concatenate(scores).astype(np.float32),
    )
    record = {
        "schema_version": "1.0",
        "gate": "B4",
        "platform": "jetson_edge_verified",
        "git_commit": run(["git", "rev-parse", "HEAD"]),
        "git_dirty": bool(run(["git", "status", "--porcelain", "--untracked-files=no"])),
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "command": command_line(),
        "runtime_command": portable(shlex.join(command)),
        "hardware": board(),
        "power": mode,
        "software": {
            "python": sys.version.split()[0],
            "tensorrt_edgellm": "0.10.0 + patches/trt-edgellm-0.10.0",
            "runtime_dir": portable(str(args.runtime)),
        },
        "model": frozen_inputs["model"],
        "dataset": frozen_inputs["dataset"],
        "engine_row": args.row,
        "engines": engines,
        "served_checkpoint": served_checkpoint(),
        "split": args.split,
        "samples": len(records),
        "smoke_limit": args.limit,
        "batch_size": args.batch_size,
        "input_manifest_sha256": inputs["manifest_sha256"],
        "readout": "log-probabilities over the 255 option codes (reduced output vocabulary)",
        "max_abs_code_logsumexp": float(max(abs(t) for t in totals)),
        "wall_seconds_untimed": wall,
        "option_logprobs": {"path": str(args.output), "sha256": sha256(args.output)},
    }
    print(json.dumps({k: v for k, v in record.items() if k != "engines"}, indent=1), flush=True)
    if args.artifact is not None:
        args.artifact.parent.mkdir(parents=True, exist_ok=True)
        args.artifact.write_text(json.dumps(record, indent=2) + "\n")
    os.sync()


if __name__ == "__main__":
    main()
