"""Gate B3 rows: where each row's option scores live, verified on load.

Eager rows reuse their recorded golden-logit archives (B0, B2). vLLM rows read the option
log-probabilities `run_vllm_w4a16.py --collect` wrote. Every archive is checked against the
SHA-256 its producing artifact recorded, against the frozen split order and against E0's option
token IDs.
"""

from __future__ import annotations

import json
import subprocess
import sys
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from build_dataset import sha256

from basal_opt.common.provenance import portable
from basal_opt.runners.base import DecisionSample

B0_EVAL = Path("artifacts/b0/v2/baseline_eval.json")
ARTIFACTS = Path("artifacts/b3")
CALIBRATIONS = ARTIFACTS / "calibration"


@dataclass(frozen=True)
class Row:
    name: str
    label: str
    engine: str  # basal engine kind, also the calibration file's "engine"
    weights: str
    artifacts: Path = ARTIFACTS  # where its collection, refit and scores live

    @property
    def calibrations(self) -> Path:
        return self.artifacts / "calibration"


ROWS = {
    row.name: row
    for row in (
        Row("e0", "E0", "eager", "BF16"),
        Row("e0d", "E0d (ADR-0005 default)", "eager", "BF16"),
        Row("e1", "E1", "vllm", "BF16"),
        Row("e2", "E2", "vllm", "W4A16"),
        Row("e2-ple-int8", "E2-ple-int8", "vllm", "W4A16 + INT8 PLE"),
        Row(
            "jetson_int4",
            "Jetson W4A16 (TensorRT-Edge-LLM, 40W)",
            "tensorrt-edgellm",
            "W4A16",
            Path("artifacts/b4"),
        ),
    )
}
B3_ROWS = [name for name, row in ROWS.items() if row.artifacts == ARTIFACTS]
EAGER_SOURCES = {"e0": B0_EVAL, "e0d": Path("artifacts/b2/e0v_compile_ple-offload_eval.json")}


def source(row: str, split: str) -> tuple[Path, dict[str, Any], dict[str, str]]:
    """(producing artifact, its JSON, {path, sha256} of the score archive)."""
    if row in EAGER_SOURCES:
        artifact = EAGER_SOURCES[row]
        record = json.loads(artifact.read_text())
        entry = record["golden_logits"][split]
    else:
        artifact = ROWS[row].artifacts / f"{row}_{split}_collection.json"
        record = json.loads(artifact.read_text())
        if record["split"] != split or record["engine_row"] != row:
            raise ValueError(f"{artifact} is not the {split} collection of {row}")
        entry = record["option_logprobs"]
    return artifact, record, {"path": entry["path"], "sha256": entry["sha256"]}


def served_folder(row: str, model: Path) -> Path:
    """The folder whose weights produced the row's scores."""
    if row in EAGER_SOURCES:
        return model
    _, record, _ = source(row, "cal_fit")
    return Path(record["served_checkpoint"]["path"])


def scores(row: str, split: str, samples: list[DecisionSample]) -> list[tuple[float, ...]]:
    """The row's option scores for `samples` (a full frozen split, in order)."""
    _, _, entry = source(row, split)
    reference = json.loads(B0_EVAL.read_text())["golden_logits"][split]
    archives = {}
    for name, item in (("row", entry), ("e0", reference)):
        path = Path(item["path"])
        if sha256(path) != item["sha256"]:
            raise ValueError(f"score archive checksum mismatch for {path}")
        with np.load(path, allow_pickle=False) as data:
            archives[name] = {key: data[key] for key in data.files}
    ids = [sample["sample_id"] for sample in samples]
    for name, data in archives.items():
        if data["sample_ids"].tolist() != ids:
            raise ValueError(f"{name} archive is not in frozen {split} order")
    for key in ("offsets", "option_token_ids"):
        if not np.array_equal(archives["row"][key], archives["e0"][key]):
            raise ValueError(f"{row} {split} options are not aligned with E0 ({key})")
    offsets, values = archives["row"]["offsets"], archives["row"]["option_logits"]
    out = []
    for i, sample in enumerate(samples):
        group = tuple(float(v) for v in values[offsets[i] : offsets[i + 1]])
        if len(group) != len(sample["options"]):
            raise ValueError(f"{sample['sample_id']}: option count mismatch")
        out.append(group)
    return out


def header(sources: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Provenance of a CPU-side B3 artifact computed from recorded scores.

    Hardware, model and dataset come from the score archives' producing artifacts, which must
    agree on all three; this process adds its own commit and software versions. `platform` is
    where this computation ran (these tools run only on the workstation); `scores_platform` is
    where the scores were produced (`jetson_edge_verified` for the B4 row).
    """
    from importlib.metadata import version

    from run_bf16 import UPSTREAM, package

    records = list(sources.values())
    first = records[0]
    for key in ("platform", "model", "dataset"):
        if any(record[key] != first[key] for record in records):
            raise ValueError(f"score sources differ in {key}")
    if package("basal") != "2.8.1":
        raise RuntimeError("installed basal does not match ADR 0001")
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    return {
        "schema_version": "1.0",
        "gate": "B3",
        "platform": "rtx3090_server",
        "scores_platform": first["platform"],
        "git_commit": commit,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "hardware": first["hardware"],
        "software": {
            "python": sys.version.split()[0],
            "numpy": version("numpy"),
            "torch": package("torch"),
            "basal_version": package("basal"),
            "basal_commit": UPSTREAM,
        },
        "model": first["model"],
        "dataset": first["dataset"],
        "reproduction_command": portable(" ".join(sys.argv)),
    }
