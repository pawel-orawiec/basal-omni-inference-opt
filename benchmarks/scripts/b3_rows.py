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
V2_LOCK = Path("benchmarks/frozen/basal-mm-v2.lock.json")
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
    frozen_provenance(artifact, record, split)
    return artifact, record, {"path": entry["path"], "sha256": entry["sha256"]}


def frozen_provenance(artifact: Path, record: dict[str, Any], split: str) -> None:
    """A score source must come from the frozen v2 lock and, when it records one, this split."""
    if record["dataset"]["lockfile_sha256"] != sha256(V2_LOCK):
        raise ValueError(f"{artifact} was not produced from the frozen v2 lockfile")
    records_sha256 = json.loads(V2_LOCK.read_text())["splits"][split]["records_sha256"]
    if record.get("split_records_sha256", records_sha256) != records_sha256:
        raise ValueError(f"{artifact} records another split than {split}")


def refit_record(name: str, stock_sha256: str) -> dict[str, Any]:
    """The row's refit record, checked to be its own cal_fit-only fit on the pinned stock file."""
    row = ROWS[name]
    record: dict[str, Any] = json.loads((row.artifacts / f"{name}_refit.json").read_text())
    cal_fit = json.loads(V2_LOCK.read_text())["splits"]["cal_fit"]["records_sha256"]
    checks = {
        "engine row": record["engine_row"] == row.label,
        "split": record["split"] == "cal_fit" and record["split_records_sha256"] == cal_fit,
        "val_eval unread": record["val_eval_read"] is False,
        "stock calibration": record["stock_calibration_sha256"] == stock_sha256,
        "calibration file": record["calibration_file"]["sha256"]
        == sha256(row.calibrations / f"CALIBRATION.{name}.json"),
    }
    failed = [check for check, ok in checks.items() if not ok]
    if failed:
        raise ValueError(f"{name}_refit.json fails: {', '.join(failed)}")
    return record


def require_reproduced(row: str, reproduction: dict[str, Any] | None) -> None:
    """B3 requires a row's val_eval collection to equal its B2 archive (spec, Rows)."""
    if reproduction is not None and not reproduction["identical"]:
        raise ValueError(f"{row} val_eval collection differs from its B2 archive")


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
