"""Input and comparison guards added after the pre-publication review (`docs/reviews/`).

Each guard turns a condition that a script used to accept silently into an error, or makes a
pass/fail comparison exact at its limit. None of them changes a value a script records. CPU only.
"""

from __future__ import annotations

import hashlib
import math
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

# Rates and percentage points are computed from counts out of at most a few thousand decisions, so
# anything within 1e-9 of a limit is the limit itself; float subtraction leaves ~1e-15 residues.
LIMIT_DIGITS = 9


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def pinned_file(folder: Path, name: str, manifest_sha256: str) -> Path:
    """`folder/name`, after checking it against the snapshot's pinned `SHA256SUMS` manifest."""
    manifest = folder / "SHA256SUMS"
    if _sha256(manifest) != manifest_sha256:
        raise ValueError(f"{manifest} is not the pinned checksum manifest")
    expected = {
        line.split(maxsplit=1)[1]: line.split(maxsplit=1)[0]
        for line in manifest.read_text().splitlines()
        if line.strip()
    }
    path = folder / name
    if name not in expected or _sha256(path) != expected[name]:
        raise ValueError(f"{path} does not match the pinned snapshot")
    return path


def verified_bytes(path: Path, expected_sha256: str) -> bytes:
    """The file's bytes, if they hash to the value the frozen split records for it."""
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != expected_sha256:
        raise ValueError(f"{path} does not match its locked SHA-256")
    return data


def worst(previous: float, current: float) -> float:
    """Running maximum of an error; NaN counts as an infinite error (builtin max drops it)."""
    return math.inf if math.isnan(current) or math.isnan(previous) else max(previous, current)


def at_least(value: float, limit: float) -> bool:
    """`value >= limit`, with a value that rounds to the limit counted as on it (inclusive)."""
    return round(value, LIMIT_DIGITS) >= limit


def at_most(value: float, limit: float) -> bool:
    """`value <= limit`, with a value that rounds to the limit counted as on it (inclusive)."""
    return round(value, LIMIT_DIGITS) <= limit


def above(value: float, limit: float) -> bool:
    """`value > limit`, with a value that rounds to the limit counted as on it (strict)."""
    return round(value, LIMIT_DIGITS) > limit


def same_option_ids(reference: Sequence[int], candidate: Sequence[int], what: str) -> None:
    """Two score archives may be compared position by position only if their option IDs agree."""
    if list(reference) != list(candidate):
        raise ValueError(f"option token IDs differ: {what}")


def selection_matches_build(selection: Mapping[str, Any], build: Mapping[str, Any]) -> None:
    """The W4A16 recipe-selection set must be held out from the served checkpoint's GPTQ inputs.

    `selection` is `artifacts/b2/w4a16_calibration.json`; `build` is the served build manifest.
    """
    calibration = build["calibration"]
    if selection["inputs_file_sha256"] != calibration["inputs_file_sha256"]:
        raise ValueError(
            "the selection manifest is not the one the served checkpoint was built from"
        )
    if set(selection["selection_sample_ids"]) & set(selection["calibration_sample_ids"]):
        raise ValueError("selection samples overlap the GPTQ calibration samples")


def same_base_snapshot(build: Mapping[str, Any], manifest_sha256: str) -> None:
    """A quantized checkpoint must have been built from the pinned base snapshot."""
    if build["base_model"]["checksum_manifest_sha256"] != manifest_sha256:
        raise ValueError("the checkpoint was quantized from another base snapshot")
