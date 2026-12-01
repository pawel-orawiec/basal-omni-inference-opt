"""Gate B5: licence inventory of one Python environment (standard library only, Python 3.10+).

Run it with the environment's own interpreter; it reads every installed distribution's metadata
(`License-Expression`, `License`, licence classifiers) and classifies it:

- `permissive`: Apache, MIT, BSD, ISC, PSF, Unlicense, CC0, zlib, HPND and similar.
- `weak_copyleft`: MPL or LGPL (file- or library-level; using the package unmodified is allowed).
- `copyleft`: GPL or AGPL without an LGPL or permissive alternative.
- `proprietary`: vendor licences (for example NVIDIA's CUDA and cuDNN wheels).
- `unknown`: no usable metadata and no recognisable licence file.

When the metadata names no licence, the first lines of the shipped licence file are used.

    python benchmarks/scripts/list_licences.py --environment server \
        --output artifacts/b5/licences/server.json
"""

from __future__ import annotations

import argparse
import json
import platform
import re
import subprocess
import sys
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path
from typing import Any

PERMISSIVE = re.compile(
    r"apache|\bmit\b|\bbsd|\bisc\b|psf|python software foundation|unlicense|cc0|zlib|hpnd|"
    r"\bx11\b|public domain|0bsd|\bpil\b|historical permission|boost|ncsa|\bbsl-1",
    re.I,
)
WEAK = re.compile(r"\bmpl|mozilla public|lgpl|lesser general", re.I)
COPYLEFT = re.compile(r"\bgpl|general public licen[cs]e|agpl", re.I)
PROPRIETARY = re.compile(
    r"proprietary|nvidia[- ]software[- ]licen[cs]e|licenseref-nvidia|commercial", re.I
)
LICENCE_FILE_HEADS = (
    ("apache license", "Apache-2.0 (licence file)"),
    ("mit license", "MIT (licence file)"),
    ("bsd 3-clause", "BSD-3-Clause (licence file)"),
    ("bsd 2-clause", "BSD-2-Clause (licence file)"),
    ("nvidia software license", "LicenseRef-NVIDIA-SOFTWARE-LICENSE (licence file)"),
)


def first(meta: Any, key: str) -> str:
    values = meta.get_all(key) or []
    return str(values[0]) if values else ""


def licence_file_head(dist: metadata.Distribution) -> str:
    for name in dist.metadata.get_all("License-File") or []:
        for prefix in ("licenses/", ""):
            text = dist.read_text(prefix + name)
            if text:
                head = " ".join(text.split()[:12]).lower()
                for marker, label in LICENCE_FILE_HEADS:
                    if marker in head:
                        return label
    return ""


def licence_text(dist: metadata.Distribution) -> str:
    meta = dist.metadata
    expression = first(meta, "License-Expression")
    if expression:
        return str(expression)
    classifiers = [
        c.split("::")[-1].strip()
        for c in meta.get_all("Classifier") or []
        if c.startswith("License ::") and c.strip() != "License :: OSI Approved"
    ]
    field = (first(meta, "License") or "").strip()
    if field and len(field) < 120 and "\n" not in field and field.upper() != "UNKNOWN":
        return "; ".join([field, *classifiers]) if classifiers else field
    if classifiers:
        return "; ".join(classifiers)
    return field[:120] if field else licence_file_head(dist)


def classify(text: str) -> str:
    if not text:
        return "unknown"
    if PROPRIETARY.search(text):
        return "proprietary"
    if PERMISSIVE.search(text):
        return "permissive"  # dual-licensed packages with a permissive option count as permissive
    if WEAK.search(text):
        return "weak_copyleft"
    if COPYLEFT.search(text):
        return "copyleft"
    return "unknown"


def inventory() -> list[dict[str, Any]]:
    rows = {}
    for dist in metadata.distributions():
        name = first(dist.metadata, "Name")
        if not name:
            continue
        text = licence_text(dist)
        rows[name.lower()] = {
            "name": name,
            "version": dist.version,
            "licence": text,
            "class": classify(text),
        }
    return [rows[k] for k in sorted(rows)]


def git(*args: str) -> str:
    return subprocess.run(["git", *args], check=True, capture_output=True, text=True).stdout.strip()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--environment", required=True, help="label, e.g. cpu, server, vllm")
    parser.add_argument("--platform", default="rtx3090_server", help="hardware flag of the host")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.platform == "jetson_edge_verified" and platform.machine() != "aarch64":
        raise SystemExit("jetson_edge_verified needs the physical ARM64 board")
    rows = inventory()
    counts: dict[str, int] = {}
    for row in rows:
        counts[row["class"]] = counts.get(row["class"], 0) + 1
    record = {
        "schema_version": "1.0",
        "gate": "B5",
        "platform": args.platform,
        "git_commit": git("rev-parse", "HEAD"),
        "git_dirty": bool(git("status", "--porcelain", "--untracked-files=no")),
        "environment": args.environment,
        "python": platform.python_version(),
        "machine": platform.machine(),
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "command": " ".join(["python", *sys.argv]).replace(str(Path.home()), "~"),
        "counts": dict(sorted(counts.items())),
        "distributions": rows,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(record, indent=2) + "\n")
    print(args.environment, record["counts"])


if __name__ == "__main__":
    main()
