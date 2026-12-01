"""Gate B5: compare a clone's regenerated files with the versions committed at its HEAD.

Run after `benchmarks/scripts/regenerate_cpu.sh` in a fresh clone. Every changed file is classified:

- JSON: each differing leaf is provenance (commit, time stamp, command, the checksum of an input
  file the clone itself regenerated), structural (a field added by later code), or a value
  change. A removed field is a value change. Any value change fails the check.
- Other text (SVG plots, report.md): changed lines are listed. A changed line whose signed decimal
  numbers differ, outside a CSS style rule and a quoted commit or checksum, is a value change.
  A quoted commit or checksum must contain a hex letter; an all-digit token is a number.

Changed files are found against HEAD, so a staged change is compared too.

Writes one JSON record; exit status 1 when any value differs. CPU only.
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

PROVENANCE_KEYS = {
    "git_commit",
    "git_dirty",
    "timestamp_utc",
    "refit_git_commit",
    "reproduction_command",
    "command",
}
MISSING = "<missing>"
NUMBER = re.compile(r"[-+\u2212]?\d[\d,]*(?:\.\d+)?")
STYLE = re.compile(r"^\s*(svg|@media|text|\.|--|<style|</style)")
HASH = re.compile(r"`(?=[0-9]*[a-f])[0-9a-f]{7,64}…?`")
DIRTY_NOTE = " (working tree had uncommitted changes)"  # basal-opt report's git_dirty


def git(repo: Path, *args: str) -> str:
    return subprocess.run(
        ["git", "-C", str(repo), *args], check=True, capture_output=True, text=True
    ).stdout


def json_differences(
    old: Any,
    new: Any,
    path: str,
    out: list[dict[str, Any]],
    regenerated: frozenset[str] = frozenset(),
    source: str | None = None,
) -> None:
    """Classify every differing leaf. `regenerated`: files the clone rewrote; `source`: the file a
    `sources` entry describes (its `path`, or its key), whose checksum may change only if the
    clone regenerated that file."""
    if isinstance(old, dict) and isinstance(new, dict):
        for key in sorted(set(old) | set(new)):
            child = f"{path}.{key}"
            entry = source
            if path.endswith(".sources") and isinstance(old.get(key), dict):
                entry = str(old[key].get("path", key))
            json_differences(
                old.get(key, MISSING), new.get(key, MISSING), child, out, regenerated, entry
            )
    elif isinstance(old, list) and isinstance(new, list) and len(old) == len(new):
        for i, (a, b) in enumerate(zip(old, new)):
            json_differences(a, b, f"{path}[{i}]", out, regenerated, source)
    elif old != new:
        key = path.rsplit(".", 1)[-1]
        if key in PROVENANCE_KEYS:
            kind = "provenance"
        elif old == MISSING:
            kind = "structural"
        elif key == "sha256" and source is not None and source in regenerated:
            kind = "regenerated_input_checksum"
        else:
            kind = "value"
        out.append({"path": path, "kind": kind, "committed": old, "regenerated": new})


def provenance_free(line: str) -> str:
    """A line without quoted commits/checksums and the report's working-tree note."""
    return HASH.sub("`<hash>`", line).replace(DIRTY_NOTE, "")


def text_differences(old: str, new: str) -> list[dict[str, Any]]:
    a, b = old.splitlines(), new.splitlines()
    out = []
    if len(a) != len(b):
        return [{"kind": "value", "detail": f"line count {len(a)} -> {len(b)}"}]
    for i, (x, y) in enumerate(zip(a, b)):
        if x != y:
            style = bool(STYLE.match(x) and STYLE.match(y))
            hashes_only = provenance_free(x) == provenance_free(y)
            numbers_same = NUMBER.findall(x) == NUMBER.findall(y)
            if style:
                kind = "style"
            elif hashes_only:
                kind = "provenance"  # a commit or checksum quoted in backticks
            else:
                kind = "text" if numbers_same else "value"
            out.append({"line": i + 1, "kind": kind, "committed": x, "regenerated": y})
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--clone", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    changed = git(args.clone, "diff", "--name-only", "HEAD").split()
    untracked = git(args.clone, "ls-files", "--others", "--exclude-standard").split()
    files: dict[str, Any] = {}
    for rel in changed:
        old = git(args.clone, "show", f"HEAD:{rel}")
        new = (args.clone / rel).read_text()
        diffs: list[dict[str, Any]] = []
        if rel.endswith(".json"):
            json_differences(json.loads(old), json.loads(new), "", diffs, frozenset(changed))
        else:
            diffs = text_differences(old, new)
        kinds = sorted({d["kind"] for d in diffs})
        files[rel] = {"kinds": kinds, "differences": diffs}
    values = [rel for rel, f in files.items() if "value" in f["kinds"]]
    record = {
        "schema_version": "1.0",
        "gate": "B5",
        "platform": "rtx3090_server",
        "git_commit": git(Path("."), "rev-parse", "HEAD").strip(),
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "reproduction_command": " ".join([Path(sys.executable).name, *sys.argv]).replace(
            str(Path.home()), "~"
        ),
        "clone_head": git(args.clone, "rev-parse", "HEAD").strip(),
        "changed_files": len(files),
        "untracked_files": untracked,
        "files_with_value_differences": values,
        "status": "identical_values" if not values and not untracked else "differs",
        "files": files,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(record, indent=2) + "\n")
    print(
        json.dumps(
            {k: record[k] for k in ("changed_files", "files_with_value_differences", "status")}
        )
    )
    sys.exit(0 if record["status"] == "identical_values" else 1)


if __name__ == "__main__":
    main()
