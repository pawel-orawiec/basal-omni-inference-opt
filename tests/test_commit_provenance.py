"""Every commit ID recorded in the evidence resolves, directly or through the commit map."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parents[1]
MAP = ROOT / "docs" / "provenance" / "commit-map.tsv"
# Fields that record a commit of this repository (not upstream or model revisions).
KEYS = {
    "git_commit",
    "build_git_commit",
    "reference_git_commit",
    "candidate_git_commit",
    "refit_git_commit",
    "export_git_commit",
    "soak_git_commit",
    "clone_head",
}


def commit_map() -> dict[str, str]:
    rows = [line.split("\t") for line in MAP.read_text().splitlines() if not line.startswith("#")]
    return {old: new for old, new, _ in rows}


def recorded() -> set[str]:
    found: set[str] = set()

    def walk(value: Any, key: str = "") -> None:
        if isinstance(value, dict):
            for k, v in value.items():
                walk(v, k)
        elif isinstance(value, list):
            for v in value:
                walk(v, key)
        elif isinstance(value, str) and key in KEYS and value:
            found.add(value)

    for path in (ROOT / "artifacts").rglob("*.json"):
        walk(json.loads(path.read_text()))
    return found


def in_history(sha: str) -> bool:
    out = subprocess.run(
        ["git", "-C", str(ROOT), "cat-file", "-e", f"{sha}^{{commit}}"], capture_output=True
    )
    return out.returncode == 0


def test_map_is_complete_and_unique() -> None:
    mapping = commit_map()
    assert len(mapping) == 131
    assert len(set(mapping.values())) == len(mapping)
    assert all(len(h) == 40 for pair in mapping.items() for h in pair)


def test_recorded_commits_are_full_ids() -> None:
    assert recorded()
    assert all(len(sha) == 40 for sha in recorded())


@pytest.mark.skipif(not (ROOT / ".git").exists(), reason="needs the git history")
def test_every_recorded_commit_resolves() -> None:
    mapping = commit_map()
    unresolved = [sha for sha in recorded() if not in_history(mapping.get(sha, sha))]
    assert not unresolved, unresolved


@pytest.mark.skipif(not (ROOT / ".git").exists(), reason="needs the git history")
def test_every_mapped_commit_exists() -> None:
    missing = [new for new in commit_map().values() if not in_history(new)]
    assert not missing, missing[:5]
