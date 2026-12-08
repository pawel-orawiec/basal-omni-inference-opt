"""Gate B5: every number in the upstream notes is found in the evidence its line cites.

A line (paragraph, bullet or table row) that states a number must link to at least one file in
this repository. Each number must then appear in one of the linked files, verbatim as text or, for
JSON files, as a value rounded to the digits shown (or the same value as a percentage); the
summary (`artifacts/summary/summary.json`) counts as cited everywhere. Code spans, link targets,
fenced blocks and hardware or version names are not claims and are skipped. The fenced output in
the notes comes from the reproduction scripts, which are run here too.

"Upstream status (checked YYYY-MM-DD)" blocks are also skipped: their numbers are upstream
versions, dates and source line numbers from the upstream check, not measurements of this
repository. Each block must carry its check date and end with the re-check line.
"""

from __future__ import annotations

import importlib.util
import json
import math
import re
from pathlib import Path
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parents[1]
NOTES = [
    ROOT / "docs" / "upstream-pr-notes.md",
    ROOT / "docs" / "upstream" / "trt-edgellm-0.10.0-notes.md",
]
SUMMARY = ROOT / "artifacts" / "summary" / "summary.json"
FENCE = re.compile(r"^```.*?^```", re.S | re.M)
CODE = re.compile(r"`[^`]*`")
LINK = re.compile(r"\]\(([^)\s]+)\)")
STRUCTURAL = re.compile(
    r"^#+ \d+\.|Bug \d|RTX 3090|Orin NX 16 GB|SM 8\.6|JetPack 6\.2|Gemma 4|\b[CB] = \d+(?: / \d+)*"
)
NUMBER = re.compile(r"(?<![\w.#/+-])[-−]?\d[\d,]*(?:\.\d+)?(?:e-?\d+)?(?![\w-]|\.\d)")


def numbers(text: str) -> list[str]:
    return [n.rstrip(",") for n in NUMBER.findall(STRUCTURAL.sub(" ", text))]


STATUS_HEAD = re.compile(r"^#+ Upstream status \(checked \d{4}-\d{2}-\d{2}\)$")
STATUS_END = "- Re-check before publishing if older than 30 days."


def without_status_blocks(text: str) -> list[str]:
    """Lines of `text` outside "Upstream status" blocks (heading to the re-check line)."""
    out, inside = [], False
    for line in text.splitlines():
        if STATUS_HEAD.match(line):
            inside = True
            continue
        if inside:
            if line == STATUS_END:
                inside = False
                continue
            if not line.startswith("#"):
                continue
            inside = False
        out.append(line)
    return out


def claims(note: Path) -> list[tuple[str, list[Path], list[str]]]:
    out = []
    for line in without_status_blocks(FENCE.sub("", note.read_text())):
        targets = [(note.parent / t.split("#")[0]).resolve() for t in LINK.findall(line)]
        stated = numbers(LINK.sub("](x)", CODE.sub(" ", line)))
        if stated:
            out.append((line, [t for t in targets if t.is_file()], stated))
    return out


def json_values(value: Any) -> list[float]:
    if isinstance(value, bool):
        return []
    if isinstance(value, (int, float)):
        return [float(value)]
    if isinstance(value, dict):
        return [v for item in value.values() for v in json_values(item)]
    if isinstance(value, list):
        return [v for item in value for v in json_values(item)]
    return []


def found(number: str, files: list[Path]) -> bool:
    plain = number.replace(",", "").replace("−", "-")
    digits = len(plain.split(".")[1].split("e")[0]) if "." in plain else 0
    value = float(plain)
    for path in files:
        text = path.read_text()
        if re.search(rf"(?<![\d.]){re.escape(number)}(?!\d)", text):
            return True
        if path.suffix != ".json":
            continue
        for v in json_values(json.loads(text)):
            for candidate in (v, 100 * v):
                if "e" in plain:
                    if math.isclose(candidate, value, rel_tol=0.05):
                        return True
                elif abs(candidate - value) <= 0.5 * 10**-digits + 1e-12:
                    return True
    return False


CASES = [(note.name, line, files, stated) for note in NOTES for line, files, stated in claims(note)]


def test_notes_state_numbers() -> None:
    assert len(CASES) > 20


@pytest.mark.parametrize(("note", "line", "files", "stated"), CASES)
def test_every_number_is_in_cited_evidence(
    note: str, line: str, files: list[Path], stated: list[str]
) -> None:
    assert files, f"{note}: a line with numbers cites no evidence file: {line[:100]}"
    missing = [n for n in stated if not found(n, [*files, SUMMARY])]
    assert not missing, f"{note}: {missing} not in {[str(f.relative_to(ROOT)) for f in files]}"


def test_notes_are_drafts() -> None:
    for note in NOTES:
        assert "**Status: draft, not sent.**" in note.read_text()


def load(name: str) -> Any:
    path = ROOT / "docs" / "upstream" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_bpe_reproduction_shows_the_bug_and_the_fix() -> None:
    repro = load("bpe_merge_priority_repro")
    assert repro.encode("abcd", fixed=False) == ["a", "bc", "d"]
    assert repro.encode("abcd", fixed=True) == ["abc", "d"]
    note = NOTES[1].read_text()
    assert "0.10.0 : ['a', 'bc', 'd']" in note and "patched: ['abc', 'd']" in note


@pytest.mark.parametrize("note", NOTES, ids=lambda p: p.name)
def test_status_blocks_are_dated_and_closed(note: Path) -> None:
    lines = note.read_text().splitlines()
    heads = [i for i, line in enumerate(lines) if "Upstream status" in line]
    assert heads, f"{note.name}: no upstream-status block"
    for i in heads:
        assert STATUS_HEAD.match(lines[i]), f"{note.name}: undated status heading: {lines[i]}"
        rest = lines[i + 1 :]
        end = next((j for j, line in enumerate(rest) if line.startswith("#")), len(rest))
        assert STATUS_END in rest[:end], f"{note.name}: status block without the re-check line"


def test_status_blocks_hide_only_themselves() -> None:
    text = "\n".join(
        [
            "Kept 1.5",
            "### Upstream status (checked 2026-12-07)",
            "- Newest release 0.12.1",
            STATUS_END,
            "Kept 2.5",
            "## Next section 3.5",
        ]
    )
    assert without_status_blocks(text) == ["Kept 1.5", "Kept 2.5", "## Next section 3.5"]
