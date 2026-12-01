"""Gate B5: every number in the upstream notes is found in the evidence its line cites.

A line (paragraph, bullet or table row) that states a number must link to at least one file in
this repository. Each number must then appear in one of the linked files, verbatim as text or, for
JSON files, as a value rounded to the digits shown (or the same value as a percentage); the
summary (`artifacts/summary/summary.json`) counts as cited everywhere. Code spans, link targets,
fenced blocks and hardware or version names are not claims and are skipped. The fenced output in
the notes comes from the reproduction scripts, which are run here too.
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


def claims(note: Path) -> list[tuple[str, list[Path], list[str]]]:
    out = []
    for line in FENCE.sub("", note.read_text()).splitlines():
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
