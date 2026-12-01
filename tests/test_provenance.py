"""Recorded command lines carry no home folder (owner decision after B5)."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

from basal_opt.common.provenance import command_line, portable


def test_home_becomes_tilde() -> None:
    home = str(Path.home())
    assert portable(f"{home}/venv/bin/python run.py --x {home}/data") == (
        "~/venv/bin/python run.py --x ~/data"
    )
    assert portable("relative/path --y /opt/tool") == "relative/path --y /opt/tool"


def test_command_line_is_quoted_and_portable(monkeypatch: pytest.MonkeyPatch) -> None:
    home = str(Path.home())
    monkeypatch.setattr(sys, "executable", f"{home}/venv/bin/python")
    line = command_line(["script.py", "--out", f"{home}/a b.json"])
    assert line == "~/venv/bin/python script.py --out '~/a b.json'"


def test_every_recorder_uses_the_helper() -> None:
    root = Path(__file__).resolve().parents[1]
    raw = [
        str(p.relative_to(root))
        for folder in ("benchmarks", "profiling", "src")
        for p in (root / folder).rglob("*.py")
        if "sys.executable, *sys.argv" in p.read_text() and p.name != "provenance.py"
    ]
    assert not raw, f"record the command with basal_opt.common.provenance.command_line: {raw}"
