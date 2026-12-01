"""Gate B5 summary: built only from committed B0-B4 evidence, and the committed copy is current."""

from __future__ import annotations

import json
import statistics
from pathlib import Path
from typing import Any

import pytest

from basal_opt.report.markdown import report_md
from basal_opt.report.plots import calibration_svg, throughput_svg
from basal_opt.report.summary import CONFIGS, _server_case, build

ROOT = Path(__file__).resolve().parents[1]
SUMMARY = ROOT / "artifacts" / "summary"
PROVENANCE = ("git_commit", "git_dirty", "timestamp_utc", "command", "sources")


@pytest.fixture(scope="module")
def built() -> dict[str, Any]:
    summary, sources = build(ROOT)
    return {"summary": summary, "sources": sources.records}


def test_rows_points_and_platforms(built: dict[str, Any]) -> None:
    configs = {c["id"]: c for c in built["summary"]["configurations"]}
    assert set(configs) == {"e0", "e0d", "e1", "e2", "e2-ple-offload", "e2-ple-int8", "jetson"}
    for c in configs.values():
        expected = [1, 4] if c["axis"] == "batch" else [1, 8, 32]
        assert [p[c["axis"]] for p in c["points"]] == expected
    assert configs["jetson"]["platform"] == "jetson_edge_verified"
    assert configs["jetson"]["power_mode"] == "40W"
    assert configs["jetson"]["timing_method"] == "direct_runtime_call"
    assert {c["platform"] for k, c in configs.items() if k != "jetson"} == {"rtx3090_server"}
    assert built["summary"]["platform"] == "aggregate"


def test_sources_are_committed_gate_evidence(built: dict[str, Any]) -> None:
    for rel in built["sources"]:
        assert rel.split("/")[:2][0] == "artifacts"
        assert rel.split("/")[1] in {"b0", "b1", "b2", "b3", "b4"}, rel


def test_median_of_three_runs(built: dict[str, Any]) -> None:
    config = next(c for c in CONFIGS if c.id == "e0d")
    runs = [json.loads((ROOT / rel).read_text()) for rel in config.timing[1]]
    expected = statistics.median(_server_case(r, 1)["p50_ms"] for r in runs)
    e0d = next(c for c in built["summary"]["configurations"] if c["id"] == "e0d")
    assert e0d["points"][0]["timing"]["runs"] == 3
    assert e0d["points"][0]["timing"]["p50_ms"] == expected


def test_missing_measurement_is_not_filled(built: dict[str, Any]) -> None:
    offload = next(c for c in built["summary"]["configurations"] if c["id"] == "e2-ple-offload")
    assert offload["quality"]["refit"] is None
    record = {**built["summary"], "git_commit": "x", "git_dirty": False}
    rows = [
        line
        for line in report_md(record, built["sources"]).splitlines()
        if line.startswith(f"| {offload['label']} |")
    ]
    assert len(rows) == 3 and all(row.endswith("| not measured |") for row in rows)


def _keys(value: Any) -> set[str]:
    if isinstance(value, dict):
        return set(value) | {k for v in value.values() for k in _keys(v)}
    if isinstance(value, list):
        return {k for v in value for k in _keys(v)}
    return set()


def test_no_cross_platform_ratio(built: dict[str, Any]) -> None:
    keys = _keys(built["summary"])
    banned = {"ratio", "speedup"}  # speed ratios; quality deltas against E0 are allowed
    assert not {k for k in keys if banned & set(k.split("_"))}


def test_committed_summary_is_current(built: dict[str, Any]) -> None:
    committed = json.loads((SUMMARY / "summary.json").read_text())
    assert {k: v for k, v in committed.items() if k not in PROVENANCE} == built["summary"]
    assert committed["sources"] == built["sources"]
    assert committed["git_dirty"] is False
    assert (SUMMARY / "report.md").read_text() == report_md(committed, committed["sources"])
    assert (SUMMARY / "plots" / "throughput.svg").read_text() == throughput_svg(committed)
    assert (SUMMARY / "plots" / "calibration.svg").read_text() == calibration_svg(committed)


def test_missing_case_is_an_error() -> None:
    with pytest.raises(ValueError):
        _server_case({"cases": [{"concurrency": 1, "batch_size": 1}]}, 8)
