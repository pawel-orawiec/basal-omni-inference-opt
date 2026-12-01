"""Regression tests for the defects confirmed by the pre-publication review.

Each test uses the concrete input from `docs/reviews/2026-12-sol-review.md` that the code accepted
before its fix. None of the fixes changes a recorded value; the tests on committed evidence show
that every committed record still passes the stricter checks.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import math
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from basal_opt.eval import guards
from basal_opt.eval.parity_rule import judge

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "benchmarks/scripts"))

import b3_rows  # noqa: E402
import compare_regeneration as regen  # noqa: E402

PINNED_MANIFEST = "8120abfe2624d9399dfed691ea556ed94fba6ece4f19f4d2122a433e6d94bc61"


# --- limits are exact at the boundary (A1-07, A3-07)


def test_exact_one_point_loss_fails_the_strict_b3_criterion() -> None:
    change_pp = 100 * (594 / 800 - 602 / 800)  # exactly -1 pp, computed as -0.99999999999998...
    assert change_pp > -1.0  # the old comparison passed it
    assert not guards.above(change_pp, -1.0)
    assert not guards.above(100 * (590 / 800 - 602 / 800), -1.5)  # B4: exactly -1.5 pp
    assert guards.above(100 * (595 / 800 - 602 / 800), -1.0)


def test_exact_one_point_lower_bound_passes_the_inclusive_b2_rule() -> None:
    lower = (604 / 800) - (612 / 800)  # -0.01 exactly, computed as -0.010000000000000009
    assert lower < -0.01
    rule = judge(
        {"rmse_centered": 0.0, "kl_mean": 0.0, "kl_p99": 0.0, "max_abs_centered": 0.0},
        (lower, 0.0),
        0.0,
    )
    assert rule["checks"]["top1_change_ci_lower"]["passed"]
    assert rule["checks"]["top1_change_ci_lower"]["value"] == lower  # recorded value unchanged
    assert not guards.at_least(-0.0101, -0.01)


# --- image-prep parity (A5-02, A5-04)


def test_nan_error_is_never_dropped_from_the_running_maximum() -> None:
    assert max(0.0, math.nan) == 0.0  # the old accumulation kept the finite value
    assert guards.worst(0.0, math.nan) == math.inf
    assert guards.worst(math.nan, 0.0) == math.inf
    assert guards.worst(0.5, 0.25) == 0.5


def test_image_bytes_must_match_their_locked_hash(tmp_path: Path) -> None:
    image = tmp_path / "x.png"
    image.write_bytes(b"black")
    locked = hashlib.sha256(b"black").hexdigest()
    assert guards.verified_bytes(image, locked) == b"black"
    image.write_bytes(b"white")  # replaced at the same path
    with pytest.raises(ValueError, match="locked"):
        guards.verified_bytes(image, locked)


# --- engine alignment and checkpoint identity (A3-03, A3-06, A2-05)


def test_reversed_option_ids_are_refused() -> None:
    guards.same_option_ids([101, 102], [101, 102], "same")
    with pytest.raises(ValueError, match="option token IDs differ"):
        guards.same_option_ids([102, 101], [101, 102], "reversed")


def test_committed_gptq_build_passes_and_another_base_or_selection_fails() -> None:
    build = json.loads((ROOT / "artifacts/b2/w4a16_build_gptq.json").read_text())
    selection = json.loads((ROOT / "artifacts/b2/w4a16_calibration.json").read_text())
    guards.same_base_snapshot(build, PINNED_MANIFEST)
    guards.selection_matches_build(selection, build)
    with pytest.raises(ValueError, match="another base snapshot"):
        guards.same_base_snapshot(build, "0" * 64)
    reseeded = {**selection, "inputs_file_sha256": "0" * 64}  # a manifest from another split seed
    with pytest.raises(ValueError, match="not the one"):
        guards.selection_matches_build(reseeded, build)
    overlapping = {
        **selection,
        "selection_sample_ids": [
            *selection["selection_sample_ids"],
            selection["calibration_sample_ids"][0],
        ],
    }
    with pytest.raises(ValueError, match="overlap"):
        guards.selection_matches_build(overlapping, build)


# --- pinned stock calibration (A2-03, A3-05)


def _snapshot(folder: Path, calibration: bytes) -> str:
    folder.mkdir()
    (folder / "CALIBRATION.json").write_bytes(calibration)
    digest = hashlib.sha256(calibration).hexdigest()
    (folder / "SHA256SUMS").write_text(f"{digest}  CALIBRATION.json\n")
    return hashlib.sha256((folder / "SHA256SUMS").read_bytes()).hexdigest()


def test_stock_calibration_must_be_the_pinned_file(tmp_path: Path) -> None:
    manifest = _snapshot(tmp_path / "pinned", b'{"t": 1.139}')
    assert guards.pinned_file(tmp_path / "pinned", "CALIBRATION.json", manifest).is_file()
    (tmp_path / "pinned" / "CALIBRATION.json").write_bytes(
        b'{"t": 10.0}'
    )  # schema-valid substitute
    with pytest.raises(ValueError, match="pinned snapshot"):
        guards.pinned_file(tmp_path / "pinned", "CALIBRATION.json", manifest)
    other = _snapshot(tmp_path / "other", b'{"t": 10.0}')  # a self-consistent other snapshot
    with pytest.raises(ValueError, match="pinned checksum manifest"):
        guards.pinned_file(tmp_path / "other", "CALIBRATION.json", manifest)
    assert other != manifest


# --- B3 inputs (A1-05, A1-06, A2-04)


@pytest.fixture
def in_root(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(ROOT)  # b3_rows uses repository-relative paths, like the scripts


@pytest.mark.usefixtures("in_root")
def test_every_committed_score_source_has_frozen_provenance() -> None:
    for row in b3_rows.ROWS:
        for split in ("cal_fit", "val_eval"):
            b3_rows.source(row, split)


@pytest.mark.usefixtures("in_root")
def test_a_collection_carrying_the_val_eval_digest_is_refused_as_cal_fit() -> None:
    artifact = Path("artifacts/b3/e2_cal_fit_collection.json")
    record = json.loads(artifact.read_text())
    lock = json.loads(b3_rows.V2_LOCK.read_text())["splits"]
    leaked = {**record, "split_records_sha256": lock["val_eval"]["records_sha256"]}
    with pytest.raises(ValueError, match="another split"):
        b3_rows.frozen_provenance(artifact, leaked, "cal_fit")


@pytest.mark.usefixtures("in_root")
def test_refit_records_are_bound_to_their_row_split_and_stock_file() -> None:
    stock = json.loads(Path("artifacts/b3/e2_refit.json").read_text())["stock_calibration_sha256"]
    for row in b3_rows.ROWS:
        b3_rows.refit_record(row, stock)
    with pytest.raises(ValueError, match="stock calibration"):
        b3_rows.refit_record("e2", "0" * 64)


@pytest.mark.usefixtures("in_root")
def test_a_swapped_refit_is_refused(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    # E2-ple-int8's calibration and refit record placed under E2's names, as in the review probe.
    stock = json.loads(Path("artifacts/b3/e2_refit.json").read_text())["stock_calibration_sha256"]
    other = b3_rows.ROWS["e2-ple-int8"]
    (tmp_path / "calibration").mkdir()
    (tmp_path / "calibration" / "CALIBRATION.e2.json").write_bytes(
        (other.calibrations / "CALIBRATION.e2-ple-int8.json").read_bytes()
    )
    record = json.loads((other.artifacts / "e2-ple-int8_refit.json").read_text())
    (tmp_path / "e2_refit.json").write_text(json.dumps(record))
    swapped = dataclasses.replace(b3_rows.ROWS["e2"], artifacts=tmp_path)
    monkeypatch.setitem(b3_rows.ROWS, "e2", swapped)
    with pytest.raises(ValueError, match="engine row"):
        b3_rows.refit_record("e2", stock)


def test_a_collection_that_differs_from_b2_blocks_scoring() -> None:
    b3_rows.require_reproduced("e2", {"identical": True})
    b3_rows.require_reproduced("e0", None)
    with pytest.raises(ValueError, match="differs from its B2 archive"):
        b3_rows.require_reproduced("e2", {"identical": False, "max_abs_difference": 0.125})


# --- regeneration comparator (A4-03, A4-04, A4-05, A4-06)


def _kinds(old: Any, new: Any, regenerated: frozenset[str] = frozenset()) -> list[str]:
    out: list[dict[str, Any]] = []
    regen.json_differences(old, new, "", out, regenerated)
    return [d["kind"] for d in out]


def test_a_deleted_measurement_is_a_value_change() -> None:
    old = {"quality": {"accuracy": 0.75875, "ece": 0.04}}
    assert _kinds(old, {"quality": {"ece": 0.04}}) == ["value"]
    assert _kinds({"a": 1}, {"a": 1, "scores_platform": "x"}) == ["structural"]


def test_signed_and_all_digit_changes_in_text_are_value_changes() -> None:
    before = "interval [-1.25, +1.00] pp"
    assert regen.text_differences(before, "interval [-1.25, -1.00] pp")[0]["kind"] == "value"
    peak = "peak `7986507264` bytes"
    assert regen.text_differences(peak, "peak `21355727872` bytes")[0]["kind"] == "value"
    commit = "Generator commit `b16c1b5db61abc784`"
    assert regen.text_differences(commit, "Generator commit `d5cf7d9b826c733e4`")[0]["kind"] == (
        "provenance"
    )


def test_only_checksums_of_regenerated_inputs_are_exempt() -> None:
    old = {"sources": {"jetson": {"path": "build/b4/x.npz", "sha256": "a" * 64}}}
    new = {"sources": {"jetson": {"path": "build/b4/x.npz", "sha256": "0" * 64}}}
    assert _kinds(old, new) == ["value"]
    summary_old = {"sources": {"artifacts/b3/e0_val_eval.json": {"sha256": "a" * 64}}}
    summary_new = {"sources": {"artifacts/b3/e0_val_eval.json": {"sha256": "b" * 64}}}
    regenerated = frozenset({"artifacts/b3/e0_val_eval.json"})
    assert _kinds(summary_old, summary_new, regenerated) == ["regenerated_input_checksum"]
    assert _kinds(summary_old, summary_new) == ["value"]


def test_the_committed_b5_verdict_holds_under_the_fixed_rules() -> None:
    record = json.loads((ROOT / "artifacts/b5/fresh_clone_regeneration.json").read_text())
    regenerated = frozenset(record["files"])
    for rel, entry in record["files"].items():
        for diff in entry["differences"]:
            if "line" in diff:
                kind = regen.text_differences(diff["committed"], diff["regenerated"])[0]["kind"]
            else:
                out: list[dict[str, Any]] = []
                path = diff["path"]
                source = None
                if ".sources." in path:
                    source = path.split(".sources.", 1)[1].rsplit(".sha256", 1)[0]
                regen.json_differences(
                    diff["committed"], diff["regenerated"], path, out, regenerated, source
                )
                kind = out[0]["kind"]
            assert kind == diff["kind"] != "value", (rel, diff)


def _git(repo: Path, *args: str) -> str:
    return subprocess.run(
        ["git", "-C", str(repo), *args], check=True, capture_output=True, text=True
    ).stdout


def test_a_staged_change_is_still_compared(tmp_path: Path) -> None:
    repo = tmp_path / "clone"
    repo.mkdir()
    _git(repo, "init", "-q")
    (repo / "score.json").write_text('{"accuracy": 0.76}\n')
    _git(repo, "add", "score.json")
    _git(repo, "-c", "user.name=t", "-c", "user.email=t@example.invalid", "commit", "-qm", "x")
    (repo / "score.json").write_text('{"accuracy": 0.70}\n')
    _git(repo, "add", "score.json")  # staged: the working tree now equals the index
    out = tmp_path / "out.json"
    run = subprocess.run(
        [
            sys.executable,
            str(ROOT / "benchmarks/scripts/compare_regeneration.py"),
            "--clone",
            str(repo),
            "--output",
            str(out),
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
    )
    assert run.returncode == 1, run.stdout + run.stderr
    assert json.loads(out.read_text())["files_with_value_differences"] == ["score.json"]


# --- summary provenance comes from --root (A4-09)


def test_report_git_provenance_follows_the_root(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from basal_opt import cli

    repo = tmp_path / "repo"
    repo.mkdir()
    _git(repo, "init", "-q")
    _git(
        repo,
        "-c",
        "user.name=t",
        "-c",
        "user.email=t@example.invalid",
        "commit",
        "-qm",
        "x",
        "--allow-empty",
    )
    monkeypatch.chdir(tmp_path)  # not a Git checkout
    assert cli._git(repo, "rev-parse", "HEAD") == _git(repo, "rev-parse", "HEAD").strip()
