"""W4A16 calibration and recipe-selection samples come from `cal_fit` only (invariant 1)."""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "artifacts/b2/w4a16_calibration.json"
LOCK = ROOT / "benchmarks/frozen/basal-mm-v2.lock.json"


def stems(split: dict[str, object]) -> set[str]:
    images = split["images"]
    assert isinstance(images, dict)
    return {Path(relative).stem for relative in images}


def test_w4a16_samples_are_a_disjoint_partition_of_cal_fit() -> None:
    manifest = json.loads(MANIFEST.read_bytes())
    lock = json.loads(LOCK.read_bytes())
    assert manifest["source_split"] == "cal_fit"
    assert manifest["dataset"]["name"] == "basal-mm-v2"
    calibration = manifest["calibration_sample_ids"]
    selection = manifest["selection_sample_ids"]
    assert len(calibration) == len(set(calibration)) == 256
    assert len(selection) == len(set(selection))
    assert not set(calibration) & set(selection)
    cal_fit = stems(lock["splits"]["cal_fit"])
    assert set(calibration) | set(selection) == cal_fit
    assert not (set(calibration) | set(selection)) & stems(lock["splits"]["val_eval"])
    assert sum(manifest["calibration_counts"].values()) == 256
    assert set(manifest["calibration_counts"]) == set(lock["splits"]["cal_fit"]["decision_types"])
