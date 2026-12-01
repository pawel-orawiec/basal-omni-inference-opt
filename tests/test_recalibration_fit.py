"""Fitting and threshold math of the B3 refit (upstream `basal.calibrate`), on synthetic data.

Needs the server environment (pinned basal); skipped in the CPU-only development environment.
"""

import math

import numpy as np
import pytest

from basal_opt.eval.recalibration import upstream_rows
from basal_opt.runners.base import DecisionSample

calibrate = pytest.importorskip("basal.calibrate")


def synthetic(
    count: int, temperature: float, seed: int = 0
) -> tuple[list[DecisionSample], list[tuple[float, ...]]]:
    """Yes/no decisions whose labels follow softmax(logits / temperature)."""
    rng = np.random.default_rng(seed)
    samples: list[DecisionSample] = []
    scores: list[tuple[float, ...]] = []
    for i in range(count):
        logits = rng.normal(0.0, 3.0, size=2)
        shifted = np.exp(logits / temperature - np.max(logits / temperature))
        gold = int(rng.random() >= shifted[0] / shifted.sum())
        samples.append(
            {
                "sample_id": f"s{i}",
                "split": "cal_fit",
                "source_group_id": f"g{i}",
                "decision_type": "yes/no",
                "state_text": "",
                "question": f"q{i % 3}",
                "options": ["yes", "no"],
                "ground_truth_index": gold,
                "image_relpath": "",
                "image_sha256": "",
                "image_width": 1,
                "image_height": 1,
                "image_format": "PNG",
                "source_name": "",
                "source_license": "CC0-1.0",
            }
        )
        scores.append(tuple(float(x) for x in logits))
    return samples, scores


def test_temperature_is_recovered() -> None:
    samples, scores = synthetic(4000, temperature=2.0)
    fitted = calibrate.fit_temperature(upstream_rows(samples, scores))
    assert fitted == pytest.approx(2.0, rel=0.08)


def test_clopper_pearson_sample_sizes() -> None:
    # zero errors: the fewest accepted decisions whose one-sided 95% upper bound meets the target
    assert calibrate.accepted_needed(0.01, 0) == 299
    assert calibrate.accepted_needed(0.05, 0) == 59
    assert calibrate.accepted_needed(0.01, 1) == 473
    assert calibrate.accepted_needed(0.05, 1) == 93
    assert calibrate.cp_upper(0, 299) <= 0.01 < calibrate.cp_upper(0, 298)
    assert calibrate.cp_upper(0, 299) == pytest.approx(1 - 0.05 ** (1 / 299), abs=1e-9)


def test_end_to_end_fit_writes_the_stock_schema() -> None:
    samples, scores = synthetic(1500, temperature=1.0, seed=1)
    cal, report = calibrate.fit(upstream_rows(samples, scores), {}, (0.01, 0.05), fmt=2)
    assert cal["prompt"] == 2
    assert math.isclose(cal["temperature_per_prim"]["noul"], 1.0, rel_tol=0.15)
    assert report["n_fit"] + report["n_cert"] == 1500
    entry = cal["thresholds"]["0.05"]["per_type"]["noul"]
    assert entry["confidence"] is not None and entry["cert_error"] <= 0.05 + 0.03
