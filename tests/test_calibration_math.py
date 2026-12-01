import json
from math import log
from pathlib import Path

import pytest

from basal_opt.eval.calibration import StockCalibration
from basal_opt.eval.metrics import Decision, bootstrap, parity, quality, stratified_quality


def binary(confidence: float, correct: bool) -> Decision:
    return Decision(
        "yes/no", ("yes", "no"), int(not correct), (log(confidence), log(1 - confidence))
    )


def test_uniform_and_adaptive_ece() -> None:
    perfect = [binary(0.5, i % 2 == 0) for i in range(30)]
    overconfident = [binary(0.9, i % 2 == 0) for i in range(30)]
    calibrated = quality(perfect)
    miscalibrated = quality(overconfident)
    assert calibrated.ece_uniform < 1e-12
    assert calibrated.ece_adaptive < 1e-12
    assert miscalibrated.ece_uniform == pytest.approx(0.4, abs=1e-9)
    assert miscalibrated.ece_adaptive == pytest.approx(0.4, abs=1e-9)


def test_brier_and_nll_with_mixed_option_counts() -> None:
    counts = [2, 4, 16]
    rows = [Decision("choice", tuple(map(str, range(k))), 0, (0.0,) * k) for k in counts]
    result = quality(rows)
    assert result.brier == pytest.approx(sum(1 - 1 / k for k in counts) / 3)
    assert result.nll == pytest.approx(sum(map(log, counts)) / 3)
    assert result.accuracy == 1
    assert stratified_quality(rows)["type/choice/11-26"].nll == pytest.approx(log(16))


def test_aurc_and_triage() -> None:
    rows = [binary(0.9, True), binary(0.8, True), binary(0.7, False), binary(0.6, False)]
    result = quality(rows, {0.05: {"yes/no": 0.65}, 0.01: {"yes/no": None}})
    assert result.aurc == pytest.approx((1 / 3 + 1 / 2) / 4)
    assert result.risk_coverage[-1] == (1.0, 0.5)
    assert result.aurc < quality([binary(0.95, False), *rows[:3]]).aurc
    assert result.triage[0.05].coverage == 0.75
    assert result.triage[0.05].empirical_error == pytest.approx(1 / 3)
    assert result.triage[0.05].violation == pytest.approx(1 / 3 - 0.05)
    assert result.triage[0.01].coverage == 0
    assert result.triage[0.01].empirical_error is None


def test_parity_shift_invariance() -> None:
    reference = Decision("choice", ("A", "B"), 0, (3, -2))
    candidate = Decision("choice", ("A", "B"), 0, (13, 8))
    report = parity([reference], [candidate])
    assert report["max_abs_raw"] == report["rmse_raw"] == 10
    assert report["max_abs_centered"] == report["rmse_centered"] == 0
    assert report["kl_mean"] == report["kl_p99"] == report["top1_flip_rate"] == 0


def test_bootstrap_preserves_pairs() -> None:
    pairs = [(1, 4), (20, 23), (-4, -1)]

    def measure(
        rows: list[tuple[int, int]] | tuple[tuple[int, int], ...],
    ) -> dict[str, float | None]:
        return {"delta": sum(b - a for a, b in rows) / len(rows), "undefined": None}

    assert bootstrap(pairs, lambda rows: measure(list(rows))) == {
        "delta": (3.0, 3.0),
        "undefined": None,
    }


def test_stock_calibration_uses_type_and_bucket(tmp_path: Path) -> None:
    path = tmp_path / "CALIBRATION.json"
    path.write_text(
        json.dumps(
            {
                "prompt": 2,
                "orders": 1,
                "engine": "eager",
                "temperature_per_prim": {"choice": 1.1, "noul": 1.2},
                "temperature_per_bucket": {"choice": {"11-26": 0.9}},
                "thresholds": {
                    "0.01": {
                        "confidence": 0.8,
                        "per_type": {
                            "noul": {"confidence": 0.95},
                            "score": {"confidence": None},
                        },
                    }
                },
            }
        )
    )
    stock = StockCalibration.load(path)
    assert stock.temperature("choice", 16) == 0.9
    assert stock.temperature("choice", 2) == 1.1
    assert stock.temperature("yes/no", 2) == 1.2
    assert stock.triage_thresholds({"yes/no", "score", "choice"})[0.01] == {
        "yes/no": 0.95,
        "score": None,
        "choice": None,
    }


def test_calibration_engine_must_match(tmp_path: Path) -> None:
    path = tmp_path / "CALIBRATION.vllm.json"
    path.write_text(
        json.dumps(
            {
                "prompt": 2,
                "engine": "vllm",
                "fitted_on": {"orders": 1},
                "temperature_per_prim": {"noul": 1.5},
                "temperature_per_bucket": {},
                "thresholds": {},
            }
        )
    )
    with pytest.raises(ValueError, match="engine"):
        StockCalibration.load(path)
    assert StockCalibration.load(path, engine="vllm").temperature("yes/no", 2) == 1.5
