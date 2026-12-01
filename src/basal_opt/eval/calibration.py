"""Stock format-2 basal temperatures and per-primitive confidence thresholds."""

from __future__ import annotations

import json
from dataclasses import dataclass
from math import isfinite
from pathlib import Path


def _object(value: object, field: str) -> dict[str, object]:
    if not isinstance(value, dict) or any(not isinstance(key, str) for key in value):
        raise ValueError(f"{field} must be an object")
    return dict(value)


def _number(value: object, field: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not isfinite(value):
        raise ValueError(f"{field} must be finite and numeric")
    return float(value)


def _temperature(value: object, field: str) -> float:
    temperature = _number(value, field)
    if temperature <= 0:
        raise ValueError(f"{field} must be positive")
    return temperature


def _primitive(decision_type: str) -> str:
    return "noul" if decision_type == "yes/no" else decision_type


@dataclass(frozen=True)
class StockCalibration:
    temperatures: dict[str, float]
    bucket_temperatures: dict[str, dict[tuple[int, int], float]]
    thresholds: dict[float, dict[str, float | None]]

    @classmethod
    def load(cls, path: Path, engine: str = "eager") -> StockCalibration:
        """A format-2, one-order calibration file for `engine` (the stock file is `eager`)."""
        data = _object(json.loads(path.read_text(encoding="utf-8")), "calibration")
        fitted = data.get("fitted_on")
        orders = fitted.get("orders") if isinstance(fitted, dict) else None
        if data.get("prompt") != 2 or data.get("orders", orders) != 1:
            raise ValueError("expected a format-2, one-order calibration")
        if data.get("engine") != engine:
            raise ValueError(
                f"expected a calibration for engine {engine}, got {data.get('engine')}"
            )
        temperatures = {
            name: _temperature(value, name)
            for name, value in _object(data["temperature_per_prim"], "temperature_per_prim").items()
        }
        buckets: dict[str, dict[tuple[int, int], float]] = {}
        for name, values in _object(
            data["temperature_per_bucket"], "temperature_per_bucket"
        ).items():
            limits: dict[tuple[int, int], float] = {}
            for spec, value in _object(values, name).items():
                low, high = (int(bound) for bound in spec.split("-"))
                if not 2 <= low <= high <= 255 or any(
                    low <= end and start <= high for start, end in limits
                ):
                    raise ValueError(f"invalid or overlapping calibration bucket {name}/{spec}")
                limits[low, high] = _temperature(value, f"{name}/{spec}")
            buckets[name] = limits

        thresholds: dict[float, dict[str, float | None]] = {}
        entries = _object(data["thresholds"], "thresholds")
        for alpha in (0.01, 0.05):
            entry = _object(entries.get(str(alpha), {}), str(alpha))
            thresholds[alpha] = {}
            for name, payload in _object(entry.get("per_type", {}), "per_type").items():
                confidence = _object(payload, name).get("confidence")
                cutoff = None if confidence is None else _number(confidence, f"{alpha}/{name}")
                if cutoff is not None and not 0 <= cutoff <= 1:
                    raise ValueError(f"invalid confidence threshold {alpha}/{name}")
                thresholds[alpha][name] = cutoff
        return cls(temperatures, buckets, thresholds)

    def temperature(self, decision_type: str, option_count: int) -> float:
        name = _primitive(decision_type)
        for (low, high), temperature in self.bucket_temperatures.get(name, {}).items():
            if low <= option_count <= high:
                return temperature
        return self.temperatures.get(name, 1.0)

    def triage_thresholds(self, decision_types: set[str]) -> dict[float, dict[str, float | None]]:
        return {
            alpha: {name: values.get(_primitive(name)) for name in decision_types}
            for alpha, values in self.thresholds.items()
        }
