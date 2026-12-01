"""B0 metrics for closed option sets of varying cardinality."""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import TypeVar

import numpy as np
import numpy.typing as npt

FloatArray = npt.NDArray[np.float64]
Metric = float | None
T = TypeVar("T")


def _log_softmax(logits: Sequence[float], temperature: float) -> FloatArray:
    values = np.asarray(logits, dtype=np.float64)
    if values.ndim != 1 or len(values) < 2 or not np.all(np.isfinite(values)):
        raise ValueError("expected at least two finite option logits")
    if not np.isfinite(temperature) or temperature <= 0:
        raise ValueError("temperature must be finite and positive")
    shifted = (values - np.max(values)) / temperature
    return np.asarray(shifted - np.log(np.exp(shifted).sum()), dtype=np.float64)


@dataclass(frozen=True)
class Decision:
    decision_type: str
    options: tuple[str, ...]
    target: int
    logits: tuple[float, ...]
    temperature: float = 1.0

    def log_probabilities(self) -> FloatArray:
        if len(self.options) != len(self.logits) or len(set(self.options)) != len(self.options):
            raise ValueError("each distinct option must have one logit")
        if not 0 <= self.target < len(self.options):
            raise ValueError("target is outside the option set")
        return _log_softmax(self.logits, self.temperature)


@dataclass(frozen=True)
class Triage:
    accepted: int
    coverage: float
    empirical_error: Metric
    violation: Metric


def _ece(confidence: FloatArray, correct: FloatArray, *, adaptive: bool) -> float:
    if adaptive:
        groups = np.array_split(np.argsort(confidence, kind="stable"), 15)
    else:
        assignments = np.searchsorted(np.arange(1, 16) / 15, confidence, side="left")
        groups = [np.flatnonzero(assignments == bound) for bound in range(15)]
    return float(
        sum(abs((correct[indices] - confidence[indices]).sum()) for indices in groups)
        / len(correct)
    )


def _macro_f1(rows: Sequence[Decision], predictions: Sequence[int]) -> float:
    actual: Counter[tuple[str, str]] = Counter()
    predicted: Counter[tuple[str, str]] = Counter()
    hits: Counter[tuple[str, str]] = Counter()
    for row, prediction in zip(rows, predictions, strict=True):
        truth = (row.decision_type, row.options[row.target])
        guess = (row.decision_type, row.options[prediction])
        actual[truth] += 1
        predicted[guess] += 1
        if truth == guess:
            hits[truth] += 1
    classes = actual.keys() | predicted.keys()
    return sum(2 * hits[label] / (actual[label] + predicted[label]) for label in classes) / len(
        classes
    )


@dataclass(frozen=True)
class Quality:
    accuracy: float
    macro_f1: float
    ece_uniform: float
    ece_adaptive: float
    brier: float
    top_confidence_brier: float
    nll: float
    aurc: float
    risk_coverage: tuple[tuple[float, float], ...]
    triage: dict[float, Triage]


def quality(
    rows: Sequence[Decision],
    thresholds: Mapping[float, Mapping[str, Metric]] | None = None,
) -> Quality:
    """Use the supplied primitive threshold for each target error level; missing means defer."""
    if not rows:
        raise ValueError("quality requires at least one decision")
    probabilities = [np.exp(row.log_probabilities()) for row in rows]
    predictions = [int(np.argmax(p)) for p in probabilities]
    confidence = np.array([np.max(p) for p in probabilities])
    correct = np.array([pred == row.target for pred, row in zip(predictions, rows)], dtype=float)
    brier, nll = [], []
    for p, row in zip(probabilities, rows):
        residual = p.copy()
        residual[row.target] -= 1
        brier.append(np.dot(residual, residual))
        nll.append(-np.log(max(p[row.target], 1e-12)))

    descending = np.argsort(-confidence, kind="stable")
    ranks = np.arange(1, len(rows) + 1)
    risk = np.cumsum(1 - correct[descending]) / ranks
    triage = {}
    for alpha, by_type in (thresholds or {}).items():
        if not 0 < alpha < 1 or any(
            cutoff is not None and not 0 <= cutoff <= 1 for cutoff in by_type.values()
        ):
            raise ValueError("invalid triage threshold")
        accepted = [
            index
            for index, row in enumerate(rows)
            if (cutoff := by_type.get(row.decision_type)) is not None
            and confidence[index] >= cutoff
        ]
        error = float(1 - correct[accepted].mean()) if accepted else None
        triage[alpha] = Triage(
            len(accepted),
            len(accepted) / len(rows),
            error,
            max(0.0, error - alpha) if error is not None else None,
        )
    return Quality(
        accuracy=float(correct.mean()),
        macro_f1=_macro_f1(rows, predictions),
        ece_uniform=_ece(confidence, correct, adaptive=False),
        ece_adaptive=_ece(confidence, correct, adaptive=True),
        brier=float(np.mean(brier)),
        top_confidence_brier=float(np.mean((confidence - correct) ** 2)),
        nll=float(np.mean(nll)),
        aurc=float(risk.mean()),
        risk_coverage=tuple((float(c), float(r)) for c, r in zip(ranks / len(rows), risk)),
        triage=triage,
    )


def bucket(option_count: int) -> str:
    for low, high in ((2, 10), (11, 26), (27, 255)):
        if low <= option_count <= high:
            return f"{low}-{high}"
    raise ValueError("expected between 2 and 255 options")


def stratified_quality(
    rows: Sequence[Decision],
    thresholds: Mapping[float, Mapping[str, Metric]] | None = None,
) -> dict[str, Quality]:
    strata: dict[str, list[Decision]] = {"overall": []}
    for row in rows:
        count = bucket(len(row.options))
        for key in (
            "overall",
            f"type/{row.decision_type}",
            f"bucket/{count}",
            f"type/{row.decision_type}/{count}",
        ):
            strata.setdefault(key, []).append(row)
    return {key: quality(group, thresholds) for key, group in strata.items()}


def parity(reference: Sequence[Decision], candidate: Sequence[Decision]) -> dict[str, float]:
    """Score parity of `candidate` against `reference` (KL is reference to candidate).

    `max_abs_raw` and `rmse_raw` are raw score differences. They measure logit error only when
    both sides use the same readout; between logits and log-probabilities (vLLM, Jetson) they
    include each sample's normalization constant. The centered metrics and KL do not.
    """
    if not reference or len(reference) != len(candidate):
        raise ValueError("parity requires aligned, nonempty samples")
    differences, centered, kl = [], [], []
    flips = 0
    for ref, test in zip(reference, candidate, strict=True):
        if (ref.decision_type, ref.options, ref.target) != (
            test.decision_type,
            test.options,
            test.target,
        ):
            raise ValueError("parity requires identical primitives, option order, and targets")
        ref_lp, test_lp = ref.log_probabilities(), test.log_probabilities()
        delta = np.asarray(test.logits) - ref.logits
        differences.append(delta)
        centered.append(delta - delta.mean())
        kl.append(max(0.0, float(np.dot(np.exp(ref_lp), ref_lp - test_lp))))
        flips += int(np.argmax(ref_lp) != np.argmax(test_lp))
    out = {
        "kl_mean": float(np.mean(kl)),
        "kl_p99": float(np.percentile(kl, 99)),
        "top1_flip_rate": flips / len(reference),
    }
    for suffix, residual in (("raw", differences), ("centered", centered)):
        flat = np.concatenate(residual)
        out[f"max_abs_{suffix}"] = float(np.max(np.abs(flat)))
        out[f"rmse_{suffix}"] = float(np.sqrt(np.mean(flat**2)))
    return out


def bootstrap(
    rows: Sequence[T],
    measure: Callable[[Sequence[T]], Mapping[str, Metric]],
) -> dict[str, tuple[float, float] | None]:
    """Percentile intervals. Pass paired records as rows to resample both engines together."""
    if not rows:
        raise ValueError("bootstrap requires at least one row")
    rng = np.random.default_rng(42)
    by_metric: dict[str, list[float]] = {key: [] for key in measure(rows)}
    for _ in range(1_000):
        resample = [rows[i] for i in rng.integers(len(rows), size=len(rows))]
        for key, value in measure(resample).items():
            if value is not None and np.isfinite(value):
                by_metric[key].append(value)
    intervals: dict[str, tuple[float, float] | None] = {}
    for key, values in by_metric.items():
        if values:
            low, high = np.percentile(values, [2.5, 97.5])
            intervals[key] = (float(low), float(high))
        else:
            intervals[key] = None
    return intervals
