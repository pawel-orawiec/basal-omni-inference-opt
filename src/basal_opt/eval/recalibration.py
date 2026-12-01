"""Gate B3 recalibration inputs: `cal_fit` decisions as rows for upstream `basal.calibrate.fit`.

The upstream fitter (the method the stock `CALIBRATION.json` was fitted with) takes one row per
decision: its primitive type, the uncalibrated option probabilities, the gold index and a group
that keeps related decisions on one side of its FIT / CERT split. Only `cal_fit` decisions may
enter a fit; anything else is refused here, before any fitting code sees it.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np

from basal_opt.runners.base import DecisionSample

FIT_SPLIT = "cal_fit"
PRIMITIVES = {"yes/no": "noul", "choice": "choice", "score": "score"}


def option_probabilities(scores: Sequence[float]) -> list[float]:
    """Softmax over the option scores at temperature 1, in float64.

    Option logits and full-vocabulary option log-probabilities differ by one constant per
    decision, which this removes, so both readouts give the same rows.
    """
    values = np.asarray(scores, dtype=np.float64)
    if values.ndim != 1 or len(values) < 2 or not np.all(np.isfinite(values)):
        raise ValueError("expected at least two finite option scores")
    shifted = np.exp(values - np.max(values))
    return [float(p) for p in shifted / shifted.sum()]


def upstream_rows(
    samples: Sequence[DecisionSample], scores: Sequence[Sequence[float]]
) -> list[dict[str, Any]]:
    """`cal_fit` samples and their option scores -> rows for `basal.calibrate.fit`."""
    if len(samples) != len(scores):
        raise ValueError("one score vector per sample is required")
    rows = []
    for sample, values in zip(samples, scores, strict=True):
        if sample["split"] != FIT_SPLIT:
            raise ValueError(f"{sample['sample_id']} is from {sample['split']}, not {FIT_SPLIT}")
        if len(values) != len(sample["options"]):
            raise ValueError(f"{sample['sample_id']}: option count and score count differ")
        rows.append(
            {
                "id": sample["sample_id"],
                "prim": PRIMITIVES[sample["decision_type"]],
                "p": option_probabilities(values),
                "gold": sample["ground_truth_index"],
                "keys": list(sample["options"]),
                "group": sample["source_group_id"],
                "family": sample["question"],
            }
        )
    return rows
