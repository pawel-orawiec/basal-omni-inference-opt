"""The B2 parity rule for BF16 paths that compute the same function as the B = 1 reference.

Approved by the owner on 2026-11-30 with the B2 plan (docs/specs/b2-server-optimization.md). It
replaces the B0 0.01 max centered-logit pass/fail limit, which stays a reported diagnostic. It does
not apply to quantized paths, which are judged by full Rule 3 metrics.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from basal_opt.eval.guards import at_least, at_most
from basal_opt.eval.metrics import Metric

LIMITS = {
    "rmse_centered_max": 0.08,
    "kl_mean_max": 1e-3,
    "kl_p99_max": 1e-2,
    "top1_change_ci_lower_min": -0.01,
    "ece_adaptive_increase_max": 0.01,
}
DIAGNOSTIC_MAX_ABS_CENTERED = 0.01


def judge(
    parity: Mapping[str, float],
    accuracy_change_ci: tuple[float, float] | None,
    ece_adaptive_change: Metric,
) -> dict[str, Any]:
    """Return each check with its value and limit, and the overall status (`passed`/`missed`).

    `parity` is `basal_opt.eval.metrics.parity(reference, candidate)` over the full `val_eval`
    split. `accuracy_change_ci` is the paired-bootstrap 95% interval of candidate minus reference
    Top-1, and `ece_adaptive_change` the observed candidate minus reference adaptive ECE.
    """
    if accuracy_change_ci is None or ece_adaptive_change is None:
        raise ValueError("the rule needs a Top-1 change interval and an adaptive ECE change")
    checks = {
        "rmse_centered": (parity["rmse_centered"], LIMITS["rmse_centered_max"], "<="),
        "kl_mean": (parity["kl_mean"], LIMITS["kl_mean_max"], "<="),
        "kl_p99": (parity["kl_p99"], LIMITS["kl_p99_max"], "<="),
        "top1_change_ci_lower": (
            accuracy_change_ci[0],
            LIMITS["top1_change_ci_lower_min"],
            ">=",
        ),
        "ece_adaptive_change": (ece_adaptive_change, LIMITS["ece_adaptive_increase_max"], "<="),
    }
    result: dict[str, Any] = {}
    for name, (value, limit, op) in checks.items():
        ok = at_most(value, limit) if op == "<=" else at_least(value, limit)
        result[name] = {"value": value, "limit": limit, "comparison": op, "passed": ok}
    return {
        "checks": result,
        "diagnostic_max_abs_centered": {
            "value": parity["max_abs_centered"],
            "b0_limit": DIAGNOSTIC_MAX_ABS_CENTERED,
            "within_b0_limit": parity["max_abs_centered"] <= DIAGNOSTIC_MAX_ABS_CENTERED,
        },
        "status": "passed" if all(c["passed"] for c in result.values()) else "missed",
    }
