import pytest

from basal_opt.eval.parity_rule import LIMITS, judge

VLLM_REFERENCE = {
    "rmse_centered": 0.06116,
    "kl_mean": 0.000709,
    "kl_p99": 0.006559,
    "max_abs_centered": 0.4,
    "top1_flip_rate": 7 / 800,
}


def test_accepted_vllm_reference_sits_inside_the_envelope() -> None:
    result = judge(VLLM_REFERENCE, (-0.00375, 0.00875), -0.0)
    assert result["status"] == "passed"
    assert result["diagnostic_max_abs_centered"]["within_b0_limit"] is False


@pytest.mark.parametrize(
    ("override", "interval", "ece", "failed"),
    [
        ({"rmse_centered": 0.0801}, (0.0, 0.01), 0.0, "rmse_centered"),
        ({"kl_mean": 0.0011}, (0.0, 0.01), 0.0, "kl_mean"),
        ({"kl_p99": 0.0101}, (0.0, 0.01), 0.0, "kl_p99"),
        ({}, (-0.0101, 0.01), 0.0, "top1_change_ci_lower"),
        ({}, (0.0, 0.01), 0.0101, "ece_adaptive_change"),
    ],
)
def test_each_limit_fails_alone(
    override: dict[str, float], interval: tuple[float, float], ece: float, failed: str
) -> None:
    result = judge({**VLLM_REFERENCE, **override}, interval, ece)
    assert result["status"] == "missed"
    assert [name for name, c in result["checks"].items() if not c["passed"]] == [failed]


def test_limits_are_inclusive_and_inputs_required() -> None:
    edge = {**VLLM_REFERENCE, "rmse_centered": LIMITS["rmse_centered_max"]}
    assert judge(edge, (-0.01, 0.0), 0.01)["status"] == "passed"
    with pytest.raises(ValueError):
        judge(VLLM_REFERENCE, None, 0.0)
