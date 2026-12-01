import math

import pytest

from basal_opt.eval.recalibration import option_probabilities, upstream_rows
from basal_opt.runners.base import DecisionSample


def sample(split: str = "cal_fit", kind: str = "yes/no", options: int = 2) -> DecisionSample:
    return {
        "sample_id": f"s-{split}",
        "split": split,
        "source_group_id": "g-1",
        "decision_type": kind,
        "state_text": "",
        "question": "q",
        "options": [f"o{i}" for i in range(options)],
        "ground_truth_index": 1,
        "image_relpath": "",
        "image_sha256": "",
        "image_width": 1,
        "image_height": 1,
        "image_format": "PNG",
        "source_name": "",
        "source_license": "CC0-1.0",
    }


def test_logits_and_log_probabilities_give_the_same_probabilities() -> None:
    logits = [2.0, -1.0, 0.5]
    shift = -7.25  # log-probabilities over the full vocabulary are logits minus one constant
    assert option_probabilities(logits) == pytest.approx(
        option_probabilities([x + shift for x in logits]), abs=1e-15
    )
    assert math.fsum(option_probabilities(logits)) == pytest.approx(1.0)


def test_rows_follow_the_upstream_format() -> None:
    (row,) = upstream_rows([sample(kind="choice", options=3)], [[0.0, 1.0, 0.0]])
    assert row["prim"] == "choice"
    assert row["gold"] == 1
    assert row["group"] == "g-1"
    assert row["family"] == "q"
    assert len(row["p"]) == 3 and max(row["p"]) == row["p"][1]
    (noul,) = upstream_rows([sample()], [[0.0, 0.0]])
    assert noul["prim"] == "noul"


@pytest.mark.parametrize("split", ["val_eval", "pilot", "followup"])
def test_only_cal_fit_enters_a_fit(split: str) -> None:
    with pytest.raises(ValueError, match="not cal_fit"):
        upstream_rows([sample(split)], [[0.0, 1.0]])


def test_option_and_score_counts_must_match() -> None:
    with pytest.raises(ValueError):
        upstream_rows([sample(options=3)], [[0.0, 1.0]])
    with pytest.raises(ValueError):
        option_probabilities([0.0, float("nan")])
