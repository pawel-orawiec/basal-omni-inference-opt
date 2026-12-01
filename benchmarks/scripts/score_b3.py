"""Gate B3: score every row on `val_eval` under stock and refitted calibration.

For each row and each calibration scheme:

- `stock`: the snapshot's `CALIBRATION.json` for every row;
- `refit`: the row's own `CALIBRATION.<row>.json` from `refit_calibration.py`, fitted on `cal_fit`.

The script reports the full `val_eval` task and calibration metrics with the scheme's certified
thresholds, overall and by option-count bucket, plus 95% bootstrap intervals (1,000 resamples,
seed 42). For every row other than E0, it also reports paired differences against E0 under the
same scheme, and, for `refit`, the brief's criteria. Every calibration file must exist and match
its refit artifact before `val_eval` is read. Writes `<row artifacts>/<row>_val_eval.json` for the
requested rows (E0 is always computed as the paired reference).
CPU only.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Callable, Sequence
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
from b3_rows import B3_ROWS, ROWS, header, refit_record, require_reproduced, scores, source
from build_dataset import sha256
from run_bf16 import CHECKSUMS_SHA, benchmark_paths, quality_values, read_split, save_json

from basal_opt.common.platform import require_platform_architecture
from basal_opt.eval.calibration import StockCalibration
from basal_opt.eval.guards import above, at_most, pinned_file
from basal_opt.eval.metrics import (
    Decision,
    Metric,
    bootstrap,
    parity,
    quality,
    stratified_quality,
)
from basal_opt.runners.base import DecisionSample

REFERENCE = "e0"
SPLIT = "val_eval"
B2_ARCHIVES = {
    "e2": Path("artifacts/b2/e2_eval.json"),
    "e2-ple-int8": Path("artifacts/b2/e2-ple-int8_eval.json"),
}
TOP1_LOSS_LIMIT_PP = 1.0
JETSON_TOP1_DROP_LIMIT_PP = 1.5  # B4: Top-1 drop against the BF16 server
ECE_INCREASE_LIMIT = 0.01

Thresholds = dict[float, dict[str, float | None]]


def calibrations(model: Path, names: Sequence[str]) -> dict[str, dict[str, Any]]:
    """Every calibration this run uses, verified before `val_eval` is read."""
    stock_path = pinned_file(model, "CALIBRATION.json", CHECKSUMS_SHA)
    out: dict[str, dict[str, Any]] = {
        "stock": {"path": str(stock_path), "sha256": sha256(stock_path)},
    }
    for name in names:
        row = ROWS[name]
        path = row.calibrations / f"CALIBRATION.{name}.json"
        refit = refit_record(name, out["stock"]["sha256"])
        out[name] = {
            "path": str(path),
            "sha256": sha256(path),
            "refit_git_commit": refit["git_commit"],
        }
    return out


def decisions(
    samples: list[DecisionSample], values: list[tuple[float, ...]], cal: StockCalibration
) -> list[Decision]:
    return [
        Decision(
            sample["decision_type"],
            tuple(sample["options"]),
            sample["ground_truth_index"],
            logits,
            cal.temperature(sample["decision_type"], len(sample["options"])),
        )
        for sample, logits in zip(samples, values, strict=True)
    ]


def uncalibrated(samples: list[DecisionSample], values: list[tuple[float, ...]]) -> list[Decision]:
    return [
        Decision(s["decision_type"], tuple(s["options"]), s["ground_truth_index"], v)
        for s, v in zip(samples, values, strict=True)
    ]


def drift(
    samples: list[DecisionSample],
    reference: list[tuple[float, ...]],
    values: list[tuple[float, ...]],
) -> dict[str, float]:
    """Option-score drift against E0 at temperature 1. Raw differences are only meaningful between
    two logit readouts; a log-probability row is compared after centering per decision."""
    out = parity(uncalibrated(samples, reference), uncalibrated(samples, values))
    return {key: value for key, value in out.items() if not key.endswith("_raw")}


def measured(rows: Sequence[Decision], thresholds: Thresholds) -> dict[str, Metric]:
    return quality_values(quality(rows, thresholds))


def absolute(thresholds: Thresholds) -> Callable[[Sequence[Decision]], dict[str, Metric]]:
    return lambda rows: measured(rows, thresholds)


def paired(
    reference: Thresholds, candidate: Thresholds
) -> Callable[[Sequence[tuple[Decision, Decision]]], dict[str, Metric]]:
    def measure(pairs: Sequence[tuple[Decision, Decision]]) -> dict[str, Metric]:
        first, second = zip(*pairs, strict=True)
        before, after = measured(first, reference), measured(second, candidate)
        out: dict[str, Metric] = {}
        for key, value in before.items():
            later = after[key]
            out[key] = None if value is None or later is None else later - value
        return out

    return measure


def criteria(observed: dict[str, Metric], intervals: dict[str, Any]) -> dict[str, Any]:
    """The brief's B3 criteria on point estimates; the paired intervals are reported beside them."""
    top1 = observed["accuracy"]
    eces = {key: observed[key] for key in ("ece_uniform", "ece_adaptive")}
    assert top1 is not None and all(value is not None for value in eces.values())
    top1_pp = 100 * top1
    return {
        "top1_change_pp": top1_pp,
        "top1_change_pp_95_ci": [100 * x for x in intervals["accuracy"]],
        "top1_loss_below_1pp": above(top1_pp, -TOP1_LOSS_LIMIT_PP),
        "ece_change": eces,
        "ece_change_95_ci": {key: intervals[key] for key in eces},
        "ece_within_0_01": all(
            v is not None and at_most(v, ECE_INCREASE_LIMIT) for v in eces.values()
        ),
        "basis": "point estimates on val_eval against E0 under the same scheme",
    }


def jetson_criterion(observed: dict[str, Metric], intervals: dict[str, Any]) -> dict[str, Any]:
    """B4: "Top-1 drop < 1.5 pp against the 16-bit server", on the point estimate."""
    top1 = observed["accuracy"]
    assert top1 is not None
    return {
        "top1_change_pp": 100 * top1,
        "top1_change_pp_95_ci": [100 * x for x in intervals["accuracy"]],
        "top1_drop_below_1_5pp": above(100 * top1, -JETSON_TOP1_DROP_LIMIT_PP),
        "basis": "point estimate on val_eval against E0 (BF16 server) under the same scheme",
    }


def reproduction(row: str, values: list[tuple[float, ...]]) -> dict[str, Any] | None:
    """For rows with a B2 archive: how far the B3 collection is from it."""
    if row not in B2_ARCHIVES:
        return None
    entry = json.loads(B2_ARCHIVES[row].read_text())["golden_logits"][SPLIT]
    if sha256(Path(entry["path"])) != entry["sha256"]:
        raise ValueError(f"B2 archive checksum mismatch for {entry['path']}")
    with np.load(entry["path"], allow_pickle=False) as data:
        recorded = data["option_logits"].astype(np.float64)
    collected = np.asarray([v for group in values for v in group], dtype=np.float64)
    return {
        "b2_archive": entry,
        "max_abs_difference": float(np.abs(recorded - collected).max()),
        "identical": bool(
            np.array_equal(recorded.astype(np.float32), collected.astype(np.float32))
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--data", type=Path, default=Path("benchmarks/data"))
    parser.add_argument("--rows", nargs="+", default=B3_ROWS, choices=list(ROWS))
    args = parser.parse_args()
    require_platform_architecture("rtx3090_server")
    names = [REFERENCE, *(row for row in args.rows if row != REFERENCE)]
    files = calibrations(args.model, names)
    paths = benchmark_paths(args.data, "v2")
    frozen = json.loads(paths.lock.read_text())["splits"][SPLIT]
    samples = read_split(paths.production, SPLIT, frozen)
    kinds = {sample["decision_type"] for sample in samples}
    stock = StockCalibration.load(Path(files["stock"]["path"]))

    def scheme(name: str, scheme_name: str) -> StockCalibration:
        if scheme_name == "stock":
            return stock
        return StockCalibration.load(Path(files[name]["path"]), engine=ROWS[name].engine)

    references: dict[str, tuple[list[Decision], Thresholds]] = {}
    reference_values: list[tuple[float, ...]] = []
    for name in names:
        values = scores(name, SPLIT, samples)
        if name == REFERENCE:
            reference_values = values
        artifact, record, entry = source(name, SPLIT)
        reproduced = reproduction(name, values)
        require_reproduced(name, reproduced)
        result: dict[str, Any] = {
            **header({str(artifact): record}),
            "engine_row": ROWS[name].label,
            "weights": ROWS[name].weights,
            "split": SPLIT,
            "split_records_sha256": frozen["records_sha256"],
            "samples": len(samples),
            "scores": {"artifact": str(artifact), "git_commit": record["git_commit"], **entry},
            "calibration_files": {"stock": files["stock"], "refit": files[name]},
            "reproduction_of_b2": reproduced,
            "score_drift_vs_e0": None
            if name == REFERENCE
            else drift(samples, reference_values, values),
            "resamples": 1000,
            "seed": 42,
            "schemes": {},
        }
        for scheme_name in ("stock", "refit"):
            cal = scheme(name, scheme_name)
            thresholds = cal.triage_thresholds(kinds)
            rows = decisions(samples, values, cal)
            entry_: dict[str, Any] = {
                "thresholds": {str(alpha): cut for alpha, cut in thresholds.items()},
                "quality": {
                    key: asdict(value)
                    for key, value in stratified_quality(rows, thresholds).items()
                },
                "bootstrap_95_ci": bootstrap(rows, absolute(thresholds)),
            }
            for value in entry_["quality"].values():
                value.pop("risk_coverage")
            if name == REFERENCE:
                references[scheme_name] = (rows, thresholds)
            else:
                ref_rows, ref_thresholds = references[scheme_name]
                pairs = list(zip(ref_rows, rows, strict=True))
                measure = paired(ref_thresholds, thresholds)
                observed = measure(pairs)
                intervals = bootstrap(pairs, measure)
                entry_["vs_e0"] = {"observed": observed, "paired_bootstrap_95_ci": intervals}
                if scheme_name == "refit":
                    entry_["vs_e0"]["b3_criteria"] = criteria(observed, intervals)
                if name == "jetson_int4":
                    entry_["vs_e0"]["b4_criterion"] = jetson_criterion(observed, intervals)
            result["schemes"][scheme_name] = entry_
        if name not in args.rows:
            continue  # the reference is recomputed for pairing, not rewritten
        save_json(ROWS[name].artifacts / f"{name}_val_eval.json", result)
        overall = {
            s: {
                k: round(v["quality"]["overall"][k], 4)
                for k in ("accuracy", "ece_uniform", "ece_adaptive", "nll")
            }
            for s, v in result["schemes"].items()
        }
        print(name, json.dumps(overall), flush=True)


if __name__ == "__main__":
    main()
