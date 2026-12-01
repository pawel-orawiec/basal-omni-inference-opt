"""Compare a B2 BF16 row's `val_eval` logits with the B0 eager golden logits under the B2 rule.

Pairs every `val_eval` decision of the candidate with the B0 B = 1 eager reference, reports the
observed and paired-bootstrap (1,000 resamples, seed 42) quality deltas and parity metrics, and
applies the owner-approved B2 parity rule (`basal_opt.eval.parity_rule`). CPU only.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
from build_dataset import sha256
from run_bf16 import CHECKSUMS_SHA, quality_values, read_split, save_json

from basal_opt.eval.calibration import StockCalibration
from basal_opt.eval.guards import pinned_file
from basal_opt.eval.metrics import Decision, Metric, bootstrap, parity, quality
from basal_opt.eval.parity_rule import judge

REFERENCE = Path("artifacts/b0/v2/baseline_eval.json")
LOCK = Path("benchmarks/frozen/basal-mm-v2.lock.json")


def logits(record: dict[str, Any], ids: list[str], folder: Path | None = None) -> Any:
    """The record's val_eval archive; `folder` holds it under its own name instead (B5 re-runs)."""
    archive = record["golden_logits"]["val_eval"]
    path = Path(archive["path"]) if folder is None else folder / Path(archive["path"]).name
    if sha256(path) != archive["sha256"]:
        raise ValueError(f"logit archive checksum mismatch for {path}")
    with np.load(path, allow_pickle=False) as data:
        if data["sample_ids"].tolist() != ids:
            raise ValueError(f"{archive['path']} is not in frozen val_eval order")
        return {key: data[key] for key in ("offsets", "option_logits", "option_token_ids")}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("candidate", type=Path, help="B2 row evaluation JSON")
    parser.add_argument("output", type=Path)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--data", default=Path("benchmarks/data/v2"), type=Path)
    parser.add_argument(
        "--reference", default=REFERENCE, type=Path, help="B = 1 reference evaluation JSON"
    )
    parser.add_argument(
        "--candidate-archives",
        type=Path,
        help="folder holding the candidate's archive (a re-run made in another checkout)",
    )
    parser.add_argument("--gate", default="B2", help="gate recorded in the output (B5 re-runs)")
    args = parser.parse_args()

    reference = json.loads(args.reference.read_text())
    candidate = json.loads(args.candidate.read_text())
    for key in ("dataset", "model"):
        if reference[key] != candidate[key]:
            raise ValueError(f"reference and candidate differ in {key}")
    lock = json.loads(LOCK.read_text())
    rows = read_split(args.data, "val_eval", lock["splits"]["val_eval"])
    ids = [row["sample_id"] for row in rows]
    ref, test = logits(reference, ids), logits(candidate, ids, args.candidate_archives)
    if not all(np.array_equal(ref[k], test[k]) for k in ("offsets", "option_token_ids")):
        raise ValueError("reference and candidate option positions are not aligned")

    calibration = StockCalibration.load(pinned_file(args.model, "CALIBRATION.json", CHECKSUMS_SHA))
    pairs = []
    for i, row in enumerate(rows):
        start, end = ref["offsets"][i : i + 2]
        kind, options = row["decision_type"], tuple(row["options"])
        temperature = calibration.temperature(kind, len(options))
        target = row["ground_truth_index"]
        pairs.append(
            tuple(
                Decision(
                    kind, options, target, tuple(data["option_logits"][start:end]), temperature
                )
                for data in (ref, test)
            )
        )
    thresholds = calibration.triage_thresholds({row["decision_type"] for row in rows})

    def measure(paired: Sequence[tuple[Decision, ...]]) -> dict[str, Metric]:
        first, second = zip(*paired, strict=True)
        before = quality_values(quality(first, thresholds))
        after = quality_values(quality(second, thresholds))
        values: dict[str, Metric] = {}
        for key, value in before.items():
            later = after[key]
            values[f"candidate_minus_reference/{key}"] = (
                None if value is None or later is None else later - value
            )
        for key, value in parity(first, second).items():
            if not key.endswith("_raw"):
                values[f"parity/{key}"] = value
        return values

    observed = measure(pairs)
    intervals = bootstrap(pairs, measure)
    full_parity = parity(*zip(*pairs, strict=True))
    rule = judge(
        full_parity,
        intervals["candidate_minus_reference/accuracy"],
        observed["candidate_minus_reference/ece_adaptive"],
    )
    save_json(
        args.output,
        {
            **{key: candidate[key] for key in ("platform", "hardware", "software", "model")},
            "gate": args.gate,
            "comparison": "candidate vs a B = 1 reference's golden logits, val_eval",
            "reference_eval": str(args.reference),
            "reference_git_commit": reference["git_commit"],
            "reference_logits_sha256": reference["golden_logits"]["val_eval"]["sha256"],
            "candidate_eval": str(args.candidate),
            "candidate_git_commit": candidate["git_commit"],
            "candidate_logits_sha256": candidate["golden_logits"]["val_eval"]["sha256"],
            "dataset": candidate["dataset"],
            "samples": len(pairs),
            "resamples": 1000,
            "seed": 42,
            "parity": full_parity,
            "observed": observed,
            "paired_bootstrap_95_ci": intervals,
            "b2_parity_rule": rule,
        },
    )
    print(json.dumps(rule, indent=2))


if __name__ == "__main__":
    main()
