"""Gate B3: refit one row's calibration on `cal_fit` with upstream basal's own fitter.

Reads only the row's `cal_fit` option scores and the frozen `cal_fit` records; `val_eval` is never
read. The fit is `basal.calibrate.fit`, the method the stock `CALIBRATION.json` was fitted with:

- one temperature per type, and per option-count bucket for choice, minimizing NLL on FIT;
- certified 1% / 5% thresholds per type, using a one-sided 95% Clopper-Pearson bound on FIT;
- coverage and error reported on CERT. FIT / CERT is upstream's 70 / 30 hash split by group
  (`source_group_id`, one per decision here).

Types or buckets with fewer than 50 FIT decisions are blended with the stock temperature, as
upstream does. The written `CALIBRATION.<row>.json` is then loaded through the pinned basal
server's own loader and checks; it must keep its thresholds and match the served model folder.
Writes `<row artifacts>/calibration/CALIBRATION.<row>.json` and `<row artifacts>/<row>_refit.json`
(`artifacts/b3` for the B3 rows, `artifacts/b4` for the Jetson row).
CPU only.
"""

from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
from typing import Any

from b3_rows import ROWS, header, scores, served_folder, source
from build_dataset import sha256
from run_bf16 import CHECKSUMS_SHA, benchmark_paths, read_split, save_json

from basal_opt.common.platform import require_platform_architecture
from basal_opt.eval.guards import pinned_file
from basal_opt.eval.recalibration import FIT_SPLIT, upstream_rows

TARGETS = (0.01, 0.05)
MIN_PER_TYPE = 50
MIN_FAMILY = 30
METHOD = (
    "basal.calibrate.fit on cal_fit: temperature per type and per option-count bucket (choice) "
    "by NLL on FIT; thresholds bound-controlled (one-sided 95% Clopper-Pearson on FIT), "
    "reported on CERT"
)


def validate(path: Path, served: Path, engine: str) -> dict[str, Any]:
    """Load the written file as the pinned basal server does; refuse anything it would weaken."""
    from basal import server

    data = json.loads(path.read_text())
    server.check_calibration(copy.deepcopy(data), 2, path)
    loaded, _, why = server.load_calibration(served, engine, path, None, 1)
    if why is not None or "thresholds" not in loaded:
        raise RuntimeError(f"basal would not apply this file's thresholds: {why}")
    mismatch = server.identity_mismatch(loaded, str(served), None, None, served, engine)
    if mismatch is not None:
        raise RuntimeError(f"basal would not validate this file for {served}: {mismatch}")
    return {
        "check_calibration": "passed",
        "load_calibration_unvalidated_reason": why,
        "identity_mismatch": mismatch,
        "certified_table": server.certified_table(loaded),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--row", required=True, choices=sorted(ROWS))
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--data", type=Path, default=Path("benchmarks/data"))
    args = parser.parse_args()
    require_platform_architecture("rtx3090_server")
    from basal import calibrate, server

    row = ROWS[args.row]
    paths = benchmark_paths(args.data, "v2")
    frozen = json.loads(paths.lock.read_text())["splits"][FIT_SPLIT]
    samples = read_split(paths.production, FIT_SPLIT, frozen)
    rows = upstream_rows(samples, scores(row.name, FIT_SPLIT, samples))
    stock_path = pinned_file(args.model, "CALIBRATION.json", CHECKSUMS_SHA)
    stock = json.loads(stock_path.read_text())
    cal, report = calibrate.fit(
        rows, stock, TARGETS, min_per_type=MIN_PER_TYPE, fmt=2, min_family=MIN_FAMILY
    )
    served = served_folder(row.name, args.model)
    artifact, record, entry = source(row.name, FIT_SPLIT)
    cal["orders"] = 1
    cal["engine"] = row.engine
    cal["method"] = METHOD
    cal["fitted_on"] = {
        "data": f"{record['dataset']['name']} {FIT_SPLIT} ({frozen['records_sha256']})",
        "decisions": len(rows),
        "fit": report["n_fit"],
        "cert": report["n_cert"],
        "per_type": {name: entry_["n"] for name, entry_ in report["types"].items()},
        "model": str(served),
        "model_content": server.model_content_id(served, row.engine),
        "orders": 1,
        "engine_row": row.label,
        "weights": row.weights,
        "split": "FIT 70% / CERT 30% by group",
        "tool": f"basal.calibrate.fit {calibrate.__version__} via {Path(__file__).name}",
    }
    cal["certified_on"] = f"CERT part of {FIT_SPLIT} (30% by group)"
    cal["baseline"] = "stock CALIBRATION.json of the pinned snapshot"
    out = row.calibrations / f"CALIBRATION.{row.name}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(cal, indent=1, ensure_ascii=False, allow_nan=False) + "\n")
    checks = validate(out, served, row.engine)
    save_json(
        row.artifacts / f"{row.name}_refit.json",
        {
            **header({str(artifact): record}),
            "engine_row": row.label,
            "split": FIT_SPLIT,
            "split_records_sha256": frozen["records_sha256"],
            "val_eval_read": False,
            "scores": {"artifact": str(artifact), "git_commit": record["git_commit"], **entry},
            "stock_calibration_sha256": sha256(stock_path),
            "calibration_file": {"path": str(out), "sha256": sha256(out)},
            "fit_settings": {
                "targets": list(TARGETS),
                "min_per_type": MIN_PER_TYPE,
                "min_blend": calibrate.MIN_BLEND,
                "min_family": MIN_FAMILY,
                "temperature_grid": list(calibrate.T_GRID),
            },
            "types": report["types"],
            "buckets": report.get("buckets", {}),
            "gates": cal["gates"],
            "basal_load_checks": checks,
        },
    )
    summary = {
        "temperatures": cal["temperature_per_prim"],
        "buckets": cal["temperature_per_bucket"],
        "certified": checks["certified_table"],
    }
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
