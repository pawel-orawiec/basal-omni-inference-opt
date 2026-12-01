#!/bin/bash
# Gate B5: regenerate every CPU-derived B3, B4 and summary file from committed inputs.
# Run from the repository root of a clone. PY is the server environment's python, M the verified
# snapshot. The GPU- and board-made logit archives under build/ (git-ignored) must be present;
# every script checks them against the SHA-256 its committed artifact records.
set -euo pipefail
PY=${PY:?set PY to the server environment python}
M=${M:?set M to the verified snapshot}
export PYTHONPATH=src
for edition in "" --pilot --followup --v2; do $PY benchmarks/scripts/build_dataset.py $edition; done
for r in e0 e0d e1 e2 e2-ple-int8; do $PY benchmarks/scripts/refit_calibration.py --row $r --model $M; done
$PY benchmarks/scripts/score_b3.py --model $M
$PY benchmarks/scripts/plot_b3.py --model $M
for s in cal_fit val_eval; do
  $PY benchmarks/scripts/compare_jetson.py --collection artifacts/b4/jetson_int4_${s}_collection.json \
    --output artifacts/b4/jetson_int4_${s}_parity.json
done
$PY benchmarks/scripts/compare_jetson.py --collection artifacts/b4/jetson_int4_cal_fit_b4_collection.json \
  --baseline artifacts/b4/jetson_int4_cal_fit_collection.json --output artifacts/b4/jetson_int4_cal_fit_b4_parity.json
$PY benchmarks/scripts/compare_jetson.py --collection artifacts/b4/jetson_int4_cal_fit_smoke20_collection.json \
  --output artifacts/b4/jetson_int4_cal_fit_smoke20_parity.json
$PY benchmarks/scripts/refit_calibration.py --row jetson_int4 --model $M
$PY benchmarks/scripts/score_b3.py --model $M --rows jetson_int4
$PY benchmarks/scripts/plot_b3.py --model $M --add-row jetson_int4 --plots artifacts/b4/plots
$PY -m basal_opt.cli report
