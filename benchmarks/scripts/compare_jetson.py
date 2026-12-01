"""B4: compare Jetson option scores with the BF16 server (E0) and the same 4-bit weights (E2).

Reads a Jetson collection record written by `run_jetson.py`. The scores may cover only a
prefix of the frozen split (the runtime check uses the first 20 `cal_fit` decisions). Reports
Rule-2 parity (raw and centered option-logit error, KL, top-1 flips) of the Jetson row against
E0 and E2, and of E2 against E0 on the same decisions, plus top-1 accuracy of each. With
`--baseline` (another Jetson collection of the same split, e.g. B = 1 for a B = 4 run), it also
reports parity of the collection against that baseline.

This is a CPU-side computation on the workstation. Its artifact records `platform` as where it
ran (`rtx3090_server`) and the score archive's own platform as `scores_platform`.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path

import numpy as np
from b3_rows import B0_EVAL, source
from build_dataset import sha256
from run_bf16 import benchmark_paths, read_split, save_json

from basal_opt.common.platform import require_platform_architecture
from basal_opt.common.provenance import command_line
from basal_opt.eval.guards import same_option_ids
from basal_opt.eval.metrics import Decision, parity
from basal_opt.runners.base import DecisionSample


def load(entry: dict[str, str]) -> dict[str, np.ndarray]:
    path = Path(entry["path"])
    if sha256(path) != entry["sha256"]:
        raise ValueError(f"score archive checksum mismatch for {path}")
    with np.load(path, allow_pickle=False) as data:
        return {key: data[key] for key in data.files}


def groups(archive: dict[str, np.ndarray], ids: list[str]) -> list[tuple[float, ...]]:
    """Option scores of `ids`, which must be a prefix of the archive's sample order."""
    if archive["sample_ids"][: len(ids)].tolist() != ids:
        raise ValueError("archive order does not start with the requested decisions")
    offsets, values = archive["offsets"], archive["option_logits"]
    return [tuple(float(v) for v in values[offsets[i] : offsets[i + 1]]) for i in range(len(ids))]


def decisions(samples: list[DecisionSample], values: list[tuple[float, ...]]) -> list[Decision]:
    return [
        Decision(s["decision_type"], tuple(s["options"]), s["ground_truth_index"], v)
        for s, v in zip(samples, values, strict=True)
    ]


def top1(rows: list[Decision]) -> float:
    return float(np.mean([int(np.argmax(r.logits)) == r.target for r in rows]))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--collection", required=True, type=Path, help="run_jetson.py record")
    parser.add_argument("--baseline", type=Path, help="Jetson collection to compare against")
    parser.add_argument("--data", type=Path, default=Path("benchmarks/data"))
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    require_platform_architecture("rtx3090_server")
    record = json.loads(args.collection.read_text())
    split = record["split"]
    jetson = load(record["option_logprobs"])
    ids = jetson["sample_ids"].tolist()
    paths = benchmark_paths(args.data, "v2")
    frozen = json.loads(paths.lock.read_text())["splits"][split]
    samples = read_split(paths.production, split, frozen)
    if [s["sample_id"] for s in samples[: len(ids)]] != ids:
        raise ValueError("Jetson scores are not a prefix of the frozen split order")
    samples = samples[: len(ids)]
    e0_entry = json.loads(B0_EVAL.read_text())["golden_logits"][split]
    e2_artifact, _, e2_entry = source("e2", split)
    e0, e2 = load(e0_entry), load(e2_entry)
    n = len(ids)
    for name, archive in (("E0", e0), ("E2", e2)):
        end = int(archive["offsets"][n])
        if not np.array_equal(archive["option_token_ids"][:end], jetson["option_token_ids"]):
            raise ValueError(f"Jetson option IDs differ from {name}")
    rows = {
        "jetson": decisions(samples, groups(jetson, ids)),
        "e0": decisions(samples, groups(e0, ids)),
        "e2": decisions(samples, groups(e2, ids)),
    }
    base_record = json.loads(args.baseline.read_text()) if args.baseline else None
    if base_record is not None:
        if base_record["split"] != split:
            raise ValueError("baseline collection is for another split")
        baseline = load(base_record["option_logprobs"])
        same_option_ids(
            baseline["option_token_ids"][: int(baseline["offsets"][n])].tolist(),
            jetson["option_token_ids"].tolist(),
            "Jetson collection vs its baseline collection",
        )
        rows["baseline"] = decisions(samples, groups(baseline, ids))
    agreement = {
        f"{a}_vs_{b}": int(
            sum(
                int(np.argmax(x.logits)) == int(np.argmax(y.logits))
                for x, y in zip(rows[a], rows[b], strict=True)
            )
        )
        for a, b in (("jetson", "e0"), ("jetson", "e2"), ("e2", "e0"))
        + ((("jetson", "baseline"),) if base_record is not None else ())
    }
    result = {
        "schema_version": "1.0",
        "gate": "B4",
        "platform": "rtx3090_server",
        "scores_platform": record["platform"],
        "git_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "software": {"python": sys.version.split()[0], "numpy": version("numpy")},
        "reproduction_command": command_line(),
        "split": split,
        "decisions": n,
        "split_records_sha256": frozen["records_sha256"],
        "sources": {
            "jetson": {
                "collection": str(args.collection),
                "git_commit": record["git_commit"],
                "power": record["power"],
                **record["option_logprobs"],
            },
            "e0": {"artifact": str(B0_EVAL), **e0_entry},
            "e2": {"artifact": str(e2_artifact), **e2_entry},
        },
        "top1_accuracy": {name: top1(r) for name, r in rows.items()},
        "top1_agreement": agreement,
        "parity": {
            "jetson_vs_e0": parity(rows["e0"], rows["jetson"]),
            "jetson_vs_e2": parity(rows["e2"], rows["jetson"]),
            "e2_vs_e0": parity(rows["e0"], rows["e2"]),
        },
    }
    if base_record is not None and args.baseline is not None:
        result["sources"]["baseline"] = {
            "collection": str(args.baseline),
            "git_commit": base_record["git_commit"],
            "batch_size": base_record["batch_size"],
            **base_record["option_logprobs"],
        }
        result["parity"]["jetson_vs_baseline"] = parity(rows["baseline"], rows["jetson"])
    save_json(args.output, result)
    print(
        json.dumps({k: result[k] for k in ("top1_accuracy", "top1_agreement", "parity")}, indent=1)
    )


if __name__ == "__main__":
    main()
