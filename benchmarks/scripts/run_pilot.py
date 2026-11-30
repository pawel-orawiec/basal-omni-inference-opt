"""Measure served Top-1 on the independent B0 pilot."""

from __future__ import annotations

import argparse
import base64
import json
from collections import Counter
from math import sqrt
from pathlib import Path
from urllib.request import Request, urlopen

from build_dataset import sha256

from basal_opt.runners.base import DecisionSample as Sample


def request_for(sample: Sample, root: Path) -> tuple[dict[str, object], list[str]]:
    options = sample["options"]
    decision_type = sample["decision_type"]
    question: dict[str, object] = {"type": decision_type, "instructions": sample["question"]}
    if decision_type == "yes/no":
        question["type"] = "noul"
        keys = ["true", "false"]
    elif decision_type == "score":
        keys = [str(index) for index in range(len(options))]
        question["criteria"] = options
    elif decision_type == "choice":
        keys = list(options)
        question["criteria"] = keys
    else:
        raise ValueError(f"unsupported pilot primitive {decision_type!r}")
    image = root / sample["image_relpath"]
    if sha256(image) != sample["image_sha256"]:
        raise ValueError(f"image hash mismatch for {sample['sample_id']}")
    return {
        "state": sample["state_text"],
        "questions": {"decision": question},
        "media": [{"type": "image", "data": base64.b64encode(image.read_bytes()).decode("ascii")}],
        "detail": "default",
        "lang": "en",
    }, keys


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("benchmarks/data"))
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()
    rows = args.data / "pilot.jsonl"
    lock = json.loads((args.data / "pilot.manifest.json").read_text(encoding="utf-8"))["splits"][
        "pilot"
    ]
    if sha256(rows) != lock["records_sha256"]:
        raise ValueError("pilot record hash mismatch")
    correct: Counter[str] = Counter()
    total: Counter[str] = Counter()
    with rows.open(encoding="utf-8") as stream:
        for line in stream:
            sample: Sample = json.loads(line)
            if sample["split"] != "pilot":
                raise ValueError("run_pilot accepts only pilot samples")
            body, keys = request_for(sample, args.data)
            request = Request(
                f"http://127.0.0.1:{args.port}/v1/basal",
                data=json.dumps(body).encode("utf-8"),
                headers={"Content-Type": "application/json"},
            )
            with urlopen(request, timeout=120) as response:
                result = json.load(response)
            answer = result["answers"]["decision"]
            probs = answer["probabilities"]
            if set(probs) != set(keys) or result["usage"]["branches"] != 1:
                raise ValueError("pilot requires a single branch and the expected option keys")
            predicted = max(keys, key=lambda key: float(probs[key]))
            kind = sample["decision_type"]
            label = keys[sample["ground_truth_index"]]
            for group in ("overall", f"{kind}/{len(keys)}"):
                correct[group] += predicted == label
                total[group] += 1
    if total["overall"] != lock["count"]:
        raise ValueError("pilot record count mismatch")
    n = total["overall"]
    point = correct["overall"] / n
    z = 1.959963984540054
    denominator = 1 + z**2 / n
    center = (point + z**2 / (2 * n)) / denominator
    radius = z * sqrt(point * (1 - point) / n + z**2 / (4 * n**2)) / denominator
    print(f"Overall Wilson 95% CI [{center - radius:.2%}, {center + radius:.2%}]")
    for group, count in sorted(total.items()):
        print(f"{group:15s} {correct[group]:3d}/{count:<3d} {correct[group] / count:.1%}")


if __name__ == "__main__":
    main()
