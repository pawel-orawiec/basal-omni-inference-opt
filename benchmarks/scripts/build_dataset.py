"""Generate B0 procedural pilot/draft assets and a content-addressed draft manifest."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
from collections import Counter
from pathlib import Path
from typing import TypedDict

from PIL import Image, ImageDraw

RESOLUTIONS = ((224, 224), (384, 384), (512, 384), (768, 512), (1024, 768), (1280, 720))
SPLITS = {"pilot": (27583, 100), "cal_fit": (91417, 500), "val_eval": (58631, 800)}
DIRECTIONS = (
    "right",
    "right and slightly down",
    "down-right diagonal",
    "down and slightly right",
    "down",
    "down and slightly left",
    "down-left diagonal",
    "left and slightly down",
    "left",
    "left and slightly up",
    "up-left diagonal",
    "up and slightly left",
    "up",
    "up and slightly right",
    "up-right diagonal",
    "right and slightly up",
)


class Sample(TypedDict):
    sample_id: str
    split: str
    source_group_id: str
    decision_type: str
    state_text: str
    question: str
    options: list[str]
    ground_truth_index: int
    image_relpath: str
    image_sha256: str
    image_width: int
    image_height: int
    image_format: str
    source_name: str
    source_license: str


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def render(
    rng: random.Random,
    index: int,
    *,
    followup: bool = False,
) -> tuple[Image.Image, str, str, list[str], int]:
    width, height = RESOLUTIONS[(index // 20 + index % 20) % len(RESOLUTIONS)]
    image = Image.new("RGB", (width, height), tuple(rng.randrange(25, 60) for _ in range(3)))
    draw = ImageDraw.Draw(image)
    unit = min(width, height)
    x = width * rng.uniform(0.40, 0.60)
    y = height * rng.uniform(0.44, 0.56)
    radius = unit * rng.uniform(0.15, 0.30)
    panel = tuple(rng.randrange(75, 135) for _ in range(3))
    draw.rounded_rectangle(
        (x - radius * 1.32, y - radius * 1.1, x + radius * 1.32, y + radius * 1.1),
        radius=max(3, int(unit * 0.025)),
        fill=panel,
        outline="#bbc2c5",
        width=max(1, int(unit * 0.008)),
    )

    if index % 20 < 6:
        # Alternate true and false within each block.
        options = ["yes", "no"]
        target = index % 2
        dark_pad = rng.choice((-1, 1))
        marked_pad = dark_pad if target == 0 else -dark_pad
        for side in (-1, 1):
            px = x + radius * side * 0.54
            r = radius * 0.34
            fill = "#3b4040" if side == dark_pad else "#d2d7d2"
            draw.ellipse((px - r, y - r, px + r, y + r), fill=fill)
            if side == marked_pad:
                mark = r * (rng.uniform(0.34, 0.57) if followup else rng.uniform(0.18, 0.46))
                draw.line(
                    (px - mark, y - mark, px + mark, y + mark),
                    fill="#ed6536",
                    width=max(2, int(unit * 0.009)),
                )
        return image, "yes/no", "Is the orange scratch on the darker pad?", options, target

    if index % 20 < 10:
        options = [str(number) for number in range(1, 6)]
        target = rng.randrange(5)
        active = rng.sample(range(5), target + 1)
        r = radius * (0.19 if followup else 0.16)
        for position in range(5):
            px = x + (position - 2) * radius * 0.43
            py = y + rng.uniform(-0.14, 0.14) * radius
            fill = "#f5ba36" if position in active else "#423a2b"
            draw.ellipse((px - r, py - r, px + r, py + r), fill=fill, outline="#262626")
        return image, "score", "How many amber indicator lights are illuminated?", options, target

    count = (4, 8, 16)[(index + index // 20) % 3]
    if followup:
        count = (4, 8, 4, 8, 4, 16, 8, 4, 8, 16)[(index % 20 - 10 + index // 20) % 10]
    direction = rng.randrange(count)
    options = list(DIRECTIONS[:: 16 // count])
    angle = (direction + rng.uniform(-0.26, 0.26)) * math.tau / count
    target = direction
    draw.ellipse(
        (x - radius, y - radius, x + radius, y + radius),
        fill="#20262b",
        outline="#9fadb4",
    )
    tip = (x + radius * 0.82 * math.cos(angle), y + radius * 0.82 * math.sin(angle))
    draw.line((x, y, *tip), fill="#f2cc5b", width=max(2, int(radius * 0.1)))
    if followup:
        shaft = (x + radius * 0.54 * math.cos(angle), y + radius * 0.54 * math.sin(angle))
        spread = radius * 0.14
        dx, dy = math.sin(angle) * spread, math.cos(angle) * spread
        draw.polygon(
            (tip, (shaft[0] + dx, shaft[1] - dy), (shaft[0] - dx, shaft[1] + dy)), fill="#f2cc5b"
        )
    draw.ellipse((x - 3, y - 3, x + 3, y + 3), fill="#d0d6d8")
    rng.shuffle(options)
    target = options.index(DIRECTIONS[target * (16 // count)])
    return (
        image,
        "choice",
        "Which direction does the yellow pointer extend from the hub?",
        options,
        target,
    )


def build_split(root: Path, split: str, *, followup: bool = False) -> dict[str, object]:
    if followup and split != "pilot":
        raise ValueError("the follow-up candidate supports only independent pilot generation")
    seed, count = (28669, 500) if followup else SPLITS[split]
    rng = random.Random(seed)
    image_dir = root / "images" / split
    image_dir.mkdir(parents=True, exist_ok=True)
    manifest: dict[str, str] = {}
    distribution: Counter[str] = Counter()
    records = root / f"{split}.jsonl"
    with records.open("w", encoding="utf-8", newline="\n") as out:
        for index in range(count):
            image, primitive, question, options, target = render(rng, index, followup=followup)
            edition = "followup" if followup else "v1"
            sample_id = f"mm-{edition}-{split}-{index:04d}"
            suffix = ".jpg" if (index // 20 + index) % 2 == 0 else ".png"
            path = image_dir / (sample_id + suffix)
            encoding = "JPEG" if suffix == ".jpg" else "PNG"
            if encoding == "JPEG":
                image.save(path, format=encoding, quality=88, subsampling=0)
            else:
                image.save(path, format=encoding, compress_level=6)
            relative = path.relative_to(root).as_posix()
            digest = sha256(path)
            manifest[relative] = digest
            distribution[primitive] += 1
            sample = Sample(
                sample_id=sample_id,
                split=split,
                source_group_id=f"panel-{seed}-{index:04d}",
                decision_type=primitive,
                state_text="Inspect the controls on the pictured panel.",
                question=question,
                options=options,
                ground_truth_index=target,
                image_relpath=relative,
                image_sha256=digest,
                image_width=image.width,
                image_height=image.height,
                image_format=encoding,
                source_name=f"procedural-panels-{edition}",
                source_license="CC0-1.0",
            )
            out.write(json.dumps(sample, sort_keys=True) + "\n")
    return {
        "seed": seed,
        "count": count,
        "decision_types": dict(distribution),
        "records_sha256": sha256(records),
        "images": manifest,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("benchmarks/data"))
    parser.add_argument("--pilot", action="store_true", help="generate only the independent pilot")
    parser.add_argument("--followup", action="store_true", help="generate the separate B0 pilot")
    args = parser.parse_args()
    if args.followup:
        root = args.output / "followup"
        manifest = {
            "dataset": "basal-mm-followup",
            "status": "draft",
            "splits": {"pilot": build_split(root, "pilot", followup=True)},
        }
        (root / "pilot.manifest.json").write_text(
            json.dumps(manifest, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        return
    names = ("pilot",) if args.pilot else ("cal_fit", "val_eval")
    splits = {name: build_split(args.output, name) for name in names}
    manifest = {"dataset": "basal-mm-v1", "status": "draft", "splits": splits}
    filename = "pilot.manifest.json" if args.pilot else "basal-mm-v1.draft.json"
    (args.output / filename).write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
