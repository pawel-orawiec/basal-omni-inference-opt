import hashlib
import json
import subprocess
import sys
from pathlib import Path

from PIL import Image

BUILDER = Path(__file__).resolve().parents[1] / "benchmarks/scripts/build_dataset.py"


def test_draft_manifests_and_split_isolation(tmp_path: Path) -> None:
    command = [sys.executable, str(BUILDER), "--output", str(tmp_path)]
    subprocess.run(command, check=True)
    subprocess.run([*command, "--pilot"], check=True)
    subprocess.run([*command, "--followup"], check=True)
    subprocess.run([*command, "--v2"], check=True)
    draft = json.loads((tmp_path / "basal-mm-v1.draft.json").read_bytes())
    pilot = json.loads((tmp_path / "pilot.manifest.json").read_bytes())
    assert draft["status"] == pilot["status"] == "draft"
    frozen = json.loads((BUILDER.parents[1] / "frozen/basal-mm-v1.lock.json").read_bytes())
    assert frozen == {**draft, "status": "frozen"}
    assert not (tmp_path / "basal-mm-v1.lock.json").exists()
    seen: dict[str, set[str]] = {
        key: set() for key in ("sample_id", "source_group_id", "image_sha256", "perceptual")
    }
    followup = tmp_path / "followup"
    new_pilot = json.loads((followup / "pilot.manifest.json").read_bytes())
    v2_root = tmp_path / "v2"
    v2 = json.loads((v2_root / "basal-mm-v2.draft.json").read_bytes())
    v2_lock = json.loads((BUILDER.parents[1] / "frozen/basal-mm-v2.lock.json").read_bytes())
    assert v2_lock == {**v2, "status": "frozen"}
    for name, count, root, dataset in (
        ("cal_fit", 500, tmp_path, draft),
        ("val_eval", 800, tmp_path, draft),
        ("pilot", 100, tmp_path, pilot),
        ("pilot", 500, followup, new_pilot),
        ("cal_fit", 500, v2_root, v2),
        ("val_eval", 800, v2_root, v2),
    ):
        manifest = dataset["splits"][name]
        records = (root / f"{name}.jsonl").read_bytes()
        assert hashlib.sha256(records).hexdigest() == manifest["records_sha256"]
        assert manifest["count"] == count
        assert manifest["decision_types"] == {
            "choice": count // 2,
            "yes/no": count * 3 // 10,
            "score": count // 5,
        }
        lines = records.splitlines()
        assert len(lines) == count
        assert len(manifest["images"]) == count
        for line in lines:
            row = json.loads(line)
            assert row["split"] == name
            assert 0 <= row["ground_truth_index"] < len(row["options"])
            relative = row["image_relpath"]
            path = root / relative
            assert hashlib.sha256(path.read_bytes()).hexdigest() == row["image_sha256"]
            assert manifest["images"][relative] == row["image_sha256"]
            with Image.open(path) as image:
                assert image.size == (row["image_width"], row["image_height"])
                assert image.format == row["image_format"]
                thumbnail = image.convert("RGB").resize((24, 24), Image.Resampling.BILINEAR)
                perceptual = bytes(channel // 8 for channel in thumbnail.tobytes())
            row["perceptual"] = hashlib.sha256(perceptual).hexdigest()
            for key, values in seen.items():
                assert row[key] not in values, f"duplicate {key} for {row['sample_id']}"
                values.add(row[key])
