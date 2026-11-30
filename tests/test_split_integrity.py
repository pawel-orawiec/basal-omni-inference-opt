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
    draft = json.loads((tmp_path / "basal-mm-v1.draft.json").read_bytes())
    pilot = json.loads((tmp_path / "pilot.manifest.json").read_bytes())
    assert draft["status"] == pilot["status"] == "draft"
    frozen = json.loads((BUILDER.parents[1] / "frozen/basal-mm-v1.lock.json").read_bytes())
    assert frozen == {**draft, "status": "frozen"}
    assert not (tmp_path / "basal-mm-v1.lock.json").exists()
    seen: dict[str, set[str]] = {
        key: set() for key in ("sample_id", "source_group_id", "image_sha256", "perceptual")
    }
    for name, count in (("cal_fit", 500), ("val_eval", 800), ("pilot", 100)):
        manifest = (pilot if name == "pilot" else draft)["splits"][name]
        records = (tmp_path / f"{name}.jsonl").read_bytes()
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
            path = tmp_path / relative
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
