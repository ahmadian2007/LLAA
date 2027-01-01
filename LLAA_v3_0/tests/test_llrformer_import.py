from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import pytest
from PIL import Image

TOOLS = Path(__file__).resolve().parents[1] / "tools"
sys.path.insert(0, str(TOOLS))

from import_llrformer_labelme import main as import_main  # noqa: E402
from llaa.ai.training_data import read_manifest  # noqa: E402


def _make_split(root: Path, split: str, stem: str, patient: str):
    annotation_dir = root / split / "annotations"
    image_dir = root / split / "images"
    annotation_dir.mkdir(parents=True, exist_ok=True)
    image_dir.mkdir(parents=True, exist_ok=True)
    image_path = image_dir / f"{stem}.png"
    Image.new("L", (80, 120), 100).save(image_path)
    annotation = {
        "imagePath": f"{stem}.png",
        "imageWidth": 80,
        "imageHeight": 120,
        "shapes": [
            {"label": "HIP_R", "shape_type": "point", "points": [[20, 15]]},
            {"label": "HIP_L", "shape_type": "circle", "points": [[60, 15], [65, 15]]},
            {"label": "UNUSED", "shape_type": "point", "points": [[40, 60]]},
        ],
    }
    (annotation_dir / f"{stem}.json").write_text(json.dumps(annotation), encoding="utf-8")
    return stem, patient


def test_importer_preserves_splits_and_marks_source_labels_pending(tmp_path, monkeypatch):
    root = tmp_path / "dataset"
    patient_rows = [
        _make_split(root, "train", "case_train", "patient-1"),
        _make_split(root, "val", "case_val", "patient-2"),
        _make_split(root, "test", "case_test", "patient-3"),
    ]
    patient_map = tmp_path / "patients.csv"
    with patient_map.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["image_stem", "patient_id"])
        writer.writerows(patient_rows)
    label_map = tmp_path / "labels.json"
    label_map.write_text(json.dumps({
        "HIP_R": "image_right.hip",
        "HIP_L": "image_left.hip",
        "UNUSED": None,
    }), encoding="utf-8")
    output = tmp_path / "audit" / "source.jsonl"
    monkeypatch.setattr(sys, "argv", [
        "import_llrformer_labelme.py",
        "--root", str(root),
        "--label-map", str(label_map),
        "--patient-map", str(patient_map),
        "--output", str(output),
    ])

    import_main()

    rows = [json.loads(line) for line in output.read_text(encoding="utf-8").splitlines()]
    assert {row["split"] for row in rows} == {"train", "validation", "test"}
    assert all(row["annotation_status"] == "source_annotated_pending_adjudication" for row in rows)
    assert rows[0]["landmarks"]["image_right.hip"] == [20.0, 15.0]
    assert rows[0]["landmarks"]["image_left.hip"] == [60.0, 15.0]
    assert json.loads(output.with_suffix(".report.json").read_text(encoding="utf-8"))[
        "ignored_shapes"
    ] == 3
    with pytest.raises(ValueError, match="only radiologist_reviewed"):
        read_manifest(output)


def test_importer_rejects_two_labels_mapped_to_same_keypoint(tmp_path, monkeypatch):
    root = tmp_path / "dataset"
    patient_rows = [
        _make_split(root, "train", "case_train", "patient-1"),
        _make_split(root, "val", "case_val", "patient-2"),
        _make_split(root, "test", "case_test", "patient-3"),
    ]
    patient_map = tmp_path / "patients.csv"
    with patient_map.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["image_stem", "patient_id"])
        writer.writerows(patient_rows)
    label_map = tmp_path / "labels.json"
    label_map.write_text(json.dumps({
        "HIP_R": "image_right.hip",
        "HIP_L": "image_right.hip",
    }), encoding="utf-8")
    output = tmp_path / "audit" / "source.jsonl"
    monkeypatch.setattr(sys, "argv", [
        "import_llrformer_labelme.py",
        "--root", str(root),
        "--label-map", str(label_map),
        "--patient-map", str(patient_map),
        "--output", str(output),
    ])
    with pytest.raises(ValueError, match="Multiple source labels map"):
        import_main()
