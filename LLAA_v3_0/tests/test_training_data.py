from __future__ import annotations

import json

import numpy as np
import pytest
from PIL import Image

from llaa.ai.training_data import (
    KEYPOINT_NAMES, letterbox, patient_split, read_manifest,
)


def _write_dataset(tmp_path, statuses=None):
    rows = []
    statuses = statuses or ["radiologist_reviewed"] * 4
    for index, status in enumerate(statuses):
        image_path = tmp_path / f"case_{index}.png"
        Image.fromarray(np.full((100, 40), index * 20, dtype=np.uint8)).save(image_path)
        rows.append({
            "image": image_path.name,
            "image_id": f"image-{index}",
            "patient_id": f"patient-{index}",
            "annotation_status": status,
            "annotation_version": "test-v1",
            "landmarks": {"image_left.hip": [20.0, 10.0]},
        })
    manifest = tmp_path / "manifest.jsonl"
    manifest.write_text("\n".join(json.dumps(row) for row in rows), encoding="utf-8")
    return manifest


def test_manifest_accepts_reviewed_partial_labels(tmp_path):
    manifest = _write_dataset(tmp_path)
    rows = read_manifest(manifest)
    assert len(rows) == 4
    assert rows[0]["_image_sha256"]
    assert rows[0]["landmarks"]["image_left.hip"] == [20.0, 10.0]


def test_manifest_rejects_unreviewed_ai_suggestions(tmp_path):
    manifest = _write_dataset(
        tmp_path, ["radiologist_reviewed", "suggested", "radiologist_reviewed", "radiologist_reviewed"]
    )
    with pytest.raises(ValueError, match="only radiologist_reviewed"):
        read_manifest(manifest)


def test_manifest_rejects_unknown_landmark(tmp_path):
    manifest = _write_dataset(tmp_path)
    rows = manifest.read_text(encoding="utf-8").splitlines()
    row = json.loads(rows[0])
    row["landmarks"] = {"image_left.generic_knee": [20, 10]}
    rows[0] = json.dumps(row)
    manifest.write_text("\n".join(rows), encoding="utf-8")
    with pytest.raises(ValueError, match="unknown landmark"):
        read_manifest(manifest)


def test_patient_split_has_no_patient_leakage(tmp_path):
    rows = read_manifest(_write_dataset(tmp_path))
    splits = patient_split(rows, seed=7)
    patient_sets = [set(row["patient_id"] for row in splits[name])
                    for name in ("train", "validation", "test")]
    assert patient_sets[0].isdisjoint(patient_sets[1])
    assert patient_sets[0].isdisjoint(patient_sets[2])
    assert patient_sets[1].isdisjoint(patient_sets[2])
    assert splits["external"] == []
    assert set.union(*patient_sets) == {row["patient_id"] for row in rows}


def test_letterbox_preserves_aspect_and_maps_points():
    image = np.zeros((100, 50), dtype=np.uint8)
    canvas, transform, points = letterbox(image, {"image_left.hip": [25, 50]})
    assert canvas.shape == (1024, 256)
    assert transform["scale"] == pytest.approx(5.12)
    assert points["image_left.hip"][0] == pytest.approx(128.0)
    assert points["image_left.hip"][1] == pytest.approx(512.0)
    assert len(KEYPOINT_NAMES) == 24


def test_letterbox_rejects_out_of_image_point():
    image = np.zeros((100, 50), dtype=np.uint8)
    with pytest.raises(ValueError, match="outside the source"):
        letterbox(image, {"image_left.hip": [50, 20]})


def test_official_splits_are_preserved_and_patient_leakage_rejected(tmp_path):
    manifest = _write_dataset(tmp_path)
    rows = [json.loads(line) for line in manifest.read_text(encoding="utf-8").splitlines()]
    rows[0]["split"] = "train"
    rows[1]["split"] = "validation"
    rows[2]["split"] = "test"
    rows[3]["split"] = "train"
    extra_image = tmp_path / "case_external.png"
    Image.fromarray(np.full((100, 40), 80, dtype=np.uint8)).save(extra_image)
    rows.append({
        "image": extra_image.name,
        "image_id": "image-external",
        "patient_id": "patient-external",
        "annotation_status": "radiologist_reviewed",
        "annotation_version": "test-v1",
        "split": "external",
        "landmarks": {"image_left.hip": [20.0, 10.0]},
    })
    manifest.write_text("\n".join(json.dumps(row) for row in rows), encoding="utf-8")
    loaded = read_manifest(manifest)
    splits = patient_split(loaded)
    assert len(splits["train"]) == 2
    assert len(splits["validation"]) == 1
    assert len(splits["test"]) == 1
    assert len(splits["external"]) == 1
    assert splits["external"][0]["patient_id"] == "patient-external"

    rows[1]["patient_id"] = rows[0]["patient_id"]
    manifest.write_text("\n".join(json.dumps(row) for row in rows), encoding="utf-8")
    with pytest.raises(ValueError, match="Patient leakage"):
        patient_split(read_manifest(manifest))
