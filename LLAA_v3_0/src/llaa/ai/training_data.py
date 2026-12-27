"""Patient-safe, local landmark training utilities for LLAA research models.

Manifest format: one JSON object per line with image, patient_id, landmarks,
annotation_status="radiologist_reviewed", annotation_version, and optional geometry.
Landmarks are source-image pixel coordinates keyed by LLAA canonical landmark names
prefixed with image_left. or image_right. Missing landmarks are allowed and masked.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

LANDMARKS = (
    "hip", "femoral_knee", "tibial_knee", "ankle", "femur_shaft_prox",
    "femur_shaft_dist", "tibia_shaft_prox", "tibia_shaft_dist",
    "df_med", "df_lat", "tp_med", "tp_lat",
)
KEYPOINT_NAMES = tuple(
    f"{side}.{name}" for side in ("image_left", "image_right") for name in LANDMARKS
)
INPUT_SIZE = (256, 1024)  # width, height; aspect ratio preserved with letterboxing.
HEATMAP_STRIDE = 4


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_manifest(path: str | Path) -> list[dict[str, Any]]:
    """Read and strictly validate a JSONL annotation manifest."""
    manifest_path = Path(path).expanduser().resolve()
    records: list[dict[str, Any]] = []
    seen: set[str] = set()
    for line_number, raw in enumerate(manifest_path.read_text(encoding="utf-8").splitlines(), 1):
        if not raw.strip() or raw.lstrip().startswith("#"):
            continue
        try:
            item = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise ValueError(f"{manifest_path}:{line_number}: invalid JSON: {exc}") from exc
        for required in ("image", "patient_id", "landmarks", "annotation_status"):
            if required not in item:
                raise ValueError(f"{manifest_path}:{line_number}: missing {required!r}")
        if item["annotation_status"] != "radiologist_reviewed":
            raise ValueError(
                f"{manifest_path}:{line_number}: only radiologist_reviewed labels may train; "
                "AI suggestions and unreviewed points are prohibited."
            )
        if not isinstance(item["patient_id"], str) or not item["patient_id"].strip():
            raise ValueError(f"{manifest_path}:{line_number}: patient_id must be non-empty.")
        image_path = (manifest_path.parent / item["image"]).resolve()
        if not image_path.is_file():
            raise FileNotFoundError(f"{manifest_path}:{line_number}: image not found: {image_path}")
        item["_image_path"] = str(image_path)
        item["_manifest_line"] = line_number
        if "split" in item and item["split"] not in {"train", "validation", "test", "external"}:
            raise ValueError(f"{manifest_path}:{line_number}: invalid split {item['split']!r}")
        if "split" in item and item["split"] not in {"train", "validation", "test", "external"}:
            raise ValueError(f"{manifest_path}:{line_number}: invalid split {item['split']!r}")
        item["_image_sha256"] = _sha256(image_path)
        identity = item.get("image_id") or item["_image_sha256"]
        if identity in seen:
            raise ValueError(f"{manifest_path}:{line_number}: duplicate image identity {identity!r}")
        seen.add(identity)
        if not isinstance(item["landmarks"], dict):
            raise ValueError(f"{manifest_path}:{line_number}: landmarks must be an object.")
        for name, point in item["landmarks"].items():
            if name not in KEYPOINT_NAMES:
                raise ValueError(f"{manifest_path}:{line_number}: unknown landmark {name!r}")
            if (not isinstance(point, (list, tuple)) or len(point) != 2
                    or not np.isfinite(np.asarray(point, dtype=float)).all()):
                raise ValueError(f"{manifest_path}:{line_number}: invalid point for {name!r}")
        records.append(item)
    if not records:
        raise ValueError("The training manifest contains no annotated images.")
    patients = {r["patient_id"] for r in records}
    if len(patients) < 3:
        raise ValueError("At least three distinct patients are required for patient-level splits.")
    return records


def patient_split(records: list[dict[str, Any]], seed: int = 2026) -> dict[str, list[dict[str, Any]]]:
    """Use official source splits when complete; otherwise make a deterministic patient split."""
    declared = {r.get("split") for r in records}
    if declared - {None}:
        if None in declared:
            raise ValueError("Manifest mixes declared and missing split fields.")
        assigned: dict[str, set[str]] = {}
        for row in records:
            assigned.setdefault(row["patient_id"], set()).add(row["split"])
        conflicts = {patient: values for patient, values in assigned.items() if len(values) > 1}
        if conflicts:
            raise ValueError(f"Patient leakage across declared splits: {conflicts}")
        return {
            "train": [r for r in records if r["split"] == "train"],
            "validation": [r for r in records if r["split"] == "validation"],
            "test": [r for r in records if r["split"] == "test"],
        }
    patients = sorted({r["patient_id"] for r in records},
                      key=lambda value: hashlib.sha256(f"{seed}:{value}".encode()).hexdigest())
    if len(patients) < 3:
        raise ValueError("At least three patients are required.")
    n = len(patients)
    n_test = max(1, round(n * 0.10))
    n_val = max(1, round(n * 0.10))
    if n_test + n_val >= n:
        n_test, n_val = 1, 1
    test_ids = set(patients[:n_test])
    val_ids = set(patients[n_test:n_test + n_val])
    train_ids = set(patients[n_test + n_val:])
    return {
        "train": [r for r in records if r["patient_id"] in train_ids],
        "validation": [r for r in records if r["patient_id"] in val_ids],
        "test": [r for r in records if r["patient_id"] in test_ids],
    }


def load_grayscale(path: str | Path) -> tuple[np.ndarray, dict[str, Any]]:
    """Load PNG/TIFF or DICOM locally and return display-normalized uint8 pixels + geometry."""
    path = Path(path)
    geometry: dict[str, Any] = {"source_format": path.suffix.lower().lstrip(".")}
    if path.suffix.lower() in {".dcm", ".dicom"}:
        import pydicom
        from pydicom.pixel_data_handlers.util import apply_modality_lut, apply_voi_lut
        ds = pydicom.dcmread(str(path))
        pixels = np.asarray(ds.pixel_array)
        if pixels.ndim != 2:
            raise ValueError(f"Only single-frame 2D images are supported: {path}")
        pixels = apply_modality_lut(pixels, ds)
        try:
            pixels = apply_voi_lut(pixels, ds)
        except Exception:
            pass
        pixels = np.asarray(pixels, dtype=np.float32)
        finite = pixels[np.isfinite(pixels)]
        if finite.size == 0:
            raise ValueError(f"DICOM contains no finite pixels: {path}")
        lo, hi = np.percentile(finite, [0.5, 99.5])
        if hi <= lo:
            raise ValueError(f"DICOM has no usable display dynamic range: {path}")
        pixels = np.clip((pixels - lo) / (hi - lo), 0, 1)
        if str(getattr(ds, "PhotometricInterpretation", "")) == "MONOCHROME1":
            pixels = 1.0 - pixels
        image = np.round(pixels * 255).astype(np.uint8)
        geometry.update({
            "pixel_spacing": list(getattr(ds, "PixelSpacing", [])) or None,
            "image_position_patient": list(getattr(ds, "ImagePositionPatient", [])) or None,
            "image_orientation_patient": list(getattr(ds, "ImageOrientationPatient", [])) or None,
            "frame_of_reference_uid": str(getattr(ds, "FrameOfReferenceUID", "")) or None,
            "photometric_interpretation": str(getattr(ds, "PhotometricInterpretation", "")),
            "series_instance_uid": str(getattr(ds, "SeriesInstanceUID", "")) or None,
        })
    else:
        with Image.open(path) as source:
            image = np.asarray(source.convert("L"), dtype=np.uint8)
    if image.ndim != 2 or min(image.shape) < 2:
        raise ValueError(f"Expected a valid 2D grayscale image: {path}")
    geometry["source_shape"] = [int(image.shape[0]), int(image.shape[1])]
    geometry["source_sha256"] = _sha256(path)
    return image, geometry


def letterbox(image: np.ndarray, points: dict[str, Any] | None = None):
    """Aspect-preserving resize to model canvas; return image and reversible transform."""
    from PIL import Image as PILImage
    width, height = INPUT_SIZE
    src_h, src_w = image.shape
    scale = min(width / src_w, height / src_h)
    out_w, out_h = max(1, round(src_w * scale)), max(1, round(src_h * scale))
    resized = np.asarray(
        PILImage.fromarray(image).resize((out_w, out_h), PILImage.Resampling.BILINEAR),
        dtype=np.uint8,
    )
    left, top = (width - out_w) // 2, (height - out_h) // 2
    canvas = np.zeros((height, width), dtype=np.uint8)
    canvas[top:top + out_h, left:left + out_w] = resized
    transform = {
        "scale": scale, "left": left, "top": top,
        "source_width": src_w, "source_height": src_h,
        "resized_width": out_w, "resized_height": out_h,
    }
    mapped = {}
    if points is not None:
        for name, point in points.items():
            x, y = map(float, point)
            if not (0 <= x < src_w and 0 <= y < src_h):
                raise ValueError(f"Landmark {name} lies outside the source image: {(x, y)}")
            mapped[name] = [x * scale + left, y * scale + top]
    return canvas, transform, mapped


def split_summary(splits: dict[str, list[dict[str, Any]]]) -> dict[str, Any]:
    summary = {}
    for name, records in splits.items():
        summary[name] = {
            "images": len(records),
            "patients": len({r["patient_id"] for r in records}),
            "annotated_keypoints": sum(len(r["landmarks"]) for r in records),
        }
    return summary
