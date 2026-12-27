"""Convert the gated LLRFormer LabelMe dataset into a provenance-rich LLAA JSONL manifest.

This converter does not claim source annotations are radiologist-reviewed. It marks
them source_annotated_pending_adjudication, which the training loader intentionally
rejects until an LLAA reviewer verifies the ontology and coordinates.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path, PureWindowsPath

from PIL import Image

SPLITS = {"train": "train", "val": "validation", "test": "test", "external": "external"}
IMAGE_EXTENSIONS = (".jpeg", ".jpg", ".png")


def load_patient_map(path: Path) -> dict[str, str]:
    with path.open(newline="", encoding="utf-8-sig") as stream:
        rows = csv.DictReader(stream)
        if not {"image_stem", "patient_id"}.issubset(rows.fieldnames or []):
            raise ValueError("Patient map CSV must have image_stem,patient_id columns.")
        result = {}
        for row in rows:
            stem, patient = row["image_stem"].strip(), row["patient_id"].strip()
            if not stem or not patient or stem in result:
                raise ValueError(f"Invalid or duplicate patient-map row: {row}")
            result[stem] = patient
    return result


def locate_image(annotation: Path, image_path: str) -> Path:
    relative = PureWindowsPath(image_path).as_posix()
    candidates = [(annotation.parent.parent / "images" / Path(relative).name),
                  annotation.parent / Path(relative).name]
    candidates.extend(annotation.parent.parent.joinpath("images", annotation.stem + ext)
                      for ext in IMAGE_EXTENSIONS)
    for candidate in candidates:
        if candidate.is_file():
            return candidate.resolve()
    raise FileNotFoundError(f"No matching image for LabelMe annotation: {annotation}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True,
                        help="Extracted dataset root containing train/val/test/external folders.")
    parser.add_argument("--label-map", type=Path, required=True,
                        help="JSON object mapping exact LabelMe labels to LLAA keypoint names; use null to ignore.")
    parser.add_argument("--patient-map", type=Path, required=True,
                        help="CSV with image_stem,patient_id. Patient IDs must be stable and pseudonymous.")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    root = args.root.expanduser().resolve()
    if (root / "data" / "train").is_dir():
        root = root / "data"
    label_map = json.loads(args.label_map.read_text(encoding="utf-8"))
    if not isinstance(label_map, dict) or not label_map:
        parser.error("--label-map must be a non-empty JSON object.")
    allowed = {
        f"{side}.{name}"
        for side in ("image_left", "image_right")
        for name in (
            "hip", "femoral_knee", "tibial_knee", "ankle", "femur_shaft_prox",
            "femur_shaft_dist", "tibia_shaft_prox", "tibia_shaft_dist",
            "df_med", "df_lat", "tp_med", "tp_lat",
        )
    }
    invalid = {value for value in label_map.values() if value is not None and value not in allowed}
    if invalid:
        parser.error(f"Label map contains invalid LLAA keypoint names: {sorted(invalid)}")
    patients = load_patient_map(args.patient_map)
    records, report = [], {"annotations": 0, "mapped_points": 0, "ignored_shapes": 0,
                           "missing_patient_ids": [], "split_counts": {}}

    for folder, split in SPLITS.items():
        annotation_dir = root / folder / "annotations"
        if folder == "external":
            annotation_dir = root / "external" / "external" / "annotations"
        if not annotation_dir.exists():
            if folder in {"train", "val", "test"}:
                raise FileNotFoundError(f"Required dataset annotation directory missing: {annotation_dir}")
            continue
        for annotation in sorted(annotation_dir.glob("*.json")):
            data = json.loads(annotation.read_text(encoding="utf-8"))
            stem = annotation.stem
            patient_id = patients.get(stem)
            if not patient_id:
                report["missing_patient_ids"].append(stem)
                continue
            image_path = locate_image(annotation, str(data.get("imagePath", annotation.stem)))
            with Image.open(image_path) as image:
                width, height = image.size
            if int(data.get("imageWidth", width)) != width or int(data.get("imageHeight", height)) != height:
                raise ValueError(f"LabelMe dimensions do not match image pixels: {annotation}")

            points = {}
            seen_labels = set()
            for shape in data.get("shapes", []):
                label = str(shape.get("label", "")).strip()
                if label not in label_map or label_map[label] is None:
                    report["ignored_shapes"] += 1
                    continue
                target_name = label_map[label]
                if label in seen_labels:
                    raise ValueError(f"Duplicate LabelMe keypoint label {label!r}: {annotation}")
                seen_labels.add(label)
                shape_type = shape.get("shape_type")
                coordinates = shape.get("points", [])
                if shape_type == "point" and len(coordinates) == 1:
                    point = coordinates[0]
                elif shape_type == "circle" and len(coordinates) == 2:
                    point = coordinates[0]
                else:
                    raise ValueError(f"Unsupported shape for keypoint {label!r}: {annotation}")
                if len(point) != 2:
                    raise ValueError(f"Invalid point coordinates for {label!r}: {annotation}")
                x, y = float(point[0]), float(point[1])
                if not (0 <= x < width and 0 <= y < height):
                    raise ValueError(f"Point outside image bounds for {label!r}: {annotation}")
                if target_name in points:
                    raise ValueError(f"Multiple source labels map to {target_name!r}: {annotation}")
                points[target_name] = [x, y]

            records.append({
                "image": str(image_path.relative_to(args.output.expanduser().resolve().parent))
                    if image_path.is_relative_to(args.output.expanduser().resolve().parent)
                    else str(image_path),
                "image_id": stem,
                "patient_id": patient_id,
                "split": split,
                "annotation_status": "source_annotated_pending_adjudication",
                "annotation_version": "LLRFormer-LabelMe-source",
                "source_dataset": "YANG1568279/full_length_lower_limb_radiographs_with_metallic_implants",
                "source_annotation": str(annotation),
                "source_image_width": width,
                "source_image_height": height,
                "landmarks": points,
            })
            report["annotations"] += 1
            report["mapped_points"] += len(points)
            report["split_counts"][split] = report["split_counts"].get(split, 0) + 1

    if report["missing_patient_ids"]:
        raise ValueError(
            f"{len(report['missing_patient_ids'])} images lack patient IDs in the mapping CSV. "
            f"Examples: {report['missing_patient_ids'][:8]}"
        )
    if not records:
        raise ValueError("No matching annotated images were imported.")
    output = args.output.expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as stream:
        for record in records:
            stream.write(json.dumps(record, ensure_ascii=False) + "\n")
    report_path = output.with_suffix(".report.json")
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({"manifest": str(output), "report": str(report_path), **report}, indent=2))


if __name__ == "__main__":
    main()
