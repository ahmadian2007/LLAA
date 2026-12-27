"""Inspect LLRFormer LabelMe files without training or changing source data."""
from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    root = args.root.expanduser().resolve()
    if (root / "data" / "train").is_dir():
        root = root / "data"
    split_dirs = {
        "train": root / "train" / "annotations",
        "validation": root / "val" / "annotations",
        "test": root / "test" / "annotations",
        "external": root / "external" / "external" / "annotations",
    }
    labels = Counter()
    shape_types = Counter()
    per_file_counts = Counter()
    examples = defaultdict(list)
    errors = []
    total = 0
    for split, directory in split_dirs.items():
        if not directory.exists():
            if split != "external":
                errors.append(f"Missing annotation directory: {directory}")
            continue
        for path in sorted(directory.glob("*.json")):
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
                shapes = data.get("shapes", [])
                total += 1
                per_file_counts[len(shapes)] += 1
                seen = set()
                for shape in shapes:
                    label = str(shape.get("label", "")).strip()
                    labels[label] += 1
                    shape_types[str(shape.get("shape_type", ""))] += 1
                    seen.add(label)
                    if len(examples[label]) < 3:
                        examples[label].append(path.name)
                if len(seen) != len(shapes):
                    errors.append(f"Duplicate labels in {path.name}")
            except Exception as exc:
                errors.append(f"{path}: {exc}")
    report = {
        "dataset_root": str(root),
        "annotation_files": total,
        "shape_count_distribution": dict(per_file_counts),
        "label_counts": dict(sorted(labels.items())),
        "shape_type_counts": dict(shape_types),
        "label_examples": dict(examples),
        "errors": errors,
        "note": "This is an inventory only. It does not infer laterality or map source labels to LLAA landmarks.",
    }
    output = args.output.expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
