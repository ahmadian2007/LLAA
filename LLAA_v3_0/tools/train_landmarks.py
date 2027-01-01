"""Train an experimental LLAA bilateral landmark heatmap model locally.

Example:
  py -3.14 tools/train_landmarks.py --manifest data/annotations/train.jsonl --output models/llaa_landmarks.pt

The script never uploads images. Only radiologist-reviewed annotations are accepted.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from llaa.ai.training_data import (  # noqa: E402
    HEATMAP_STRIDE, INPUT_SIZE, KEYPOINT_NAMES, letterbox, load_grayscale,
    patient_split, read_manifest, split_summary,
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def build_targets(points: dict[str, list[float]], torch, sigma: float = 2.0):
    width, height = INPUT_SIZE
    hm_w, hm_h = width // HEATMAP_STRIDE, height // HEATMAP_STRIDE
    yy, xx = np.mgrid[0:hm_h, 0:hm_w]
    targets = np.zeros((len(KEYPOINT_NAMES), hm_h, hm_w), dtype=np.float32)
    visible = np.zeros(len(KEYPOINT_NAMES), dtype=np.float32)
    for index, name in enumerate(KEYPOINT_NAMES):
        if name not in points:
            continue
        x, y = points[name]
        cx, cy = x / HEATMAP_STRIDE, y / HEATMAP_STRIDE
        targets[index] = np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * sigma ** 2))
        visible[index] = 1.0
    return torch.from_numpy(targets), torch.from_numpy(visible)


def make_model(torch):
    from torch import nn
    class Block(nn.Module):
        def __init__(self, a, b):
            super().__init__()
            self.net = nn.Sequential(
                nn.Conv2d(a, b, 3, padding=1, bias=False),
                nn.BatchNorm2d(b), nn.ReLU(inplace=True),
                nn.Conv2d(b, b, 3, padding=1, bias=False),
                nn.BatchNorm2d(b), nn.ReLU(inplace=True),
            )
        def forward(self, x):
            return self.net(x)
    class LandmarkNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.enc1 = Block(1, 16)
            self.pool1 = nn.MaxPool2d(2)
            self.enc2 = Block(16, 32)
            self.pool2 = nn.MaxPool2d(2)
            self.body = Block(32, 64)
            self.head = nn.Sequential(
                nn.Conv2d(64, 32, 3, padding=1), nn.ReLU(inplace=True),
                nn.Conv2d(32, len(KEYPOINT_NAMES), 1),
            )
        def forward(self, x):
            x = self.enc1(x)
            x = self.enc2(self.pool1(x))
            x = self.body(self.pool2(x))
            return self.head(x)
    return LandmarkNet()


def make_dataset(records, torch):
    class LandmarkDataset(torch.utils.data.Dataset):
        def __init__(self, rows):
            self.rows = rows
        def __len__(self):
            return len(self.rows)
        def __getitem__(self, index):
            row = self.rows[index]
            image, _geometry = load_grayscale(row["_image_path"])
            canvas, _transform, points = letterbox(image, row["landmarks"])
            target, visible = build_targets(points, torch)
            tensor = torch.from_numpy(canvas.astype(np.float32) / 255.0)[None, ...]
            return tensor, target, visible
    return LandmarkDataset(records)


def run_epoch(model, loader, optimizer, torch, device, train: bool):
    model.train(train)
    total_loss, batches = 0.0, 0
    errors, count = 0.0, 0
    for images, targets, visible in loader:
        images = images.to(device)
        targets = targets.to(device)
        visible = visible.to(device)
        with torch.set_grad_enabled(train):
            predictions = model(images)
            # Treat each landmark heatmap as a spatial probability distribution.
            # This avoids the severe all-background imbalance of plain pixelwise MSE.
            logits = predictions.flatten(start_dim=2)
            target_distribution = targets.flatten(start_dim=2)
            target_distribution = target_distribution / target_distribution.sum(
                dim=-1, keepdim=True
            ).clamp_min(1e-12)
            per_keypoint = -(
                target_distribution * torch.log_softmax(logits, dim=-1)
            ).sum(dim=-1)
            weights = visible.sum(dim=1).clamp_min(1.0)
            loss = ((per_keypoint * visible).sum(dim=1) / weights).mean()
            if train:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
        total_loss += float(loss.detach().cpu())
        batches += 1
        with torch.no_grad():
            for batch_index in range(images.shape[0]):
                for key_index in range(len(KEYPOINT_NAMES)):
                    if visible[batch_index, key_index] < 0.5:
                        continue
                    pred = predictions[batch_index, key_index].argmax().item()
                    py, px = divmod(pred, predictions.shape[-1])
                    truth = targets[batch_index, key_index].argmax().item()
                    ty, tx = divmod(truth, targets.shape[-1])
                    errors += float(np.hypot(px - tx, py - ty) * HEATMAP_STRIDE)
                    count += 1
    return {"loss": total_loss / max(1, batches),
            "mean_keypoint_error_input_px": errors / count if count else None,
            "keypoints_evaluated": count}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    args = parser.parse_args()
    if args.epochs < 1 or args.batch_size < 1:
        parser.error("--epochs and --batch-size must be positive")

    import torch
    from torch.utils.data import DataLoader

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available.")
    device = torch.device(
        "cuda" if args.device == "cuda" or (args.device == "auto" and torch.cuda.is_available())
        else "cpu"
    )

    manifest_path = args.manifest.expanduser().resolve()
    records = read_manifest(manifest_path)
    splits = patient_split(records, args.seed)
    if not splits["train"] or not splits["validation"] or not splits["test"]:
        raise ValueError("Patient split produced an empty partition; add more reviewed patients.")
    print(json.dumps({"device": str(device), "split": split_summary(splits)}, indent=2))

    train_loader = DataLoader(make_dataset(splits["train"], torch),
                              batch_size=args.batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(make_dataset(splits["validation"], torch),
                            batch_size=1, shuffle=False, num_workers=0)
    test_loader = DataLoader(make_dataset(splits["test"], torch),
                             batch_size=1, shuffle=False, num_workers=0)
    external_loader = (
        DataLoader(make_dataset(splits["external"], torch),
                   batch_size=1, shuffle=False, num_workers=0)
        if splits["external"] else None
    )
    model = make_model(torch).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)
    best_val = float("inf")
    best_state = None
    history = []
    for epoch in range(1, args.epochs + 1):
        train_metrics = run_epoch(model, train_loader, optimizer, torch, device, True)
        val_metrics = run_epoch(model, val_loader, None, torch, device, False)
        history.append({"epoch": epoch, "train": train_metrics, "validation": val_metrics})
        print(json.dumps(history[-1]))
        if val_metrics["loss"] < best_val:
            best_val = val_metrics["loss"]
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    if best_state is None:
        raise RuntimeError("Training did not produce a valid checkpoint.")
    model.load_state_dict(best_state)
    test_metrics = run_epoch(model, test_loader, None, torch, device, False)
    # The source-defined external cohort is kept entirely separate from model
    # selection and the ordinary held-out test set.
    external_metrics = (
        run_epoch(model, external_loader, None, torch, device, False)
        if external_loader is not None else None
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    image_provenance = []
    for row in records:
        _pixels, geometry = load_grayscale(row["_image_path"])
        image_provenance.append({
            "image_sha256": row["_image_sha256"],
            "patient_id": row["patient_id"],
            "annotation_version": row.get("annotation_version"),
            "annotation_status": row["annotation_status"],
            "geometry": geometry,
        })
    checkpoint = {
        "model_state_dict": best_state,
        "image_provenance": image_provenance,
        "args": {"width": INPUT_SIZE[0], "height": INPUT_SIZE[1],
                 "heatmap_stride": HEATMAP_STRIDE, "keypoint_names": list(KEYPOINT_NAMES),
                 "seed": args.seed, "epochs": args.epochs, "learning_rate": args.learning_rate},
        "manifest_sha256": sha256(manifest_path),
        "split_patient_ids": {
            name: sorted({r["patient_id"] for r in rows}) for name, rows in splits.items()
        },
        "split_summary": split_summary(splits),
        "history": history,
        "held_out_test": test_metrics,
        "external_validation": external_metrics,
        "device": str(device),
        "clinical_status": "research_only_requires_external_validation_and_radiologist_review",
    }
    torch.save(checkpoint, args.output)
    print(json.dumps({"checkpoint": str(args.output.resolve()),
                      "checkpoint_sha256": sha256(args.output),
                      "held_out_test": test_metrics,
                      "external_validation": external_metrics}, indent=2))


if __name__ == "__main__":
    main()
