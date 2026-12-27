"""Optional ETRO Lnd-Sgm local research inference adapter.

This adapter requires user-supplied, hash-verified research checkpoints.
It performs ROI detection and region-specific segmentation locally. Outputs
remain unapproved suggestions and use model-specific landmark keys until a
radiologist validates the mapping to LLAA's canonical landmarks.

Weights are CC BY-NC-SA 4.0 and explicitly research-only. This module is
not for diagnosis or clinical decisions.
"""
from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import numpy as np
import SimpleITK as sitk

from llaa.domain import CoordinateFrame, Landmark, ReviewStatus, SourceImage
from llaa.ai.base import LandmarkSuggestionProvider
from llaa.ai.etro_unet import ETROUNet


ETRO_WEIGHT_SHA256 = {
    "femur": "9045440d39877231904500fa49265d3dd723b4cf7e850fbe6cf7587ce0a18173",
    "knee": "84ec3fa4fb88df535deaeaaffc32f86aa63f869a76af306b3fa9bb152ebba4bc",
    "ankle": "e3f9e7ebef6b2c0512ccd804c9b52673d8af71f17fb8ea483d42908d2b665d46",
    "roi": "ac0e38e6a212f767e2b6b0521d8a689f179481af56c86e1acc1b31fe06a5612e",
}
JOINT_CHANNELS = {"femur": 1, "knee": 5, "ankle": 2}
ROI_LABELS = {1: "hip", 2: "diaphysis", 3: "knee", 4: "ankle"}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _load_state_dict(path: Path, expected_hash: str, device):
    if not path.is_file():
        raise FileNotFoundError(f"Research checkpoint not found: {path}")
    actual = _sha256(path)
    if actual.lower() != expected_hash.lower():
        raise ValueError(f"Checkpoint SHA-256 mismatch for {path.name}: {actual}")
    import torch
    # weights_only=True prevents arbitrary Python object deserialization.
    state = torch.load(path, map_location=device, weights_only=True)
    if isinstance(state, dict) and "state_dict" in state and isinstance(state["state_dict"], dict):
        state = state["state_dict"]
    if not isinstance(state, dict):
        raise ValueError(f"Unsupported checkpoint structure: {path.name}")
    return state, actual


def _rescale_full_image(source: SourceImage) -> np.ndarray:
    x = source.pixels.astype(np.float32)
    slope = float(source.metadata.get("rescale_slope", 1.0))
    intercept = float(source.metadata.get("rescale_intercept", 0.0))
    x = x * slope + intercept
    lo, hi = float(np.min(x)), float(np.max(x))
    if hi <= lo:
        raise ValueError("The radiograph has no usable intensity range.")
    return np.clip((x - lo) * (255.0 / (hi - lo)), 0, 255).astype(np.float32)


def _resample_array(array: np.ndarray, size_xy: tuple[int, int], spacing_xy=(1.0, 1.0)) -> np.ndarray:
    """SimpleITK B-spline resampling matching the upstream 2D size/spacing approach."""
    height, width = array.shape
    image = sitk.GetImageFromArray(array.astype(np.float32))
    image.SetSpacing(tuple(float(v) for v in spacing_xy))
    out_w, out_h = size_xy
    out_spacing = (
        width * spacing_xy[0] / out_w,
        height * spacing_xy[1] / out_h,
    )
    resampler = sitk.ResampleImageFilter()
    resampler.SetSize([out_w, out_h])
    resampler.SetOutputSpacing(out_spacing)
    resampler.SetOutputOrigin(image.GetOrigin())
    resampler.SetOutputDirection(image.GetDirection())
    resampler.SetTransform(sitk.Transform(2, sitk.sitkIdentity))
    resampler.SetInterpolator(sitk.sitkBSpline)
    resampler.SetDefaultPixelValue(0.0)
    return sitk.GetArrayFromImage(resampler.Execute(image)).astype(np.float32)


def _largest_component_centroid(probability: np.ndarray) -> tuple[float, float, float] | None:
    if probability.ndim != 2 or not np.isfinite(probability).all():
        return None
    peak = float(np.max(probability))
    floor = float(np.min(probability))
    if peak < 0.20:
        return None
    threshold = max((peak + floor) / 2.0, 0.20)
    binary = (probability > threshold).astype(np.uint8)
    if not binary.any():
        return None
    labels = sitk.ConnectedComponent(sitk.GetImageFromArray(binary))
    stats = sitk.LabelShapeStatisticsImageFilter()
    stats.Execute(labels)
    label_ids = list(stats.GetLabels())
    if not label_ids:
        return None
    largest = max(label_ids, key=stats.GetNumberOfPixels)
    mask = sitk.GetArrayFromImage(labels) == largest
    weights = probability[mask].astype(np.float64)
    if weights.size == 0 or float(weights.sum()) <= 1e-12:
        return None
    yy, xx = np.nonzero(mask)
    cx = float(np.sum(xx * weights) / np.sum(weights))
    cy = float(np.sum(yy * weights) / np.sum(weights))
    confidence = float(np.max(probability[mask]))
    return cx, cy, confidence


class ETROResearchPipeline(LandmarkSuggestionProvider):
    """Local ROI detector + U-Net segmentation pipeline; research-only."""

    provider_id = "etro-mit-lnd-sgm-segmentation-research"

    def __init__(
        self,
        roi_weights: str | Path,
        femur_weights: str | Path,
        knee_weights: str | Path,
        ankle_weights: str | Path,
        *,
        enable_research_only: bool = False,
        device: str | None = None,
        roi_score_threshold: float = 0.05,
    ):
        if not enable_research_only:
            raise PermissionError(
                "ETRO model weights are CC BY-NC-SA 4.0 and research-only. "
                "Explicitly enable research mode before loading them."
            )
        import torch
        import torchvision

        self.torch = torch
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.roi_score_threshold = float(roi_score_threshold)
        paths = {
            "roi": Path(roi_weights), "femur": Path(femur_weights),
            "knee": Path(knee_weights), "ankle": Path(ankle_weights),
        }
        self.weight_hashes: dict[str, str] = {}
        self.last_rois = None
        self.last_diagnostics: list[dict[str, Any]] = []

        roi_state, self.weight_hashes["roi"] = _load_state_dict(
            paths["roi"], ETRO_WEIGHT_SHA256["roi"], self.device
        )
        self.roi_model = torchvision.models.detection.fasterrcnn_resnet50_fpn(
            weights=None, weights_backbone=None, num_classes=5
        )
        self.roi_model.load_state_dict(roi_state, strict=True)
        self.roi_model.to(self.device).eval()

        self.joint_models: dict[str, Any] = {}
        for joint in ("femur", "knee", "ankle"):
            state, self.weight_hashes[joint] = _load_state_dict(
                paths[joint], ETRO_WEIGHT_SHA256[joint], self.device
            )
            model = ETROUNet(JOINT_CHANNELS[joint])
            model.load_state_dict(state, strict=True)
            model.to(self.device).eval()
            self.joint_models[joint] = model

    def describe(self) -> dict[str, Any]:
        return {
            "provider_id": self.provider_id,
            "upstream": "https://github.com/ETRO-MIT/LowerLimbMalalignment-Lnd-Sgm",
            "upstream_revision": "d882c9263d7fa1ba96aa9508c5508d1b9f4e1220",
            "weights_license": "CC BY-NC-SA 4.0",
            "clinical_status": "research_only_not_for_diagnosis_or_clinical_decisions",
            "device": str(self.device),
            "weight_sha256": dict(self.weight_hashes),
            "pretrained_network_downloads": False,
        }

    def _detect_rois(self, source: SourceImage, intensity: np.ndarray) -> dict[str, dict[str, tuple[float, float, float, float]]]:
        torch = self.torch
        model_image = _resample_array(intensity, (1400, 4200))
        tensor = torch.from_numpy(np.stack([model_image / 255.0] * 3, axis=0)).float().to(self.device)
        with torch.no_grad():
            prediction = self.roi_model([tensor])[0]
        boxes = prediction["boxes"].detach().cpu().numpy()
        labels = prediction["labels"].detach().cpu().numpy()
        scores = prediction["scores"].detach().cpu().numpy()
        h, w = source.pixels.shape
        grouped: dict[int, list[tuple[float, tuple[float, float, float, float]]]] = {
            1: [], 2: [], 3: [], 4: []
        }
        raw_scores: dict[int, list[float]] = {1: [], 2: [], 3: [], 4: []}
        for box, label, score in zip(boxes, labels, scores):
            label = int(label)
            if label in grouped:
                raw_scores[label].append(float(score))
            if label in grouped and float(score) >= self.roi_score_threshold:
                x1, y1, x2, y2 = (float(v) for v in box)
                # Detector input is 1400 pixels wide by 4200 pixels high.
                mapped = (
                    x1 * w / 1400.0, y1 * h / 4200.0,
                    x2 * w / 1400.0, y2 * h / 4200.0,
                )
                grouped[label].append((float(score), mapped))
        output: dict[str, dict[str, tuple[float, float, float, float]]] = {
            "image_left": {}, "image_right": {}
        }
        for label, name in ROI_LABELS.items():
            # Match the upstream detector's post-processing: TorchVision's
            # default score floor (0.05), then retain its two highest-scoring
            # detections for each class. The former LLAA 0.50 cutoff was much
            # stricter than the released pipeline and could discard the
            # contralateral hip even when the upstream detector had proposed it.
            candidates = sorted(grouped[label], key=lambda item: item[0], reverse=True)[:2]
            if len(candidates) != 2:
                diagnostic = [
                    round(float(score), 4) for score in sorted(
                        raw_scores[label], reverse=True
                    )[:8]
                ]
                raise RuntimeError(
                    f"ROI detector returned {len(candidates)} {name} boxes at score "
                    f">={self.roi_score_threshold:.2f}; expected two. "
                    f"Available top scores: {diagnostic}. "
                    "No missing contralateral ROI was fabricated; automatic landmark "
                    "localization was stopped."
                )
            candidates.sort(key=lambda item: (item[1][0] + item[1][2]) / 2.0)
            left_box, right_box = candidates[0][1], candidates[1][1]
            image_width = source.pixels.shape[1]
            left_center = (left_box[0] + left_box[2]) / 2.0
            right_center = (right_box[0] + right_box[2]) / 2.0
            if right_center - left_center < image_width * 0.10:
                raise RuntimeError(
                    f"Detected {name} boxes are not convincingly bilateral "
                    f"(horizontal center separation {right_center - left_center:.1f}px). "
                    "Review the ROI detector output; landmark localization was stopped."
                )
            output["image_left"][name] = left_box
            output["image_right"][name] = right_box
        return output

    def _predict_roi(
        self, source: SourceImage, joint: str,
        box: tuple[float, float, float, float], side: str,
        intensity: np.ndarray,
    ) -> list[Landmark]:
        torch = self.torch
        x1, y1, x2, y2 = box
        h, w = source.pixels.shape
        ix1, iy1 = max(0, int(np.floor(x1))), max(0, int(np.floor(y1)))
        ix2, iy2 = min(w, int(np.ceil(x2))), min(h, int(np.ceil(y2)))
        if ix2 - ix1 < 8 or iy2 - iy1 < 8:
            raise ValueError(f"Invalid {side} {joint} ROI: {box}")
        crop = intensity[iy1:iy2, ix1:ix2]
        row_spacing, col_spacing = source.geometry.pixel_spacing or (1.0, 1.0)
        crop_512 = _resample_array(crop, (512, 512), (col_spacing, row_spacing))
        tensor = torch.from_numpy(np.stack([crop_512 / 255.0] * 3, axis=0)).float().unsqueeze(0).to(self.device)
        with torch.no_grad():
            logits = self.joint_models[joint](tensor)
            probability = torch.sigmoid(logits)[0].detach().cpu().numpy()

        suggestions: list[Landmark] = []
        channel_diagnostics = []
        for channel in range(probability.shape[0]):
            channel_probability = probability[channel]
            centroid = _largest_component_centroid(channel_probability)
            channel_diagnostics.append({
                "channel": int(channel),
                "max_probability": round(float(np.max(channel_probability)), 5),
                "mean_probability": round(float(np.mean(channel_probability)), 5),
                "localized_component": centroid is not None,
            })
            if centroid is None:
                continue
            cx, cy, confidence = centroid
            source_x = ix1 + cx * (ix2 - ix1) / 512.0
            source_y = iy1 + cy * (iy2 - iy1) / 512.0
            if joint == "femur":
                key = f"{side}_hip_center_etro_candidate"
            elif joint == "knee":
                key = f"{side}_knee_etro_channel_{channel}"
            else:
                key = f"{side}_ankle_etro_endpoint_{channel}"
            suggestions.append(Landmark(
                key, source_x, source_y, CoordinateFrame.PIXEL,
                ReviewStatus.SUGGESTED, confidence,
                source="ETRO-MIT Lnd-Sgm research model",
                model_id=f"{self.provider_id}:{joint}:sha256={self.weight_hashes[joint]}",
                notes=(
                    "Model-specific landmark channel; mapping to LLAA canonical landmark "
                    "semantics is not approved. Review and relabel manually."
                ),
            ))
        self.last_diagnostics.append({
            "side": side,
            "region": joint,
            "roi_xyxy_source_pixels": [round(float(v), 1) for v in box],
            "suggestion_count": len(suggestions),
            "channels": channel_diagnostics,
        })
        return suggestions

    def suggest_with_rois(self, source: SourceImage) -> tuple[dict[str, dict[str, tuple[float, float, float, float]]], list[Landmark]]:
        intensity = _rescale_full_image(source)
        rois = self._detect_rois(source, intensity)
        suggestions: list[Landmark] = []
        self.last_diagnostics = []
        for side in ("image_left", "image_right"):
            for joint in ("femur", "knee", "ankle"):
                suggestions.extend(self._predict_roi(source, joint, rois[side][ROI_LABELS[{"femur": 1, "knee": 3, "ankle": 4}[joint]]], side, intensity))
        self.last_rois = rois
        return rois, suggestions

    def suggest(self, source: SourceImage) -> list[Landmark]:
        _, suggestions = self.suggest_with_rois(source)
        return suggestions
