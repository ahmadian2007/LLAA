"""Optional local ETRO-MIT Segmentation-Guided Coordinate Regression provider.

The model definitions below are adapted from ETRO-MIT/LowerLimbMalalignment-SGR
(Apache-2.0). Network-pretrained initializations are deliberately disabled:
the verified local checkpoints must provide all learned parameters.

Important: the upstream checkpoints are CC BY-NC-SA 4.0, research-only, and
not validated for clinical use. All outputs are suggestions requiring review.
"""
from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import numpy as np
import SimpleITK as sitk

from llaa.ai.base import LandmarkSuggestionProvider
from llaa.domain import CoordinateFrame, Landmark, ReviewStatus, SourceImage


SGR_UPSTREAM = "https://github.com/ETRO-MIT/LowerLimbMalalignment-SGR"
SGR_WEIGHT_FILES = {
    "roi": "ROI_Detection/fll_detection_joints_cv_5_31.pth",
    "hip": "Femur/Best_Run_ep100_bs8_lr1e-05_a0.2.pth",
    "knee": "Knee/Best_Run_ep100_bs8_lr1e-05_a0.2.pth",
    "ankle": "Ankle/Best_Run_ep100_bs8_lr1e-05_a0.2.pth",
    "diaphysis": "Diaphysis/Best_DiceCELoss_lr1e5.pth",
}
ROI_LABELS = {1: "hip", 2: "diaphysis", 3: "knee", 4: "ankle"}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _checkpoint(path: Path, torch: Any, device: Any) -> tuple[dict, str]:
    if not path.is_file():
        raise FileNotFoundError(f"SGR research checkpoint missing: {path}")
    digest = _sha256(path)
    state = torch.load(path, map_location=device, weights_only=True)
    if isinstance(state, dict) and isinstance(state.get("state_dict"), dict):
        state = state["state_dict"]
    if not isinstance(state, dict):
        raise ValueError(f"Unsupported SGR checkpoint format: {path.name}")
    return state, digest


def _resize(array: np.ndarray, size_xy: tuple[int, int], spacing_xy=(1.0, 1.0)) -> np.ndarray:
    """Match upstream size-preserving SimpleITK B-spline resampling."""
    height, width = array.shape
    image = sitk.GetImageFromArray(array.astype(np.float32))
    image.SetSpacing(tuple(float(v) for v in spacing_xy))
    out_w, out_h = size_xy
    out_spacing = (width * spacing_xy[0] / out_w, height * spacing_xy[1] / out_h)
    resampler = sitk.ResampleImageFilter()
    resampler.SetSize([out_w, out_h])
    resampler.SetOutputSpacing(out_spacing)
    resampler.SetOutputOrigin(image.GetOrigin())
    resampler.SetOutputDirection(image.GetDirection())
    resampler.SetTransform(sitk.Transform(2, sitk.sitkIdentity))
    resampler.SetInterpolator(sitk.sitkBSpline)
    resampler.SetDefaultPixelValue(0.0)
    return sitk.GetArrayFromImage(resampler.Execute(image)).astype(np.float32)


def map_sgr_predictions(
    side: str,
    hip_roi_xyxy: tuple[float, float, float, float],
    knee_roi_xyxy: tuple[float, float, float, float],
    ankle_roi_xyxy: tuple[float, float, float, float],
    hip_xy: tuple[float, float],
    knee_xy: tuple[float, ...],
    ankle_xy: tuple[float, ...],
    *,
    model_id: str,
) -> list[Landmark]:
    """Map upstream 512px ROI outputs to source pixels without inventing anatomy.

    Only the femoral-head centre and ankle midpoint are mapped to LLAA canonical
    keys. Knee endpoints/centre and the femoral diaphysis candidate remain
    provider-specific: upstream does not define medial/lateral orientation or
    separate femoral and tibial knee centres in a way LLAA can safely assume.
    """
    if side not in {"image_left", "image_right"}:
        raise ValueError(f"Unknown image side: {side}")
    def full(point, roi):
        x1, y1, x2, y2 = roi
        if x2 <= x1 or y2 <= y1:
            raise ValueError("Invalid source-image ROI.")
        x, y = float(point[0]), float(point[1])
        if not (np.isfinite(x) and np.isfinite(y) and 0 <= x <= 512 and 0 <= y <= 512):
            raise ValueError("SGR returned a non-finite or out-of-ROI coordinate.")
        return (x1 + x * (x2 - x1) / 512.0, y1 + y * (y2 - y1) / 512.0)
    def candidate(name, point, note, roi):
        px, py = full(point, roi)
        return Landmark(
            f"{side}.{name}", px, py, CoordinateFrame.PIXEL,
            ReviewStatus.SUGGESTED, None, "ETRO-MIT SGR research model",
            model_id, note,
        )

    if len(knee_xy) != 10 or len(ankle_xy) != 4:
        raise ValueError("Unexpected SGR output shape: expected 10 knee and 4 ankle coordinates.")
    points = [
        candidate("hip", hip_xy, "Upstream femoral-head centre output; unreviewed AI suggestion.", hip_roi_xyxy),
        candidate(
            "sgr_ankle_endpoint_a", (ankle_xy[0], ankle_xy[1]),
            "First upstream ankle-line endpoint; medial/lateral orientation is not assigned.",
            ankle_roi_xyxy,
        ),
        candidate(
            "sgr_ankle_endpoint_b", (ankle_xy[2], ankle_xy[3]),
            "Second upstream ankle-line endpoint; medial/lateral orientation is not assigned.",
            ankle_roi_xyxy,
        ),
        candidate(
            "ankle",
            ((ankle_xy[0] + ankle_xy[2]) / 2.0, (ankle_xy[1] + ankle_xy[3]) / 2.0),
            "Midpoint of the two upstream ankle-line endpoints; unreviewed AI suggestion.",
            ankle_roi_xyxy,
        ),
    ]
    knee_names = (
        "sgr_femoral_condyle_endpoint_a",
        "sgr_femoral_condyle_endpoint_b",
        "sgr_tibial_plateau_endpoint_a",
        "sgr_tibial_plateau_endpoint_b",
        "sgr_knee_center",
    )
    for index, name in enumerate(knee_names):
        points.append(candidate(
            name, (knee_xy[index * 2], knee_xy[index * 2 + 1]),
            "Provider-specific knee output. Not mapped to LLAA medial/lateral or "
            "femoral_knee/tibial_knee landmarks; radiologist must review and relabel.",
            knee_roi_xyxy,
        ))
    return points


def _build_models(torch: Any, torchvision: Any):
    """Create upstream-compatible model graphs with all network downloads disabled."""
    from torch import nn
    from torch.nn import functional as F
    from torchvision.models.detection.faster_rcnn import FastRCNNPredictor

    class ConvRelu(nn.Module):
        def __init__(self, in_channels, out_channels):
            super().__init__()
            self.conv = nn.Conv2d(in_channels, out_channels, 3, padding=1)
            self.activation = nn.ReLU(inplace=True)
        def forward(self, x):
            return self.activation(self.conv(x))

    class DecoderBlock(nn.Module):
        def __init__(self, in_channels, middle_channels, out_channels):
            super().__init__()
            self.block = nn.Sequential(
                ConvRelu(in_channels, middle_channels),
                nn.ConvTranspose2d(middle_channels, out_channels, 4, stride=2, padding=1),
                nn.ReLU(inplace=True),
            )
        def forward(self, x):
            return self.block(x)

    class UNet16(nn.Module):
        def __init__(self, num_classes=1):
            super().__init__()
            self.num_classes = num_classes
            self.pool = nn.MaxPool2d(2, 2)
            encoder = torchvision.models.vgg16(weights=None).features
            relu = nn.ReLU(inplace=True)
            self.conv1 = nn.Sequential(encoder[0], relu, encoder[2], relu)
            self.conv2 = nn.Sequential(encoder[5], relu, encoder[7], relu)
            self.conv3 = nn.Sequential(encoder[10], relu, encoder[12], relu, encoder[14], relu)
            self.conv4 = nn.Sequential(encoder[17], relu, encoder[19], relu, encoder[21], relu)
            self.conv5 = nn.Sequential(encoder[24], relu, encoder[26], relu, encoder[28], relu)
            self.center = DecoderBlock(512, 512, 256)
            self.dec5 = DecoderBlock(768, 512, 256)
            self.dec4 = DecoderBlock(768, 512, 256)
            self.dec3 = DecoderBlock(512, 256, 64)
            self.dec2 = DecoderBlock(192, 128, 32)
            self.dec1 = ConvRelu(64 + 32, 32)
            self.final = nn.Conv2d(32, num_classes, 1)
        def forward(self, x):
            c1 = self.conv1(x); c2 = self.conv2(self.pool(c1))
            c3 = self.conv3(self.pool(c2)); c4 = self.conv4(self.pool(c3))
            c5 = self.conv5(self.pool(c4))
            center = self.center(self.pool(c5))
            d5 = self.dec5(torch.cat([center, c5], 1))
            d4 = self.dec4(torch.cat([d5, c4], 1))
            d3 = self.dec3(torch.cat([d4, c3], 1))
            d2 = self.dec2(torch.cat([d3, c2], 1))
            d1 = self.dec1(torch.cat([d2, c1], 1))
            result = self.final(d1)
            return F.log_softmax(result, dim=1) if self.num_classes > 1 else result

    class SGRNetwork16(nn.Module):
        def __init__(self, unet, num_coordinates):
            super().__init__()
            self.net_pretrained = False
            self.num_coordinates = num_coordinates
            self.unet = unet
            self.pool = nn.MaxPool2d(2, 2)
            encoder = torchvision.models.vgg16(weights=None).features
            in_channels = {2: 4, 4: 5, 10: 8}[num_coordinates]
            encoder[0] = nn.Conv2d(in_channels, 64, kernel_size=1, stride=1)
            relu = nn.ReLU(inplace=True)
            self.conv1 = nn.Sequential(encoder[0], relu, encoder[2], relu)
            self.conv2 = nn.Sequential(encoder[5], relu, encoder[7], relu)
            self.conv3 = nn.Sequential(encoder[10], relu, encoder[12], relu, encoder[14], relu)
            self.conv4 = nn.Sequential(encoder[17], relu, encoder[19], relu, encoder[21], relu)
            self.conv5 = nn.Sequential(encoder[24], relu, encoder[26], relu, encoder[28], relu)
            self.fc1 = nn.Sequential(nn.Flatten(), nn.Linear(131072, num_coordinates))
        def forward(self, x):
            masks = self.unet(x)
            cat = torch.cat((x, masks), dim=1)
            c1 = self.conv1(cat); c2 = self.conv2(self.pool(c1))
            c3 = self.conv3(self.pool(c2)); c4 = self.conv4(self.pool(c3))
            c5 = self.conv5(self.pool(c4))
            return masks, self.fc1(self.pool(c5))

    class UNet16V2(nn.Module):
        def __init__(self):
            super().__init__()
            self.num_classes = 1
            self.pool = nn.MaxPool2d(2, 2)
            self.relu = nn.ReLU(inplace=True)
            self.encoder = torchvision.models.vgg16(weights=None).features
            self.conv1 = nn.Sequential(self.encoder[0], self.relu, self.encoder[2], self.relu)
            self.conv2 = nn.Sequential(self.encoder[5], self.relu, self.encoder[7], self.relu)
            self.conv3 = nn.Sequential(self.encoder[10], self.relu, self.encoder[12], self.relu, self.encoder[14], self.relu)
            self.conv4 = nn.Sequential(self.encoder[17], self.relu, self.encoder[19], self.relu, self.encoder[21], self.relu)
            self.conv5 = nn.Sequential(self.encoder[24], self.relu, self.encoder[26], self.relu, self.encoder[28], self.relu)
            self.center = DecoderBlock(512, 512, 256)
            self.dec5 = DecoderBlock(768, 512, 256)
            self.dec4 = DecoderBlock(768, 512, 256)
            self.dec3 = DecoderBlock(512, 256, 64)
            self.dec2 = DecoderBlock(192, 128, 32)
            self.dec1 = ConvRelu(96, 32)
            self.final = nn.Conv2d(32, 1, 1)
        def forward(self, x):
            c1 = self.conv1(x); c2 = self.conv2(self.pool(c1))
            c3 = self.conv3(self.pool(c2)); c4 = self.conv4(self.pool(c3))
            c5 = self.conv5(self.pool(c4))
            center = self.center(self.pool(c5))
            d5 = self.dec5(torch.cat([center, c5], 1))
            d4 = self.dec4(torch.cat([d5, c4], 1))
            d3 = self.dec3(torch.cat([d4, c3], 1))
            d2 = self.dec2(torch.cat([d3, c2], 1))
            d1 = self.dec1(torch.cat([d2, c1], 1))
            return self.final(d1)

    roi = torchvision.models.detection.fasterrcnn_resnet50_fpn(
        weights=None, weights_backbone=None
    )
    in_features = roi.roi_heads.box_predictor.cls_score.in_features
    roi.roi_heads.box_predictor = FastRCNNPredictor(in_features, 5)
    models = {
        "roi": roi,
        "hip": SGRNetwork16(UNet16(1), 2),
        "knee": SGRNetwork16(UNet16(5), 10),
        "ankle": SGRNetwork16(UNet16(2), 4),
        "diaphysis": UNet16V2(),
    }
    return models


class SGRResearchPipeline(LandmarkSuggestionProvider):
    """Local, research-only SGR inference. No internet access occurs at runtime."""

    provider_id = "etro-mit-sgr-landmark-research"

    def __init__(self, weights_dir: str | Path, *, enable_research_only: bool = False, device: str | None = None):
        if not enable_research_only:
            raise PermissionError(
                "SGR checkpoints are CC BY-NC-SA 4.0 research-only. "
                "Explicitly enable research mode before loading them."
            )
        import torch
        import torchvision
        self.torch = torch
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        root = Path(weights_dir).expanduser()
        self.paths = {key: root / relative for key, relative in SGR_WEIGHT_FILES.items()}
        self.weight_hashes = {}
        states = {}
        for key, path in self.paths.items():
            states[key], self.weight_hashes[key] = _checkpoint(path, torch, self.device)
        self.models = _build_models(torch, torchvision)
        for key, model in self.models.items():
            model.load_state_dict(states[key], strict=True)
            model.to(self.device).eval()
        self.last_rois = None
        self.last_diagnostics = []
        self.last_preprocessing_diagnostics = {}
        self.last_prediction_diagnostics = []

    def describe(self) -> dict[str, Any]:
        return {
            "provider_id": self.provider_id,
            "upstream": SGR_UPSTREAM,
            "weights_license": "CC BY-NC-SA 4.0",
            "source_license": "Apache-2.0",
            "clinical_status": "research_only_not_validated_for_clinical_use",
            "device": str(self.device),
            "weight_sha256": dict(self.weight_hashes),
            "pretrained_network_downloads": False,
            "policy": "suggestions_only; radiologist_review_required; no_auto_accept",
        }

    def _intensity(self, source: SourceImage) -> np.ndarray:
        pixels = source.pixels.astype(np.float32)
        pixels = pixels * float(source.metadata.get("rescale_slope", 1.0))
        pixels += float(source.metadata.get("rescale_intercept", 0.0))
        lo, hi = float(np.min(pixels)), float(np.max(pixels))
        if not np.isfinite(lo + hi) or hi <= lo:
            raise ValueError("Radiograph has no usable intensity range.")
        return np.clip((pixels - lo) * (255.0 / (hi - lo)), 0, 255)

    def _rois(self, source: SourceImage, intensity: np.ndarray):
        from llaa.ai.sgr_roi_validation import select_bilateral_rois

        torch = self.torch
        row_spacing, col_spacing = source.geometry.pixel_spacing or (1.0, 1.0)
        resized = _resize(intensity, (1400, 4200), (col_spacing, row_spacing))
        tensor = torch.from_numpy(np.stack([resized / 255.0] * 3)).float().to(self.device)
        with torch.no_grad():
            result = self.models["roi"]([tensor])[0]
        boxes = result["boxes"].detach().cpu().numpy()
        labels = result["labels"].detach().cpu().numpy()
        scores = result["scores"].detach().cpu().numpy()
        height, width = source.pixels.shape
        grouped = {region: [] for region in ROI_LABELS.values()}
        for box, label, score in zip(boxes, labels, scores):
            label = int(label)
            if label in ROI_LABELS and float(score) >= 0.05:
                x1, y1, x2, y2 = map(float, box)
                region = ROI_LABELS[label]
                grouped[region].append((float(score), (
                    x1 * width / 1400.0, y1 * height / 4200.0,
                    x2 * width / 1400.0, y2 * height / 4200.0,
                )))
        try:
            output, self.last_roi_diagnostics = select_bilateral_rois(
                grouped, image_width=width, image_height=height
            )
        except ValueError as exc:
            self.last_roi_diagnostics = getattr(exc, "diagnostics", None) or {
                "error": str(exc),
                "candidate_counts": {name: len(items) for name, items in grouped.items()},
            }
            raise RuntimeError(
                "SGR ROI validation rejected the detector output; no landmarks were inferred. "
                + str(exc)
            ) from exc
        return output

    def _crop_tensor(self, intensity: np.ndarray, box):
        torch = self.torch
        x1, y1, x2, y2 = box
        h, w = intensity.shape
        ix1, iy1 = max(0, int(np.floor(x1))), max(0, int(np.floor(y1)))
        ix2, iy2 = min(w, int(np.ceil(x2))), min(h, int(np.ceil(y2)))
        if ix2 - ix1 < 8 or iy2 - iy1 < 8:
            raise ValueError(f"Invalid SGR ROI: {box}")
        row_spacing, col_spacing = self._current_spacing
        crop = _resize(intensity[iy1:iy2, ix1:ix2], (512, 512), (col_spacing, row_spacing))
        tensor = torch.from_numpy(np.stack([crop / 255.0] * 3)).float().unsqueeze(0).to(self.device)
        return tensor, (ix1, iy1, ix2, iy2)

    def suggest_with_rois(self, source: SourceImage):
        intensity = self._intensity(source)
        row_spacing, col_spacing = source.geometry.pixel_spacing or (1.0, 1.0)
        self._current_spacing = (row_spacing, col_spacing)
        self.last_preprocessing_diagnostics = {
            "source_shape_rows_columns": list(source.pixels.shape),
            "model_roi_input_shape_height_width": [4200, 1400],
            "pixel_spacing_row_column_mm": [row_spacing, col_spacing],
            "photometric_interpretation": source.metadata.get("photometric_interpretation"),
            "rescale_slope": source.metadata.get("rescale_slope", 1.0),
            "rescale_intercept": source.metadata.get("rescale_intercept", 0.0),
            "intensity_min_max": [round(float(np.min(intensity)), 4), round(float(np.max(intensity)), 4)],
            "intensity_percentiles_1_50_99": [
                round(float(v), 4) for v in np.percentile(intensity, [1, 50, 99])
            ],
            "normalization": "upstream_style_global_minmax_0_255_then_divide_255",
            "resampling": "SimpleITK_BSpline_physical_spacing_preserved",
        }
        rois = self._rois(source, intensity)
        suggestions = []
        self.last_diagnostics = []
        self.last_prediction_diagnostics = []
        torch = self.torch
        for side in ("image_left", "image_right"):
            predictions = {}
            boxes = {}
            for region, model_key in (("hip", "hip"), ("knee", "knee"), ("ankle", "ankle")):
                tensor, crop = self._crop_tensor(intensity, rois[side][region])
                with torch.no_grad():
                    probability_maps, coordinates = self.models[model_key](tensor)
                values = coordinates[0].detach().cpu().numpy().astype(float).tolist()
                # Upstream UNet16 returns raw logits for one-channel Femur,
                # but log_softmax for multi-channel Knee/Ankle. Convert each
                # according to its actual head contract for diagnostics only.
                if model_key in {"knee", "ankle"}:
                    probability = torch.exp(probability_maps[0]).detach().cpu().numpy()
                else:
                    probability = torch.sigmoid(probability_maps[0]).detach().cpu().numpy()
                predictions[model_key] = values
                self.last_prediction_diagnostics.append({
                    "side": side,
                    "region": region,
                    "input_shape": list(tensor.shape),
                    "input_min_max": [
                        round(float(tensor.min().item()), 6),
                        round(float(tensor.max().item()), 6),
                    ],
                    "coordinate_outputs_512px": [round(v, 3) for v in values],
                    "segmentation_channels": [
                        {
                            "channel": int(index),
                            "max_probability": round(float(np.max(channel)), 6),
                            "mean_probability": round(float(np.mean(channel)), 6),
                        }
                        for index, channel in enumerate(probability)
                    ],
                })
                x1, y1, x2, y2 = crop
                boxes[region] = (float(x1), float(y1), float(x2), float(y2))
            hip = predictions["hip"]
            knee = predictions["knee"]
            ankle = predictions["ankle"]
            model_id = f"{self.provider_id}:sha256=" + ",".join(
                f"{key}:{value}" for key, value in sorted(self.weight_hashes.items())
            )
            suggestions.extend(map_sgr_predictions(
                side, boxes["hip"], boxes["knee"], boxes["ankle"],
                (hip[0], hip[1]), knee, ankle, model_id=model_id
            ))
            # Preserve the femoral diaphysis segmentation as a clearly named
            # model-specific candidate; upstream extracts only one caudal-row
            # midpoint, not the two shaft landmarks LLAA needs.
            tensor, crop = self._crop_tensor(intensity, rois[side]["diaphysis"])
            with torch.no_grad():
                logits = self.models["diaphysis"](tensor)
                mask = torch.sigmoid(logits[0, 0]).detach().cpu().numpy() > 0.5
            rows = np.flatnonzero(mask.any(axis=1))
            if rows.size:
                row = int(rows[-1])
                cols = np.flatnonzero(mask[row])
                if cols.size:
                    local = (float((cols[0] + cols[-1]) / 2.0), float(row))
                    x1, y1, x2, y2 = crop
                    point = (x1 + local[0] * (x2 - x1) / 512.0,
                             y1 + local[1] * (y2 - y1) / 512.0)
                    suggestions.append(Landmark(
                        f"{side}.sgr_femoral_diaphysis_caudad_center",
                        point[0], point[1], CoordinateFrame.PIXEL,
                        ReviewStatus.SUGGESTED, None, "ETRO-MIT SGR diaphysis segmentation",
                        model_id,
                        "Upstream caudal-most diaphysis-mask midpoint; not mapped to either "
                        "LLAA femoral shaft landmark.",
                    ))
            self.last_diagnostics.append({
                "side": side,
                "regions": {name: [round(v, 1) for v in rois[side][name]] for name in rois[side]},
                "suggestions": sum(item.key.startswith(side + ".") for item in suggestions),
            })
        self.last_rois = rois
        return rois, suggestions

    def suggest(self, source: SourceImage) -> list[Landmark]:
        _, suggestions = self.suggest_with_rois(source)
        return suggestions
