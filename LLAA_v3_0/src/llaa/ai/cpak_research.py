"""Local adapter for pitt-cic/Automated-CPAK-Measurement.

The upstream MIT-licensed U-Net architecture is reproduced here. No checkpoint is
bundled or downloaded: a separately supplied checkpoint is required. The model
was trained on OAI-derived PNG images, not arbitrary DICOM presentation pipelines;
this adapter uses LLAA's DICOM-aware presentation image as a controlled first
approximation and records that preprocessing choice. All results are suggestions.
"""
from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from llaa.ai.base import LandmarkSuggestionProvider
from llaa.display import dicom_display_uint8, raster_display_uint8
from llaa.domain import CoordinateFrame, Landmark, ReviewStatus, SourceImage


CPAK_UPSTREAM = "https://github.com/pitt-cic/Automated-CPAK-Measurement"
CPAK_CODE_LICENSE = "MIT"
CPAK_KEYPOINTS = (
    "femoral_head_center",
    "knee_center_femoral",
    "knee_center_tibial",
    "ankle_center",
    "inner_upper",
    "outer_upper",
    "inner_lower",
    "outer_lower",
)
CPAK_TO_LLAA = {
    "femoral_head_center": ("hip", "Femoral head centre."),
    "knee_center_femoral": ("femoral_knee", "Femoral knee reference point."),
    "knee_center_tibial": ("tibial_knee", "Tibial knee reference point."),
    "ankle_center": ("ankle", "Ankle centre."),
    "inner_upper": ("df_med", "Inner = toward body centre; mapped to medial distal femoral endpoint."),
    "outer_upper": ("df_lat", "Outer = away from body centre; mapped to lateral distal femoral endpoint."),
    "inner_lower": ("tp_med", "Inner = toward body centre; mapped to medial proximal tibial endpoint."),
    "outer_lower": ("tp_lat", "Outer = away from body centre; mapped to lateral proximal tibial endpoint."),
}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def validate_cpak_orientation(source: SourceImage) -> str:
    """Check that raw pixel columns/rows match the upstream frontal-image convention.

    The upstream model assumes the patient's right leg is on the image-left and
    that increasing columns run toward patient-left. DICOM geometry is used to
    reject reversed or non-frontal orientation rather than silently swapping
    medial/lateral semantics.
    """
    modality = str(source.metadata.get("modality", "")).upper()
    orientation = source.geometry.image_orientation_patient
    if modality == "RASTER":
        return "raster_assumed_standard_frontal_presentation"
    if orientation is None or len(orientation) != 6:
        raise ValueError(
            "CPAK requires ImageOrientationPatient to verify standard frontal "
            "laterality; this DICOM has no usable orientation metadata."
        )
    values = np.asarray(orientation, dtype=float)
    if not np.isfinite(values).all():
        raise ValueError("CPAK cannot verify non-finite ImageOrientationPatient values.")
    column_direction = values[:3]
    row_direction = values[3:]
    if column_direction[0] <= 0.5 or row_direction[2] >= -0.5:
        raise ValueError(
            "This DICOM's ImageOrientationPatient does not match the CPAK model's "
            "expected frontal convention (image-left=patient-right, increasing "
            "columns toward patient-left, increasing rows toward feet). No "
            "canonical landmark suggestions were created."
        )
    return "DICOM_orientation_matches_standard_frontal_laterality"


def map_cpak_predictions(
    side: str,
    points_xy: Sequence[Sequence[float]],
    confidence: Sequence[float],
    *,
    image_width: int,
    image_height: int,
    input_width: int = 384,
    input_height: int = 2688,
    model_id: str = "cpak-unset",
) -> list[Landmark]:
    """Map normalized leg-crop coordinates into source-image pixels.

    Upstream convention: the image-left half is the right leg and is not flipped;
    the image-right half is the left leg and is horizontally flipped for inference.
    Its annotation tool defines 'inner' as toward the body centre.
    """
    if side not in {"image_left", "image_right"}:
        raise ValueError(f"Unknown image side: {side}")
    if len(points_xy) != len(CPAK_KEYPOINTS) or len(confidence) != len(CPAK_KEYPOINTS):
        raise ValueError("CPAK output must contain exactly eight points and eight confidence values.")
    if image_width < 2 or image_height < 2 or image_width % 2:
        raise ValueError("CPAK requires an even-width bilateral radiograph.")
    half_width = image_width // 2
    mapped: list[Landmark] = []
    for name, point, score in zip(CPAK_KEYPOINTS, points_xy, confidence):
        x, y = float(point[0]), float(point[1])
        score = float(score)
        if not np.isfinite([x, y, score]).all():
            raise ValueError(f"CPAK returned non-finite output for {name}.")
        if not (0 <= x <= input_width - 1 and 0 <= y <= input_height - 1):
            raise ValueError(f"CPAK returned an out-of-input coordinate for {name}: {(x, y)}")
        if not 0.0 <= score <= 1.0:
            raise ValueError(f"CPAK heatmap peak is outside [0, 1] for {name}: {score}")
        if side == "image_left":
            source_x = x * half_width / input_width
        else:
            unflipped_x = input_width - 1 - x
            source_x = half_width + unflipped_x * half_width / input_width
        source_y = y * image_height / input_height
        canonical, definition = CPAK_TO_LLAA[name]
        mapped.append(Landmark(
            f"{side}.{canonical}",
            float(source_x),
            float(source_y),
            CoordinateFrame.PIXEL,
            ReviewStatus.SUGGESTED,
            score,
            "pitt-cic Automated-CPAK U-Net research model",
            model_id,
            f"{definition} Raw heatmap peak={score:.4f}; confidence is not calibrated. "
            "Verify the point against LLAA's anatomical definition.",
        ))
    return mapped


def _build_model(torch: Any, *, base_channels: int, output_scale: int):
    """Build the upstream U-Net graph without importing its AWS application."""
    from torch import nn
    from torch.nn import functional as F

    class ConvBlock(nn.Module):
        def __init__(self, in_channels, out_channels):
            super().__init__()
            self.conv = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
                nn.BatchNorm2d(out_channels),
                nn.ReLU(inplace=True),
                nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1),
                nn.BatchNorm2d(out_channels),
                nn.ReLU(inplace=True),
            )
        def forward(self, x):
            return self.conv(x)

    class EncoderBlock(nn.Module):
        def __init__(self, in_channels, out_channels):
            super().__init__()
            self.conv = ConvBlock(in_channels, out_channels)
            self.pool = nn.MaxPool2d(2)
        def forward(self, x):
            features = self.conv(x)
            return features, self.pool(features)

    class DecoderBlock(nn.Module):
        def __init__(self, in_channels, out_channels):
            super().__init__()
            self.upsample = nn.ConvTranspose2d(in_channels, out_channels, 2, stride=2)
            self.conv = ConvBlock(out_channels * 2, out_channels)
        def forward(self, x, skip):
            x = self.upsample(x)
            if x.shape != skip.shape:
                x = F.interpolate(x, size=skip.shape[2:], mode="bilinear", align_corners=False)
            return self.conv(torch.cat([x, skip], dim=1))

    class UNetWithIntermediateSupervision(nn.Module):
        def __init__(self):
            super().__init__()
            b = base_channels
            self.output_scale = output_scale
            self.enc1 = EncoderBlock(1, b)
            self.enc2 = EncoderBlock(b, b * 2)
            self.enc3 = EncoderBlock(b * 2, b * 4)
            self.enc4 = EncoderBlock(b * 4, b * 8)
            self.bottleneck = ConvBlock(b * 8, b * 16)
            self.dec4 = DecoderBlock(b * 16, b * 8)
            self.aux_head4 = nn.Conv2d(b * 8, 8, kernel_size=1)
            self.dec3 = DecoderBlock(b * 8, b * 4)
            if output_scale <= 2:
                self.dec2 = DecoderBlock(b * 4, b * 2)
                self.aux_head2 = nn.Conv2d(b * 2, 8, kernel_size=1)
            else:
                self.dec2 = None
                self.aux_head2 = None
            if output_scale == 1:
                self.dec1 = DecoderBlock(b * 2, b)
                self.out_conv = nn.Conv2d(b, 8, kernel_size=1)
            elif output_scale == 2:
                self.dec1 = None
                self.out_conv = nn.Conv2d(b * 2, 8, kernel_size=1)
            elif output_scale == 4:
                self.dec1 = None
                self.out_conv = nn.Conv2d(b * 4, 8, kernel_size=1)
            else:
                raise ValueError(f"Unsupported CPAK output scale: {output_scale}")

        def forward(self, x, return_aux=False):
            skip1, x = self.enc1(x)
            skip2, x = self.enc2(x)
            skip3, x = self.enc3(x)
            skip4, x = self.enc4(x)
            x = self.bottleneck(x)
            x = self.dec4(x, skip4)
            aux4 = self.aux_head4(x) if return_aux else None
            x = self.dec3(x, skip3)
            if self.output_scale <= 2:
                x = self.dec2(x, skip2)
                aux2 = self.aux_head2(x) if return_aux else None
            else:
                aux2 = None
            if self.output_scale == 1:
                x = self.dec1(x, skip1)
            output = self.out_conv(x)
            if return_aux:
                return output, aux4, aux2
            return output

    return UNetWithIntermediateSupervision()


class CPAKResearchProvider(LandmarkSuggestionProvider):
    """Local-only CPAK U-Net inference; a separately supplied checkpoint is required."""

    provider_id = "pitt-cic-automated-cpak-unet"

    def __init__(
        self,
        checkpoint_path: str | Path,
        *,
        enable_research_only: bool = False,
        device: str | None = None,
    ):
        if not enable_research_only:
            raise PermissionError("CPAK is experimental; explicitly enable research mode.")
        import torch

        self.torch = torch
        self.path = Path(checkpoint_path).expanduser()
        if not self.path.is_file():
            raise FileNotFoundError(f"CPAK checkpoint not found: {self.path}")
        self.weight_sha256 = _sha256(self.path)
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        checkpoint = torch.load(self.path, map_location=self.device, weights_only=True)
        if isinstance(checkpoint, dict) and isinstance(checkpoint.get("model_state_dict"), dict):
            state = checkpoint["model_state_dict"]
        elif isinstance(checkpoint, dict) and isinstance(checkpoint.get("state_dict"), dict):
            state = checkpoint["state_dict"]
        elif isinstance(checkpoint, dict):
            state = checkpoint
        else:
            raise ValueError("Unsupported CPAK checkpoint format; expected a state dict or training checkpoint.")
        args = checkpoint.get("args", {}) if isinstance(checkpoint, dict) else {}
        if not isinstance(args, dict):
            args = {}
        self.input_width = int(args.get("width", 384))
        self.input_height = int(args.get("height", 2688))
        self.base_channels = int(args.get("base_channels", 16))
        self.heatmap_scale = int(args.get("heatmap_scale", 2))
        if (self.input_width <= 0 or self.input_height <= 0
                or self.input_width % 16 or self.input_height % 16
                or self.heatmap_scale not in {1, 2, 4}):
            raise ValueError("Unsupported CPAK checkpoint dimensions or heatmap scale.")
        self.model = _build_model(
            torch, base_channels=self.base_channels, output_scale=self.heatmap_scale
        )
        self.model.load_state_dict(state, strict=True)
        self.model.to(self.device).eval()
        self.last_diagnostics: dict[str, Any] = {}

    def describe(self) -> dict[str, Any]:
        return {
            "provider_id": self.provider_id,
            "upstream": CPAK_UPSTREAM,
            "source_license": CPAK_CODE_LICENSE,
            "weights_license": "not supplied by upstream repository; confirm separately",
            "checkpoint": str(self.path),
            "checkpoint_sha256": self.weight_sha256,
            "input_width_height": [self.input_width, self.input_height],
            "heatmap_scale": self.heatmap_scale,
            "base_channels": self.base_channels,
            "device": str(self.device),
            "pretrained_weights_in_upstream_repo": False,
            "clinical_status": "experimental_not_validated_for_clinical_use",
            "policy": "suggestions_only; radiologist_review_required; no_auto_accept",
        }

    @staticmethod
    def _presentation_image(source: SourceImage) -> np.ndarray:
        if str(source.metadata.get("modality", "")).upper() == "RASTER":
            return raster_display_uint8(source.pixels)
        return dicom_display_uint8(source.pixels, source.metadata)

    def suggest(self, source: SourceImage) -> list[Landmark]:
        orientation_status = validate_cpak_orientation(source)
        if source.pixels.shape[1] % 2:
            raise ValueError(
                "CPAK upstream preprocessing assumes equal-width image halves; "
                "this radiograph has an odd number of columns."
            )
        image = self._presentation_image(source)
        height, width = image.shape
        half = width // 2
        if half < 16 or height < 16:
            raise ValueError("Radiograph is too small for CPAK model preprocessing.")
        # Match upstream's PIL bilinear resize and 8-bit /255 normalization.
        from PIL import Image as PILImage
        input_arrays = []
        crop_left = image[:, :half]
        crop_right = image[:, half:]
        for crop, flip in ((crop_left, False), (crop_right, True)):
            leg = PILImage.fromarray(crop)
            if flip:
                leg = leg.transpose(PILImage.Transpose.FLIP_LEFT_RIGHT)
            resized = leg.resize(
                (self.input_width, self.input_height), PILImage.Resampling.BILINEAR
            )
            input_arrays.append(np.asarray(resized, dtype=np.float32) / 255.0)

        torch = self.torch
        predictions = []
        diagnostics = {
            "source_shape_rows_columns": [height, width],
            "image_orientation_patient": source.geometry.image_orientation_patient,
            "orientation_validation": orientation_status,
            "presentation_preprocessing": (
                "LLAA DICOM-aware display transform (or decoded raster grayscale), "
                "then upstream PIL bilinear resize and divide by 255"
            ),
            "model_input_shape": [1, 1, self.input_height, self.input_width],
            "normalization": "uint8 presentation image / 255.0",
            "leg_order": [
                "image_left (right leg): no horizontal flip",
                "image_right (left leg): horizontal flip before inference and coordinate unflip after",
            ],
            "outputs": [],
        }
        with torch.no_grad():
            for side, array in (("image_left", input_arrays[0]), ("image_right", input_arrays[1])):
                tensor = torch.from_numpy(array).unsqueeze(0).unsqueeze(0).to(self.device)
                heatmaps = self.model(tensor, return_aux=False)
                if heatmaps.ndim != 4 or heatmaps.shape[0] != 1 or heatmaps.shape[1] != 8:
                    raise ValueError(f"Unexpected CPAK heatmap tensor shape: {tuple(heatmaps.shape)}")
                heatmaps = torch.clamp(heatmaps, 0.0, 1.0)
                expected_h = self.input_height // self.heatmap_scale
                expected_w = self.input_width // self.heatmap_scale
                if tuple(heatmaps.shape[2:]) != (expected_h, expected_w):
                    raise ValueError(
                        f"CPAK heatmap dimensions {tuple(heatmaps.shape[2:])} do not match "
                        f"checkpoint scale expectation {(expected_h, expected_w)}."
                    )
                flat = heatmaps.reshape(1, 8, -1)
                indices = torch.argmax(flat, dim=-1)[0]
                ys = torch.div(indices, expected_w, rounding_mode="floor")
                xs = indices % expected_w
                points = torch.stack(
                    [xs.float() * self.heatmap_scale, ys.float() * self.heatmap_scale], dim=-1
                ).cpu().numpy()
                peaks = torch.max(flat, dim=-1).values[0]
                if not torch.isfinite(heatmaps).all() or torch.any(peaks <= 0):
                    raise ValueError(
                        f"CPAK produced a non-finite or empty heatmap for {side}; "
                        "no landmark suggestions were created for this image."
                    )
                peaks = peaks.cpu().numpy()
                predictions.append((points, peaks))
                diagnostics["outputs"].append({
                    "side": side,
                    "heatmap_shape": list(heatmaps.shape),
                    "heatmap_peak_values": [round(float(v), 5) for v in peaks],
                    "peak_values_are_calibrated_confidence": False,
                    "coordinates_model_input_pixels": [
                        [round(float(x), 2), round(float(y), 2)] for x, y in points
                    ],
                })

        model_id = f"{self.provider_id}:sha256={self.weight_sha256}"
        suggestions = []
        for side, (points, peaks) in zip(("image_left", "image_right"), predictions):
            suggestions.extend(map_cpak_predictions(
                side, points, peaks,
                image_width=width, image_height=height,
                input_width=self.input_width, input_height=self.input_height,
                model_id=model_id,
            ))
        self.last_diagnostics = diagnostics
        return suggestions
