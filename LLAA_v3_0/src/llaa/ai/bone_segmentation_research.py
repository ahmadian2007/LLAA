"""Local YouOnlyLiftOnce femur/tibia segmentation adapter (research only).

The original pipeline uses a bilateral long-leg radiograph, splits it into
unilateral halves, resizes to 128 px wide, vertically pads to 1024 px, applies
CLAHE, and predicts background/femur/tibia classes. LLAA restores each mask
to the original source pixel grid. No landmark inference or measurement is
performed here.
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from llaa.display import dicom_display_uint8, raster_display_uint8
from llaa.domain import SourceImage
from llaa.ai.youonlyliftonce_unet import YouOnlyLiftOnceUNet


MODEL_ID = "youonlyliftonce-bilateral-longleg-unet"
INPUT_WIDTH = 128
INPUT_HEIGHT = 1024
# Provider mask construction writes BGR images with blue=background,
# green=femur, red=tibia. Its Dataset reads those PNGs with PIL (RGB),
# so argmax channels are: 0=tibia, 1=femur, 2=background. LLAA's
# canonical overlay encoding is deliberately different.
PROVIDER_CLASS_TIBIA = 0
PROVIDER_CLASS_FEMUR = 1
PROVIDER_CLASS_BACKGROUND = 2
CLASS_BACKGROUND = 0
CLASS_FEMUR = 1
CLASS_TIBIA = 2


def _provider_to_llaa_labels(predicted: np.ndarray) -> np.ndarray:
    """Map upstream PIL/RGB channel classes to LLAA overlay classes."""
    labels = np.zeros(predicted.shape, dtype=np.uint8)
    labels[predicted == PROVIDER_CLASS_BACKGROUND] = CLASS_BACKGROUND
    labels[predicted == PROVIDER_CLASS_FEMUR] = CLASS_FEMUR
    labels[predicted == PROVIDER_CLASS_TIBIA] = CLASS_TIBIA
    return labels


@dataclass
class BoneSegmentationResult:
    """Class map in original source-image pixel coordinates."""

    labels: np.ndarray
    metadata: dict[str, Any]


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _prepare_halves(image: np.ndarray) -> tuple[list[np.ndarray], dict[str, Any]]:
    """Reproduce the upstream unilateral crop/pad/CLAHE preprocessing."""
    import cv2

    if image.ndim != 2:
        raise ValueError("Expected a single-channel bilateral full-length radiograph.")
    height, width = image.shape
    if width < 16 or height < 16:
        raise ValueError("Radiograph is too small for the research model.")
    resized_height = int(height * 256 / width)
    if resized_height < 16:
        raise ValueError("Radiograph aspect ratio is outside the model's supported range.")
    if resized_height > INPUT_HEIGHT:
        raise ValueError(
            f"Resized image height ({resized_height}) exceeds model input height "
            f"({INPUT_HEIGHT}); refusing to crop anatomy."
        )

    resized = cv2.resize(image, (256, resized_height), interpolation=cv2.INTER_LINEAR)
    top = (INPUT_HEIGHT - resized_height) // 2
    bottom = INPUT_HEIGHT - resized_height - top
    clahe = cv2.createCLAHE(clipLimit=1.0, tileGridSize=(8, 8))
    halves = []
    # The upstream 'right' pipeline uses the first image half without flipping.
    first = resized[:, :128]
    second = cv2.flip(resized[:, 128:], 1)
    for crop in (first, second):
        padded = cv2.copyMakeBorder(
            crop, top, bottom, 0, 0, cv2.BORDER_CONSTANT, value=0
        )
        halves.append(clahe.apply(padded.astype(np.uint8)))
    return halves, {
        "source_shape": [height, width],
        "model_input_shape": [INPUT_HEIGHT, INPUT_WIDTH],
        "resized_shape": [resized_height, 256],
        "vertical_padding": [top, bottom],
        "preprocessing": "resize_width_256; unilateral_halves; second_half_horizontal_flip; zero_pad_height_1024; CLAHE_clip1_grid8",
    }


class YouOnlyLiftOnceResearchPipeline:
    """Safe state-dict-only local inference; no pickle-based model loading."""

    provider_id = MODEL_ID

    def __init__(self, weights_path: str | Path, *, enable_research_only: bool = False,
                 device: str | None = None):
        if not enable_research_only:
            raise PermissionError("Explicitly enable research mode before loading this model.")
        import torch

        self.torch = torch
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        path = Path(weights_path)
        if not path.is_file():
            raise FileNotFoundError(f"Model checkpoint not found: {path}")
        self.weights_sha256 = _sha256(path)
        self.checkpoint_filename = path.name
        # weights_only=True is deliberate: the application never unpickles a
        # serialized Python model object from a checkpoint.
        checkpoint = torch.load(path, map_location=self.device, weights_only=True)
        if isinstance(checkpoint, dict):
            for key in ("state_dict", "model_state_dict", "model"):
                if key in checkpoint and isinstance(checkpoint[key], dict):
                    checkpoint = checkpoint[key]
                    break
        if not isinstance(checkpoint, dict) or not checkpoint:
            raise ValueError(
                "Unsupported checkpoint. Supply a state_dict or a checkpoint containing "
                "'state_dict'/'model_state_dict'. Do not select the upstream whole-model pickle."
            )
        # Remove a common DataParallel prefix without changing tensor contents.
        if all(str(key).startswith("module.") for key in checkpoint):
            checkpoint = {str(key)[7:]: value for key, value in checkpoint.items()}
        self.model = YouOnlyLiftOnceUNet(in_channels=1, out_channels=3, base=32)
        self.model.load_state_dict(checkpoint, strict=True)
        self.model.to(self.device).eval()

    def describe(self) -> dict[str, Any]:
        return {
            "provider_id": self.provider_id,
            "upstream": "https://github.com/YouOnlyLiftOnce/Bone-Segmentation-and-Knee-Alignment-Analysis",
            "upstream_checkpoint": self.checkpoint_filename,
            "checkpoint_sha256": self.weights_sha256,
            "weights_format": "state_dict_only",
            "class_map": {"0": "background", "1": "femur", "2": "tibia"},
            "input_shape": [1, 1, INPUT_HEIGHT, INPUT_WIDTH],
            "device": str(self.device),
            "clinical_status": "research_only_not_for_diagnosis_or_clinical_decisions",
            "pretrained_network_downloads": False,
        }

    def segment(self, source: SourceImage) -> BoneSegmentationResult:
        import cv2
        import torch

        if source.metadata.get("modality") == "RASTER":
            display = raster_display_uint8(source.pixels)
        else:
            display = dicom_display_uint8(source.pixels, source.metadata)
        halves, preprocessing = _prepare_halves(display)
        resized_height = preprocessing["resized_shape"][0]
        top = preprocessing["vertical_padding"][0]
        source_height, source_width = display.shape
        split = source_width // 2
        labels = np.zeros((source_height, source_width), dtype=np.uint8)

        with torch.inference_mode():
            for index, crop in enumerate(halves):
                tensor = torch.from_numpy(crop.astype(np.float32) / 255.0)
                tensor = tensor.unsqueeze(0).unsqueeze(0).to(self.device)
                logits = self.model(tensor)
                if tuple(logits.shape[-2:]) != (INPUT_HEIGHT, INPUT_WIDTH):
                    raise RuntimeError(f"Unexpected model output shape: {tuple(logits.shape)}")
                provider_classes = torch.argmax(logits, dim=1)[0].to("cpu").numpy().astype(np.uint8)
                predicted = _provider_to_llaa_labels(provider_classes)
                unpadded = predicted[top:top + resized_height, :]
                if index == 1:
                    unpadded = cv2.flip(unpadded, 1)
                    x0, x1 = split, source_width
                else:
                    x0, x1 = 0, split
                restored = cv2.resize(
                    unpadded, (x1 - x0, source_height), interpolation=cv2.INTER_NEAREST
                )
                labels[:, x0:x1] = restored

        metadata = {
            **preprocessing,
            "provider_id": self.provider_id,
            "checkpoint_sha256": self.weights_sha256,
            "checkpoint_filename": self.checkpoint_filename,
            "provider_class_map": {
                "0": "tibia (red channel in upstream RGB mask)",
                "1": "femur (green channel in upstream RGB mask)",
                "2": "background (blue channel in upstream RGB mask)",
            },
            "class_map": {"0": "background", "1": "femur", "2": "tibia"},
            "class_mapping_note": (
                "Upstream train.py contains a contradictory comment for class order; "
                "the actual json2mask.py BGR PNG creation plus PIL Dataset RGB loading "
                "establishes provider channels 0=tibia, 1=femur, 2=background."
            ),
            "source_id": source.source_id,
            "source_filename": source.path.name,
            "pixel_spacing_mm": source.geometry.pixel_spacing,
            "calibration_status": source.geometry.calibration.status.value,
            "image_position_patient": source.geometry.image_position_patient,
            "image_orientation_patient": source.geometry.image_orientation_patient,
            "frame_of_reference_uid": source.geometry.frame_of_reference_uid,
            "class_pixel_counts": np.bincount(labels.ravel(), minlength=3).tolist(),
            "output_coordinate_frame": "original_source_pixel_grid",
            "review_status": "unreviewed_research_segmentation",
        }
        return BoneSegmentationResult(labels=labels, metadata=metadata)
