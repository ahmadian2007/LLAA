"""LLAA-owned domain types. Coordinates always declare their reference frame."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import Path
from typing import Any

import numpy as np


class CalibrationStatus(StrEnum):
    VERIFIED_DICOM = "verified_dicom_calibration"
    MANUAL_FIDUCIAL = "manual_fiducial_calibration"
    UNVERIFIED_SPACING = "unverified_spacing"
    UNAVAILABLE = "unavailable"


class CoordinateFrame(StrEnum):
    PIXEL = "pixel"
    PATIENT = "patient_image_plane"
    CALIBRATED = "calibrated_measurement"
    MOSAIC = "mosaic_pixel"


class ReviewStatus(StrEnum):
    SUGGESTED = "suggested"
    ACCEPTED = "accepted"
    EDITED = "edited"
    REJECTED = "rejected"


@dataclass(frozen=True)
class CalibrationRecord:
    status: CalibrationStatus
    source: str
    spacing_mm: tuple[float, float] | None = None
    calibration_type: str | None = None
    description: str | None = None
    notes: str = ""


@dataclass(frozen=True)
class ImageGeometry:
    rows: int
    columns: int
    pixel_spacing: tuple[float, float] | None
    image_position_patient: tuple[float, float, float] | None
    image_orientation_patient: tuple[float, float, float, float, float, float] | None
    frame_of_reference_uid: str | None
    calibration: CalibrationRecord

    def has_patient_plane(self) -> bool:
        return self.pixel_spacing is not None and self.image_position_patient is not None and self.image_orientation_patient is not None


@dataclass
class SourceImage:
    source_id: str
    path: Path
    pixels: np.ndarray
    geometry: ImageGeometry
    metadata: dict[str, Any] = field(default_factory=dict)
    valid_mask: np.ndarray | None = None

    def __post_init__(self) -> None:
        if self.pixels.ndim != 2:
            raise ValueError("LLAA currently expects a single 2D grayscale image per exposure.")
        if self.pixels.shape != (self.geometry.rows, self.geometry.columns):
            raise ValueError("Pixel array dimensions do not match image geometry.")
        if self.valid_mask is not None and self.valid_mask.shape != self.pixels.shape:
            raise ValueError("Valid-pixel mask dimensions do not match image pixels.")


@dataclass(frozen=True)
class ImageTransform:
    source_id: str
    matrix_source_to_mosaic: tuple[tuple[float, float, float], tuple[float, float, float]]
    method: str
    accepted: bool
    inlier_count: int
    median_reprojection_error_px: float
    scale: float
    rotation_degrees: float
    notes: str = ""


@dataclass
class StitchResult:
    pixels: np.ndarray
    valid_mask: np.ndarray
    transforms: list[ImageTransform]
    accepted: bool
    diagnostics: dict[str, Any] = field(default_factory=dict)


@dataclass
class Landmark:
    key: str
    x: float
    y: float
    frame: CoordinateFrame
    status: ReviewStatus = ReviewStatus.SUGGESTED
    confidence: float | None = None
    source: str = "manual"
    model_id: str | None = None
    notes: str = ""
    pixel_coordinates: tuple[float, float] | None = None


@dataclass
class Measurement:
    name: str
    value: float | None
    unit: str
    definition: str
    calibration_status: CalibrationStatus
    approved: bool = False
    quality_flags: list[str] = field(default_factory=list)
