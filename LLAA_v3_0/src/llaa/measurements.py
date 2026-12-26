"""LLAA-owned measurement definitions; all angles use calibrated coordinates."""

from __future__ import annotations

import math
import numpy as np

from llaa.domain import CalibrationStatus, CoordinateFrame, Landmark, Measurement, ReviewStatus


CANONICAL_LANDMARKS = (
    "hip", "femoral_knee", "tibial_knee", "ankle",
    "femur_shaft_prox", "femur_shaft_dist",
    "tibia_shaft_prox", "tibia_shaft_dist",
    "df_med", "df_lat", "tp_med", "tp_lat",
)


def _point(landmarks: dict[str, Landmark], key: str) -> np.ndarray:
    p = landmarks[key]
    return np.array([p.x, p.y], dtype=float)


def _signed_distance_to_line(point: np.ndarray, start: np.ndarray, end: np.ndarray) -> float:
    vector = end - start
    norm = np.linalg.norm(vector)
    if norm == 0:
        raise ValueError("Axis endpoints must be distinct.")
    offset = point - start
    determinant = vector[0] * offset[1] - vector[1] * offset[0]
    return float(determinant / norm)


def _angle_between(a: np.ndarray, b: np.ndarray) -> float:
    denom = np.linalg.norm(a) * np.linalg.norm(b)
    if denom == 0:
        raise ValueError("Angle vectors must be non-zero.")
    cosine = np.clip(np.dot(a, b) / denom, -1.0, 1.0)
    return float(np.degrees(np.arccos(cosine)))


def _validate_frames(landmarks: dict[str, Landmark], required: set[str]) -> CoordinateFrame:
    if any(landmarks[key].status not in {ReviewStatus.ACCEPTED, ReviewStatus.EDITED} for key in required):
        raise ValueError("Unapproved AI suggestions cannot be used for measurements; accept or edit each landmark first.")
    frames = {landmarks[key].frame for key in required}
    if len(frames) != 1:
        raise ValueError("All measurement landmarks must use the same coordinate frame.")
    return next(iter(frames))


def calculate_mad(landmarks: dict[str, Landmark], calibration: CalibrationStatus) -> Measurement:
    required = {"hip", "ankle", "tp_med", "tp_lat"}
    if not required.issubset(landmarks):
        raise ValueError(f"MAD requires {sorted(required)}.")
    frame = _validate_frames(landmarks, required)
    knee_reference = (_point(landmarks, "tp_med") + _point(landmarks, "tp_lat")) / 2.0
    hip, ankle = _point(landmarks, "hip"), _point(landmarks, "ankle")
    value = _signed_distance_to_line(knee_reference, hip, ankle)
    flags = []
    calibrated = calibration in {CalibrationStatus.VERIFIED_DICOM, CalibrationStatus.MANUAL_FIDUCIAL} and frame == CoordinateFrame.CALIBRATED
    if not calibrated:
        flags.append("Coordinate/calibration provenance is insufficient for a millimetre-valued clinical result.")
    unit = "mm" if calibrated else ("pixels" if frame == CoordinateFrame.PIXEL else "coordinate_units")
    return Measurement("MAD", value, unit, "Signed perpendicular distance from tibial joint-line midpoint to hip-ankle mechanical axis; laterality-aware medial/lateral sign remains to be clinically validated.", calibration, False, flags)


def calculate_hka(landmarks: dict[str, Landmark], calibration: CalibrationStatus) -> Measurement:
    required = {"hip", "femoral_knee", "tibial_knee", "ankle"}
    if not required.issubset(landmarks):
        raise ValueError(f"HKA requires {sorted(required)}.")
    frame = _validate_frames(landmarks, required)
    if frame != CoordinateFrame.CALIBRATED:
        raise ValueError("HKA angle requires calibrated physical coordinates to handle anisotropic pixel spacing safely.")
    hip, fk, tk, ankle = (_point(landmarks, k) for k in ("hip", "femoral_knee", "tibial_knee", "ankle"))
    femur = hip - fk
    tibia = ankle - tk
    angle = _angle_between(femur, tibia)
    # Signed varus/valgus requires a validated laterality-aware convention.
    return Measurement("HKA_included_angle", angle, "degrees", "Included angle between hip-to-femoral-knee and tibial-knee-to-ankle segments. Signed varus/valgus is deliberately not inferred in this initial rewrite.", calibration, False, ["Radiologist review required.", "Laterality-aware signed convention not yet implemented."])
