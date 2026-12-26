"""Coordinate transforms and geometry compatibility checks."""

from __future__ import annotations

import numpy as np

from llaa.domain import ImageGeometry


def pixel_to_patient(row: float, column: float, geometry: ImageGeometry) -> np.ndarray:
    if not geometry.has_patient_plane():
        raise ValueError("DICOM patient-plane geometry is incomplete.")
    spacing_row, spacing_col = geometry.pixel_spacing
    origin = np.asarray(geometry.image_position_patient, dtype=float)
    orientation = np.asarray(geometry.image_orientation_patient, dtype=float)
    direction_column = orientation[:3]
    direction_row = orientation[3:]
    return origin + column * spacing_col * direction_column + row * spacing_row * direction_row


def patient_to_pixel(point: np.ndarray, geometry: ImageGeometry, tolerance_mm: float = 1.0) -> tuple[float, float]:
    if not geometry.has_patient_plane():
        raise ValueError("DICOM patient-plane geometry is incomplete.")
    spacing_row, spacing_col = geometry.pixel_spacing
    origin = np.asarray(geometry.image_position_patient, dtype=float)
    orientation = np.asarray(geometry.image_orientation_patient, dtype=float)
    basis = np.column_stack((orientation[3:] * spacing_row, orientation[:3] * spacing_col))
    delta = np.asarray(point, dtype=float) - origin
    rc, *_ = np.linalg.lstsq(basis, delta, rcond=None)
    residual = np.linalg.norm(basis @ rc - delta)
    if residual > tolerance_mm:
        raise ValueError(f"Point is {residual:.3f} mm off the image plane.")
    return float(rc[0]), float(rc[1])


def compatible_patient_planes(a: ImageGeometry, b: ImageGeometry, angle_tolerance_deg: float = 0.5,
                              spacing_relative_tolerance: float = 0.01) -> tuple[bool, str]:
    if not (a.has_patient_plane() and b.has_patient_plane()):
        return False, "Missing Image Position/Orientation/Pixel Spacing."
    if not a.frame_of_reference_uid or not b.frame_of_reference_uid:
        return False, "A matching FrameOfReferenceUID is required for metadata-based placement."
    if a.frame_of_reference_uid != b.frame_of_reference_uid:
        return False, "FrameOfReferenceUID differs."
    oa = np.asarray(a.image_orientation_patient, dtype=float)
    ob = np.asarray(b.image_orientation_patient, dtype=float)
    for orientation in (oa, ob):
        if abs(np.linalg.norm(orientation[:3]) - 1.0) > 1e-3 or abs(np.linalg.norm(orientation[3:]) - 1.0) > 1e-3 or abs(np.dot(orientation[:3], orientation[3:])) > 1e-3:
            return False, "Image Orientation direction cosines are not orthonormal."
    dot = np.clip(np.dot(oa[:3], ob[:3]), -1.0, 1.0)
    dot2 = np.clip(np.dot(oa[3:], ob[3:]), -1.0, 1.0)
    angle = max(np.degrees(np.arccos(dot)), np.degrees(np.arccos(dot2)))
    if angle > angle_tolerance_deg:
        return False, f"Image orientations differ by {angle:.3f} degrees."
    spa, spb = np.asarray(a.pixel_spacing), np.asarray(b.pixel_spacing)
    rel = np.max(np.abs(spa - spb) / np.maximum(np.abs(spa), 1e-9))
    if rel > spacing_relative_tolerance:
        return False, f"Pixel spacing differs by {rel:.2%}."
    return True, "Metadata geometry is internally compatible; projection-station compatibility still requires validation."


def pixel_to_calibrated_mm(row: float, column: float, geometry: ImageGeometry) -> np.ndarray:
    if geometry.calibration.spacing_mm is None:
        raise ValueError("No pixel spacing is available.")
    if geometry.calibration.status.value not in {"verified_dicom_calibration", "manual_fiducial_calibration"}:
        raise ValueError("Millimetre conversion blocked: calibration is not verified.")
    sr, sc = geometry.calibration.spacing_mm
    return np.array([column * sc, row * sr], dtype=float)
