"""SimpleITK adapter for LLAA physical image geometry.

DICOM image planes are represented as a one-slice 3D image so their direction
cosines remain embedded in the patient coordinate system.
"""
from __future__ import annotations

import numpy as np
import SimpleITK as sitk

from llaa.domain import SourceImage


def to_sitk(source: SourceImage) -> sitk.Image:
    image = sitk.GetImageFromArray(source.pixels[np.newaxis, :, :])
    geometry = source.geometry
    if geometry.pixel_spacing:
        row_spacing, column_spacing = geometry.pixel_spacing
        image.SetSpacing((column_spacing, row_spacing, 1.0))
    if geometry.has_patient_plane():
        orientation = np.asarray(geometry.image_orientation_patient, dtype=float)
        column_direction = orientation[:3]
        row_direction = orientation[3:]
        normal = np.cross(column_direction, row_direction)
        normal_norm = np.linalg.norm(normal)
        if normal_norm < 1e-8:
            raise ValueError("Invalid DICOM image orientation: row/column vectors are collinear.")
        normal /= normal_norm
        direction = np.column_stack((column_direction, row_direction, normal))
        image.SetOrigin(tuple(float(v) for v in geometry.image_position_patient))
        image.SetDirection(tuple(float(v) for v in direction.ravel(order="C")))
    return image


def physical_point(source: SourceImage, row: float, column: float) -> tuple[float, float, float]:
    image = to_sitk(source)
    point = image.TransformIndexToPhysicalPoint((int(round(column)), int(round(row)), 0))
    return tuple(float(v) for v in point)
