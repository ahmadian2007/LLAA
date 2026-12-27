"""DICOM/raster ingestion with preservation of geometry and calibration metadata."""

from __future__ import annotations

from pathlib import Path
from uuid import uuid4

import numpy as np
import pydicom
from PIL import Image

from llaa.domain import (
    CalibrationRecord,
    CalibrationStatus,
    ImageGeometry,
    SourceImage,
)


def _tuple_float(value, length: int):
    if value is None:
        return None
    try:
        result = tuple(float(v) for v in value)
    except (TypeError, ValueError):
        return None
    return result if len(result) == length and all(np.isfinite(result)) else None


def _calibration(ds, pixel_spacing, imager_spacing) -> CalibrationRecord:
    calibration_type = getattr(ds, "PixelSpacingCalibrationType", None)
    description = getattr(ds, "PixelSpacingCalibrationDescription", None)
    spacing = pixel_spacing
    if spacing is None:
        return CalibrationRecord(
            CalibrationStatus.UNAVAILABLE, "no_pixel_spacing",
            calibration_type=str(calibration_type) if calibration_type else None,
            description=str(description) if description else None,
        )

    # DICOM permits an indeterminate calibration state when calibration type is
    # absent and patient Pixel Spacing cannot be distinguished from detector spacing.
    if calibration_type:
        status = CalibrationStatus.VERIFIED_DICOM
        source = f"dicom_calibration_type:{calibration_type}"
        notes = "Calibration metadata is present; confirm modality/acquisition suitability."
    elif imager_spacing is not None and not np.allclose(spacing, imager_spacing, rtol=1e-4, atol=1e-6):
        status = CalibrationStatus.VERIFIED_DICOM
        source = "pixel_spacing_differs_from_imager_pixel_spacing"
        notes = "DICOM indicates a spacing correction/calibration; calibration method is unspecified."
    else:
        status = CalibrationStatus.UNVERIFIED_SPACING
        source = "pixel_spacing_without_calibration_evidence"
        notes = "Pixel Spacing is present but patient-space calibration is indeterminate."
    return CalibrationRecord(
        status=status,
        source=source,
        spacing_mm=spacing,
        calibration_type=str(calibration_type) if calibration_type else None,
        description=str(description) if description else None,
        notes=notes,
    )


def load_dicom(path: str | Path) -> SourceImage:
    path = Path(path)
    ds = pydicom.dcmread(str(path))
    if not hasattr(ds, "PixelData"):
        raise ValueError(f"{path.name} contains no PixelData.")
    pixels = np.asarray(ds.pixel_array)
    if pixels.ndim == 3:
        if pixels.shape[-1] in (3, 4):
            pixels = np.asarray(Image.fromarray(pixels).convert("L"))
        else:
            raise ValueError("Multi-frame DICOM is not yet supported by this LLAA build.")
    if pixels.ndim != 2:
        raise ValueError("Expected one 2D grayscale radiograph.")
    pixels = pixels.copy()

    ps = _tuple_float(getattr(ds, "PixelSpacing", None), 2)
    ips = _tuple_float(getattr(ds, "ImagerPixelSpacing", None), 2)
    ipp = _tuple_float(getattr(ds, "ImagePositionPatient", None), 3)
    iop = _tuple_float(getattr(ds, "ImageOrientationPatient", None), 6)
    calibration = _calibration(ds, ps, ips)
    geometry = ImageGeometry(
        rows=int(ds.Rows), columns=int(ds.Columns), pixel_spacing=ps,
        image_position_patient=ipp, image_orientation_patient=iop,
        frame_of_reference_uid=str(ds.FrameOfReferenceUID) if getattr(ds, "FrameOfReferenceUID", None) else None,
        calibration=calibration,
    )
    metadata = {
        "modality": str(getattr(ds, "Modality", "")),
        "photometric_interpretation": str(getattr(ds, "PhotometricInterpretation", "")),
        "bits_stored": int(getattr(ds, "BitsStored", pixels.dtype.itemsize * 8)),
        "pixel_representation": int(getattr(ds, "PixelRepresentation", 0)),
        "rescale_slope": float(getattr(ds, "RescaleSlope", 1.0)),
        "rescale_intercept": float(getattr(ds, "RescaleIntercept", 0.0)),
        "window_center": [float(v) for v in ds.WindowCenter]
            if hasattr(ds, "WindowCenter") and hasattr(ds.WindowCenter, "__iter__")
            else ([float(ds.WindowCenter)] if hasattr(ds, "WindowCenter") else None),
        "window_width": [float(v) for v in ds.WindowWidth]
            if hasattr(ds, "WindowWidth") and hasattr(ds.WindowWidth, "__iter__")
            else ([float(ds.WindowWidth)] if hasattr(ds, "WindowWidth") else None),
        "voi_lut_function": str(getattr(ds, "VOILUTFunction", "LINEAR")),
        "presentation_lut_shape": str(getattr(ds, "PresentationLUTShape", "")),
        "study_instance_uid": str(getattr(ds, "StudyInstanceUID", "")),
        "series_instance_uid": str(getattr(ds, "SeriesInstanceUID", "")),
        "series_number": int(ds.SeriesNumber) if getattr(ds, "SeriesNumber", None) is not None else None,
        "instance_number": int(ds.InstanceNumber) if getattr(ds, "InstanceNumber", None) is not None else None,
        "sop_instance_uid": str(getattr(ds, "SOPInstanceUID", "")),
        "imager_pixel_spacing": ips,
        "pixel_spacing": ps,
    }
    return SourceImage(uuid4().hex, path, pixels, geometry, metadata)


def load_raster(path: str | Path) -> SourceImage:
    path = Path(path)
    with Image.open(path) as im:
        pixels = np.asarray(im.convert("L")).copy()
    rows, cols = pixels.shape
    calibration = CalibrationRecord(CalibrationStatus.UNAVAILABLE, "raster_without_calibration")
    geometry = ImageGeometry(rows, cols, None, None, None, None, calibration)
    return SourceImage(uuid4().hex, path, pixels, geometry, {"modality": "RASTER"})


def load_image(path: str | Path) -> SourceImage:
    path = Path(path)
    if path.suffix.lower() in {".dcm", ".dicom"}:
        return load_dicom(path)
    # Try DICOM first because many DICOM files have no extension.
    try:
        return load_dicom(path)
    except Exception:
        return load_raster(path)
