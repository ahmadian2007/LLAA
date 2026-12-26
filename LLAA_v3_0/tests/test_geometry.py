import numpy as np
import pytest

from llaa.domain import CalibrationRecord, CalibrationStatus, ImageGeometry
from llaa.geometry import pixel_to_patient, patient_to_pixel, pixel_to_calibrated_mm


def geometry():
    return ImageGeometry(
        100, 200, (0.5, 0.25), (10.0, 20.0, 30.0),
        (1.0, 0.0, 0.0, 0.0, 1.0, 0.0), "1.2.3",
        CalibrationRecord(CalibrationStatus.VERIFIED_DICOM, "test", (0.5, 0.25)),
    )


def test_patient_pixel_round_trip():
    g = geometry()
    point = pixel_to_patient(12.5, 45.25, g)
    row, col = patient_to_pixel(point, g)
    assert row == pytest.approx(12.5)
    assert col == pytest.approx(45.25)


def test_anisotropic_calibrated_mapping():
    p = pixel_to_calibrated_mm(10, 20, geometry())
    assert np.allclose(p, [5.0, 5.0])


def test_unverified_spacing_is_blocked():
    g = geometry()
    g = ImageGeometry(g.rows, g.columns, g.pixel_spacing, g.image_position_patient,
                      g.image_orientation_patient, g.frame_of_reference_uid,
                      CalibrationRecord(CalibrationStatus.UNVERIFIED_SPACING, "unknown", (0.5, 0.25)))
    with pytest.raises(ValueError):
        pixel_to_calibrated_mm(1, 1, g)
