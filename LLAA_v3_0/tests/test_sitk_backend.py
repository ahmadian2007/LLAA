import numpy as np
import pytest

from llaa.domain import CalibrationRecord, CalibrationStatus, ImageGeometry, SourceImage
from llaa.sitk_backend import physical_point, to_sitk


def source():
    pixels = np.zeros((20, 30), dtype=np.uint16)
    geometry = ImageGeometry(
        20, 30, (0.5, 0.25), (100.0, 200.0, 300.0),
        (1.0, 0.0, 0.0, 0.0, 1.0, 0.0), "1.2.3",
        CalibrationRecord(CalibrationStatus.VERIFIED_DICOM, "test", (0.5, 0.25)),
    )
    from pathlib import Path
    return SourceImage("test", Path("test.dcm"), pixels, geometry)


def test_sitk_image_preserves_spacing_and_origin():
    image = to_sitk(source())
    assert image.GetSize() == (30, 20, 1)
    assert image.GetSpacing() == pytest.approx((0.25, 0.5, 1.0))
    assert image.GetOrigin() == pytest.approx((100.0, 200.0, 300.0))


def test_sitk_physical_point_maps_column_and_row_axes():
    point = physical_point(source(), 4, 8)
    assert point == pytest.approx((102.0, 202.0, 300.0))
