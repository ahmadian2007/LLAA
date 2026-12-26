import pytest

from llaa.domain import CalibrationStatus, CoordinateFrame, Landmark
from llaa.measurements import calculate_mad


def p(key, x, y):
    return Landmark(key, x, y, CoordinateFrame.CALIBRATED)


def test_mad_uses_tibial_joint_line_midpoint():
    landmarks = {
        "hip": p("hip", 0, 0), "ankle": p("ankle", 0, 100),
        "tp_med": p("tp_med", 4, 50), "tp_lat": p("tp_lat", 0, 50),
    }
    result = calculate_mad(landmarks, CalibrationStatus.VERIFIED_DICOM)
    assert result.value == pytest.approx(-2.0)
    assert result.unit == "mm"
