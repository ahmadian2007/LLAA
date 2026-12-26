import pytest

from llaa.domain import CalibrationStatus, CoordinateFrame, Landmark, ReviewStatus
from llaa.measurements import calculate_mad


def p(key, x, y):
    return Landmark(key, x, y, CoordinateFrame.CALIBRATED, status=ReviewStatus.ACCEPTED)


def test_mad_uses_tibial_joint_line_midpoint():
    landmarks = {
        "hip": p("hip", 0, 0), "ankle": p("ankle", 0, 100),
        "tp_med": p("tp_med", 4, 50), "tp_lat": p("tp_lat", 0, 50),
    }
    result = calculate_mad(landmarks, CalibrationStatus.VERIFIED_DICOM)
    assert result.value == pytest.approx(-2.0)
    assert result.unit == "mm"


def test_hka_straight_axis_is_180_degrees():
    from llaa.measurements import calculate_hka
    landmarks = {
        "hip": p("hip", 0, 0),
        "femoral_knee": p("femoral_knee", 0, 50),
        "tibial_knee": p("tibial_knee", 0, 50),
        "ankle": p("ankle", 0, 100),
    }
    result = calculate_hka(landmarks, CalibrationStatus.VERIFIED_DICOM)
    assert result.value == pytest.approx(180.0)
    assert result.unit == "degrees"


def test_hka_rejects_pixel_coordinates():
    from llaa.measurements import calculate_hka
    from llaa.domain import CoordinateFrame
    landmarks = {
        key: Landmark(key, x, y, CoordinateFrame.PIXEL)
        for key, x, y in (
            ("hip", 0, 0), ("femoral_knee", 0, 50),
            ("tibial_knee", 0, 50), ("ankle", 0, 100),
        )
    }
    with pytest.raises(ValueError):
        calculate_hka(landmarks, CalibrationStatus.VERIFIED_DICOM)


def test_measurement_rejects_unapproved_suggestion():
    landmarks = {
        "hip": p("hip", 0, 0), "ankle": p("ankle", 0, 100),
        "tp_med": p("tp_med", 4, 50), "tp_lat": Landmark(
            "tp_lat", 0, 50, CoordinateFrame.CALIBRATED, status=ReviewStatus.SUGGESTED
        ),
    }
    with pytest.raises(ValueError, match="Unapproved AI suggestions"):
        calculate_mad(landmarks, CalibrationStatus.VERIFIED_DICOM)
