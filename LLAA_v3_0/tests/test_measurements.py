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


def test_hka_straight_axis_is_zero_degrees():
    from llaa.measurements import calculate_hka
    landmarks = {
        "hip": p("hip", 0, 0),
        "femoral_knee": p("femoral_knee", 0, 50),
        "tibial_knee": p("tibial_knee", 0, 50),
        "ankle": p("ankle", 0, 100),
    }
    result = calculate_hka(landmarks, CalibrationStatus.VERIFIED_DICOM)
    assert result.value == pytest.approx(0.0)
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



def test_calculate_side_updates_independent_measurements_while_other_suggestions_wait_review():
    from llaa.measurements import calculate_side

    points = {
        "hip": (0.0, 0.0),
        "femoral_knee": (1.0, 50.0),
        "tibial_knee": (1.0, 50.0),
        "ankle": (2.0, 100.0),
        "df_med": (0.0, 49.0),
        "df_lat": (2.0, 49.0),
        "tp_med": (0.0, 51.0),
        "tp_lat": (2.0, 51.0),
        "femur_shaft_prox": Landmark(
            "femur_shaft_prox", 0.0, 10.0, CoordinateFrame.PIXEL,
            status=ReviewStatus.SUGGESTED,
        ),
    }

    result = calculate_side(points, pixel_preview=True, side="Left")

    assert result["HKA_included_angle_deg"] == pytest.approx(0.0, abs=1e-6)
    assert "JLCA_signed_deg" in result
    assert "femur_shaft_prox" in result["unreviewed_landmarks"]
    assert "femur_shaft_prox" in result["missing_landmarks"]
    assert any("Unreviewed AI suggestions were excluded" in flag for flag in result["quality_flags"])


def test_calculate_side_does_not_compute_measurement_using_unreviewed_required_landmark():
    from llaa.measurements import calculate_side

    points = {
        "hip": Landmark(
            "hip", 0.0, 0.0, CoordinateFrame.PIXEL,
            status=ReviewStatus.SUGGESTED,
        ),
        "femoral_knee": (0.0, 50.0),
        "tibial_knee": (0.0, 50.0),
        "ankle": (0.0, 100.0),
    }

    result = calculate_side(points, pixel_preview=True)

    assert "HKA_included_angle_deg" not in result
    assert result["unreviewed_landmarks"] == ["hip"]
