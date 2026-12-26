import pytest
from llaa.measurements import calculate_side
from llaa.domain import CoordinateFrame, Landmark, ReviewStatus


def neutral_leg():
    return {
        "hip": (0, 0), "femoral_knee": (0, 50),
        "tibial_knee": (0, 50), "ankle": (0, 100),
        "femur_shaft_prox": (0, 10), "femur_shaft_dist": (0, 40),
        "tibia_shaft_prox": (0, 60), "tibia_shaft_dist": (0, 90),
        "df_med": (10, 50), "df_lat": (-10, 50),
        "tp_med": (10, 60), "tp_lat": (-10, 60),
    }


def test_neutral_geometry_calculates_all_core_angles():
    result = calculate_side(neutral_leg(), spacing=(1.0, 1.0), side="Right")
    assert result["HKA_included_angle_deg"] == pytest.approx(180.0)
    assert result["Mechanical_TFA_deviation_deg"] == pytest.approx(0.0)
    assert result["mLDFA_deg"] == pytest.approx(90.0)
    assert result["mMPTA_deg"] == pytest.approx(90.0)
    assert result["aLDFA_deg"] == pytest.approx(90.0)
    assert result["aMPTA_deg"] == pytest.approx(90.0)
    assert result["JLCA_unsigned_deg"] == pytest.approx(0.0)
    assert result["MAD_signed"] == pytest.approx(0.0)


def test_right_left_mirrored_neutral_angles_match():
    points = neutral_leg()
    right = calculate_side(points, spacing=(0.8, 0.8), side="Right")
    mirrored = {k: (-v[0], v[1]) for k, v in points.items()}
    left = calculate_side(mirrored, spacing=(0.8, 0.8), side="Left")
    for key in ("HKA_included_angle_deg", "mLDFA_deg", "mMPTA_deg",
                "aLDFA_deg", "aMPTA_deg", "JLCA_unsigned_deg"):
        assert right[key] == pytest.approx(left[key])


def test_anisotropic_pixel_spacing_is_applied_before_angles():
    points = neutral_leg()
    # Pixel-space x/y geometry is distorted; spacing correction restores the
    # square physical geometry (row spacing 2, column spacing 1).
    distorted = {k: (v[0], v[1] / 2.0) for k, v in points.items()}
    result = calculate_side(distorted, spacing=(2.0, 1.0), side="Right")
    assert result["mLDFA_deg"] == pytest.approx(90.0)
    assert result["mMPTA_deg"] == pytest.approx(90.0)


def test_missing_landmarks_are_reported_not_silently_substituted():
    result = calculate_side({"hip": (0, 0)}, spacing=(1.0, 1.0))
    assert "femoral_knee" in result["missing_landmarks"]
    assert "blocked_reason" in result


def test_unknown_pixel_aspect_ratio_is_not_silently_assumed():
    with pytest.raises(ValueError, match="PixelSpacing"):
        calculate_side(neutral_leg())


def test_mldta_requires_distal_joint_line_and_talar_dome_reference():
    points = neutral_leg()
    result = calculate_side(points, spacing=(1.0, 1.0), side="Right")
    assert result["mLDTA_deg"] is None
    assert set(result["mLDTA_missing_landmarks"]) == {"dt_med", "dt_lat", "talar_dome_center"}


def test_mldta_uses_distal_plafond_and_talar_dome_landmarks():
    points = neutral_leg()
    points.update({
        "dt_med": (10, 100),
        "dt_lat": (-10, 100),
        "talar_dome_center": (0, 100),
    })
    result = calculate_side(points, spacing=(1.0, 1.0), side="Right")
    assert result["mLDTA_deg"] == pytest.approx(90.0)
    assert result["talar_to_ankle_center_offset"] == pytest.approx(0.0)


def test_spacing_correction_uses_preserved_source_pixels_not_stored_mm():
    points = neutral_leg()
    landmarks = {
        key: Landmark(
            key=key, x=value[0] * 100.0, y=value[1] * 100.0,
            frame=CoordinateFrame.CALIBRATED, status=ReviewStatus.ACCEPTED,
            pixel_coordinates=value,
        )
        for key, value in points.items()
    }
    result = calculate_side(landmarks, spacing=(1.0, 1.0), side="Right",
                            calibration_verified=True)
    assert result["mLDFA_deg"] == pytest.approx(90.0)
    assert result["MAD_unit"] == "mm"
