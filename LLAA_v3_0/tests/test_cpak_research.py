from __future__ import annotations

import pytest

from pathlib import Path

import numpy as np

from llaa.ai.cpak_research import (
    CPAK_KEYPOINTS, map_cpak_predictions, validate_cpak_orientation,
)
from llaa.domain import (
    CalibrationRecord, CalibrationStatus, CoordinateFrame, ImageGeometry,
    ReviewStatus, SourceImage,
)


def _points():
    return [(192.0, 1344.0)] * 8


def test_cpak_maps_image_left_without_flip_and_preserves_review_state():
    result = map_cpak_predictions(
        "image_left", _points(), [0.8] * 8,
        image_width=2000, image_height=4000,
    )
    by_key = {item.key: item for item in result}
    assert len(result) == len(CPAK_KEYPOINTS)
    assert by_key["image_left.hip"].x == pytest.approx(500)
    assert by_key["image_left.hip"].y == pytest.approx(2000)
    assert by_key["image_left.df_med"].x == pytest.approx(500)
    assert by_key["image_left.df_lat"].x == pytest.approx(500)
    assert all(item.frame == CoordinateFrame.PIXEL for item in result)
    assert all(item.status == ReviewStatus.SUGGESTED for item in result)
    assert all(item.confidence == pytest.approx(0.8) for item in result)


def test_cpak_unflips_image_right_and_offsets_to_source_half():
    points = [(0.0, 0.0)] * 8
    result = map_cpak_predictions(
        "image_right", points, [0.5] * 8,
        image_width=2000, image_height=4000,
    )
    # x=0 in normalized/flipped model coordinates maps to the far image-right edge.
    assert result[0].x == pytest.approx(1000 + 383 * 1000 / 384)
    assert result[0].y == pytest.approx(0)


def test_cpak_rejects_bad_shape_nonfinite_and_odd_width():
    with pytest.raises(ValueError, match="exactly eight"):
        map_cpak_predictions("image_left", _points()[:7], [0.5] * 8,
                             image_width=1000, image_height=3000)
    bad = _points()
    bad[0] = (float("nan"), 1)
    with pytest.raises(ValueError, match="non-finite"):
        map_cpak_predictions("image_left", bad, [0.5] * 8,
                             image_width=1000, image_height=3000)
    with pytest.raises(ValueError, match="even-width"):
        map_cpak_predictions("image_left", _points(), [0.5] * 8,
                             image_width=1001, image_height=3000)


def _source(orientation, modality="DX"):
    pixels = np.zeros((3000, 1000), dtype=np.int16)
    geometry = ImageGeometry(
        rows=3000,
        columns=1000,
        pixel_spacing=(0.2, 0.2),
        image_position_patient=(0.0, 0.0, 0.0),
        image_orientation_patient=orientation,
        frame_of_reference_uid=None,
        calibration=CalibrationRecord(
            status=CalibrationStatus.UNVERIFIED_SPACING,
            source="test",
            spacing_mm=(0.2, 0.2),
        ),
    )
    return SourceImage(
        source_id="test",
        path=Path("test.dcm"),
        pixels=pixels,
        geometry=geometry,
        metadata={"modality": modality},
    )


def test_cpak_requires_standard_frontal_dicom_orientation():
    assert validate_cpak_orientation(_source((1, 0, 0, 0, 0, -1))) == (
        "DICOM_orientation_matches_standard_frontal_laterality"
    )
    with pytest.raises(ValueError, match="does not match"):
        validate_cpak_orientation(_source((-1, 0, 0, 0, 0, -1)))
    with pytest.raises(ValueError, match="no usable orientation"):
        validate_cpak_orientation(_source(None))


def test_cpak_raster_input_requires_standard_presentation_assumption():
    assert validate_cpak_orientation(_source(None, modality="RASTER")) == (
        "raster_assumed_standard_frontal_presentation"
    )
