from pathlib import Path

import numpy as np
import pytest

from llaa.domain import (
    CalibrationRecord,
    CalibrationStatus,
    ImageGeometry,
    SourceImage,
)
from llaa.stitching import stitch_sequence


def _exposure(source_id: str, row_position_mm: float, frame_uid: str = "shared-frame") -> SourceImage:
    pixels = np.arange(64 * 64, dtype=np.uint16).reshape(64, 64)
    geometry = ImageGeometry(
        rows=64,
        columns=64,
        pixel_spacing=(1.0, 1.0),
        image_position_patient=(0.0, row_position_mm, 0.0),
        image_orientation_patient=(1.0, 0.0, 0.0, 0.0, 1.0, 0.0),
        frame_of_reference_uid=frame_uid,
        calibration=CalibrationRecord(
            CalibrationStatus.VERIFIED_DICOM,
            "synthetic-test",
            spacing_mm=(1.0, 1.0),
        ),
    )
    return SourceImage(source_id, Path(f"{source_id}.dcm"), pixels, geometry)


def test_three_exposures_are_placed_by_patient_coordinates():
    images = [
        _exposure("proximal", 0.0),
        _exposure("middle", 40.0),
        _exposure("distal", 80.0),
    ]

    result = stitch_sequence(images)

    assert result.accepted
    assert [item.source_id for item in result.transforms] == [
        "proximal", "middle", "distal"
    ]
    assert result.pixels.shape == (144, 64)
    assert result.valid_mask.all()
    assert result.transforms[1].matrix_source_to_mosaic[1][2] == pytest.approx(40.0)
    assert result.transforms[2].matrix_source_to_mosaic[1][2] == pytest.approx(80.0)
    assert result.diagnostics["registration_method"] == "dicom_patient_plane_geometry"
    assert len(result.diagnostics["pair_diagnostics"]) == 2


def test_patient_geometry_stitch_rejects_mismatched_frame_of_reference():
    images = [
        _exposure("proximal", 0.0, "frame-a"),
        _exposure("distal", 40.0, "frame-b"),
    ]

    with pytest.raises(RuntimeError, match="shared FrameOfReferenceUID"):
        stitch_sequence(images)


def test_patient_geometry_stitch_rejects_non_overlapping_adjacent_exposures():
    images = [
        _exposure("proximal", 0.0),
        _exposure("distal", 64.0),
    ]

    with pytest.raises(RuntimeError, match="overlap"):
        stitch_sequence(images)
