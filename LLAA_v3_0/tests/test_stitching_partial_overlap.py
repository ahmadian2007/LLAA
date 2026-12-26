from pathlib import Path

import numpy as np
import pytest

cv2 = pytest.importorskip("cv2")

from llaa.domain import CalibrationRecord, CalibrationStatus, ImageGeometry, SourceImage
from llaa.stitching import stitch_pair


def make_source(name, pixels):
    h, w = pixels.shape
    geometry = ImageGeometry(
        h, w, None, None, None, None,
        CalibrationRecord(CalibrationStatus.UNAVAILABLE, "synthetic"),
    )
    return SourceImage(name, Path(name + ".png"), pixels, geometry)


def test_partial_overlap_stitch_recovers_translation():
    rng = np.random.default_rng(20261226)
    base_pixels = rng.integers(0, 256, size=(480, 900), dtype=np.uint8)
    base_pixels = cv2.GaussianBlur(base_pixels, (5, 5), 1.0)
    moving_pixels = base_pixels[:, 300:800].copy()

    result = stitch_pair(make_source("base", base_pixels), make_source("moving", moving_pixels))

    assert result.accepted
    moving_transform = next(t for t in result.transforms if t.source_id == "moving")
    assert moving_transform.matrix_source_to_mosaic[0][2] == pytest.approx(300.0, abs=2.0)
    assert result.diagnostics["overlap_ratio_of_smaller_valid_image"] > 0.95
    assert result.diagnostics["measurement_geometry_verified"] is False
