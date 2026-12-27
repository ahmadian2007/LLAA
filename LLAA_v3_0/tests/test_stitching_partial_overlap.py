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


def test_station_mode_registers_opposing_vertical_overlap_bands():
    rng = np.random.default_rng(20261227)
    full = rng.integers(0, 256, size=(1700, 800), dtype=np.uint8)
    full = cv2.GaussianBlur(full, (5, 5), 1.0)
    base, moving = full[:1000, :], full[700:1700, :]
    result = stitch_pair(
        make_source("proximal", base), make_source("middle", moving),
        station_mode=True,
    )
    assert result.accepted
    moving_transform = next(t for t in result.transforms if t.source_id == "middle")
    assert moving_transform.matrix_source_to_mosaic[1][2] == pytest.approx(700.0, abs=3.0)
    assert result.diagnostics["station_mode"] is True
    assert result.diagnostics["selected_overlap_edges"] == ("bottom", "top")


def test_station_mode_rejects_near_identity_full_frame_match():
    pixels = np.random.default_rng(17).integers(0, 256, size=(800, 700), dtype=np.uint8)
    pixels = cv2.GaussianBlur(pixels, (5, 5), 1.0)
    with pytest.raises(RuntimeError, match="No credible top-to-bottom station overlap") as exc:
        stitch_pair(make_source("one", pixels), make_source("two", pixels.copy()), station_mode=True)
    assert "Attempt diagnostics:" in str(exc.value)
    assert "base_keypoints" in str(exc.value)
    assert "rejection" in str(exc.value)


def test_station_mode_accepts_small_but_distributed_overlap():
    rng = np.random.default_rng(20261228)
    full = rng.integers(0, 256, size=(1970, 900), dtype=np.uint8)
    full = cv2.GaussianBlur(full, (5, 5), 1.0)
    # Only 30 rows (3% of a station) are shared by the two exposures.
    base = full[:1000, :]
    moving = full[970:1970, :]
    result = stitch_pair(
        make_source("upper", base), make_source("lower", moving),
        station_mode=True,
    )
    assert result.accepted
    moving_transform = next(t for t in result.transforms if t.source_id == "lower")
    assert moving_transform.matrix_source_to_mosaic[1][2] == pytest.approx(970.0, abs=4.0)
    assert result.diagnostics["overlap_ratio_of_smaller_valid_image"] < 0.04
