import numpy as np
from pathlib import Path

from llaa.domain import (
    CalibrationRecord, CalibrationStatus, ImageGeometry, ImageTransform,
    SourceImage, StitchResult,
)
import llaa.stitching as stitching


def source(source_id):
    pixels = np.ones((10, 10), dtype=np.uint16)
    geometry = ImageGeometry(
        10, 10, None, None, None, None,
        CalibrationRecord(CalibrationStatus.UNAVAILABLE, "test"),
    )
    return SourceImage(source_id, Path(f"{source_id}.dcm"), pixels, geometry)


def transform(source_id, x, method):
    return ImageTransform(source_id, ((1.0, 0.0, x), (0.0, 1.0, 0.0)),
                          method, True, 12, 0.5, 1.0, 0.0)


def test_stitch_sequence_composes_original_source_transforms(monkeypatch):
    calls = 0

    def fake_stitch_pair(base, moving, station_mode=False):
        nonlocal calls
        calls += 1
        pixels = np.ones((10, 20 + calls), dtype=np.float32)
        mask = np.ones_like(pixels, dtype=bool)
        base_offset = 5.0 if calls == 1 else 7.0
        new_offset = 15.0 if calls == 1 else 25.0
        return StitchResult(
            pixels, mask,
            [transform(base.source_id, base_offset, "base-offset"),
             transform(moving.source_id, new_offset, "moving-offset")],
            True, {"pair": calls},
        )

    monkeypatch.setattr(stitching, "stitch_pair", fake_stitch_pair)
    result = stitching.stitch_sequence([source("one"), source("two"), source("three")])
    matrices = {t.source_id: t.matrix_source_to_mosaic for t in result.transforms}
    assert matrices["one"][0][2] == 12.0
    assert matrices["two"][0][2] == 22.0
    assert matrices["three"][0][2] == 25.0
    assert result.accepted
    assert result.diagnostics["sequential_registration_drift_not_independently_optimized"] is True


def test_dx_series_number_orders_exposures_before_pairwise_stitching(monkeypatch):
    proximal, middle, distal = source("proximal"), source("middle"), source("distal")
    for image, number in ((proximal, 3), (middle, 2), (distal, 1)):
        image.metadata.update({"modality": "DX", "series_number": number})
    calls = []

    def fake_stitch_pair(base, moving, station_mode=False):
        calls.append((base.source_id, moving.source_id, station_mode))
        return StitchResult(
            np.ones((10, 20), dtype=np.float32), np.ones((10, 20), dtype=bool),
            [transform(base.source_id, 0.0, "base"), transform(moving.source_id, 10.0, "moving")],
            True, {"station_mode": station_mode},
        )

    monkeypatch.setattr(stitching, "stitch_pair", fake_stitch_pair)
    result = stitching.stitch_sequence([proximal, middle, distal])
    assert calls == [("distal", "middle", True), ("middle", "proximal", True)]
    assert result.accepted
