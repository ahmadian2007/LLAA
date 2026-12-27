from __future__ import annotations

import pytest

from llaa.ai.sgr_research import map_sgr_predictions
from llaa.domain import CoordinateFrame, ReviewStatus


def test_sgr_maps_hip_and_ankle_with_their_own_rois():
    suggestions = map_sgr_predictions(
        "image_left",
        (100, 200, 300, 400),
        (400, 500, 600, 700),
        (700, 800, 900, 1000),
        (256, 128),
        (10, 20, 30, 40, 50, 60, 70, 80, 90, 100),
        (100, 200, 300, 400),
        model_id="test-model",
    )
    by_key = {item.key: item for item in suggestions}
    assert by_key["image_left.hip"].x == pytest.approx(200)
    assert by_key["image_left.hip"].y == pytest.approx(250)
    # Preserve both ankle endpoints and the derived centre, all in the ankle ROI.
    assert by_key["image_left.sgr_ankle_endpoint_a"].x == pytest.approx(739.0625)
    assert by_key["image_left.sgr_ankle_endpoint_a"].y == pytest.approx(878.125)
    assert by_key["image_left.sgr_ankle_endpoint_b"].x == pytest.approx(817.1875)
    assert by_key["image_left.sgr_ankle_endpoint_b"].y == pytest.approx(956.25)
    assert by_key["image_left.ankle"].x == pytest.approx(778.125)
    assert by_key["image_left.ankle"].y == pytest.approx(917.1875)


def test_sgr_knee_outputs_remain_provider_specific_and_unreviewed():
    suggestions = map_sgr_predictions(
        "image_right",
        (0, 0, 512, 512),
        (100, 200, 612, 712),
        (0, 0, 512, 512),
        (256, 256),
        (0, 0, 512, 0, 0, 512, 512, 512, 256, 256),
        (0, 0, 512, 512),
        model_id="test-model",
    )
    by_key = {item.key: item for item in suggestions}
    assert "image_right.sgr_femoral_condyle_endpoint_a" in by_key
    assert "image_right.sgr_tibial_plateau_endpoint_b" in by_key
    assert "image_right.sgr_knee_center" in by_key
    # Knee predictions must be transformed through the knee ROI, not the hip ROI.
    assert by_key["image_right.sgr_femoral_condyle_endpoint_a"].x == pytest.approx(100)
    assert by_key["image_right.sgr_femoral_condyle_endpoint_a"].y == pytest.approx(200)
    assert "image_right.femoral_knee" not in by_key
    assert "image_right.tibial_knee" not in by_key
    assert all(item.status == ReviewStatus.SUGGESTED for item in suggestions)
    assert all(item.frame == CoordinateFrame.PIXEL for item in suggestions)


def test_sgr_rejects_bad_coordinate_shape_and_invalid_side():
    with pytest.raises(ValueError):
        map_sgr_predictions(
            "image_left", (0, 0, 100, 100), (0, 0, 100, 100), (0, 0, 100, 100),
            (50, 50), (1, 2), (1, 2, 3, 4), model_id="test",
        )
    with pytest.raises(ValueError):
        map_sgr_predictions(
            "left", (0, 0, 100, 100), (0, 0, 100, 100), (0, 0, 100, 100),
            (50, 50), (1, 2, 3, 4, 5, 6, 7, 8, 9, 10), (1, 2, 3, 4),
            model_id="test",
        )


def test_sgr_asset_resolver_requires_all_five_checkpoints(tmp_path):
    from llaa.ai.sgr_assets import SGR_WEIGHT_RELATIVE_PATHS, resolve_sgr_weights

    for relative in SGR_WEIGHT_RELATIVE_PATHS.values():
        path = tmp_path / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"test")
    resolved = resolve_sgr_weights(tmp_path)
    assert set(resolved) == {"roi", "hip", "knee", "ankle", "diaphysis"}
    (tmp_path / SGR_WEIGHT_RELATIVE_PATHS["diaphysis"]).unlink()
    with pytest.raises(FileNotFoundError):
        resolve_sgr_weights(tmp_path)
